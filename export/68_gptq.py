"""H5b · GPTQ en PyTorch (GPU), escrito en el formato estándar MatMulNBits (uint4, bloque 32, asimétrico, zp uint4).

1. Calibración: secuencias reales de la app con su continuación greedy de PyTorch (prompt + respuesta):
   - Describir: 64 imágenes de XM3600 (índices 100–163 de xm3600_es.json; la evaluación usa 0–99)
   - Preguntar: 16 imágenes (164–179) con las 8 preguntas del entrenamiento habladas, ventana de audio de 30 s
   Se acumula H = Σ XᵀX de la entrada de cada Linear del LLM (y de lm_head) con hooks, en fp32.
2. GPTQ (Frantar et al., 2023) por capa, sin act-order: grupos de 32 columnas (bloques de K) con min-max
   asimétrico incluyendo el 0 y búsqueda de recorte por MSE en cada grupo, amortiguamiento 1 % y bloques de 128.
   Variante no secuencial: los Hessianos salen del modelo en precisión completa.
3. Parte de un decoder q4 (build_mixed de 62, accuracy_level=4) y reemplaza quant/scales/zp de cada MatMulNBits de 4
   bits por los de GPTQ (mismo formato y forma). Los nodos a 8 bits (--q8) no se tocan.
Guarda work/cand/<nombre>/ y una línea en bitacora/mediciones/h5_recipes.jsonl (con --kl).
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, ROOT, WORK  # noqa: E402
from tinyomni_torch_ref import Prepared, TorchRef, square_448  # noqa: E402

lab = importlib.import_module("62_quant_lab")
m22 = importlib.import_module("22_build_decoder")
m40 = importlib.import_module("40_assemble_variants")
m66 = importlib.import_module("66_audio_window_xm")
MED = ROOT / "bitacora" / "mediciones"


# ------------------------------------------------------------------ calibración
def calibration_sequences(ref, n_desc=64, n_ask=16):
    from PIL import Image
    samples = json.load(open(MUE / "data" / "phase3" / "xm3600_es.json"))
    pcms = [m66.tts(i) for i in range(len(m66.TEMPLATES))]
    seqs = []
    for j, s in enumerate(samples[100:100 + n_desc + n_ask]):
        img = square_448(Image.open(s["image_path"]))
        ask = j >= n_desc
        if ask:
            p = ref.prepare(img, m66.TEXT_A, pcms[j % len(pcms)], "1d")
        else:
            p = ref.prepare(img, "Describe esta imagen en español.", None, "mrope")
        toks = ref.greedy(p, 32)
        emb = ref.model.model.get_input_embeddings()
        with torch.no_grad():
            cont = emb(torch.tensor([toks], device="cuda")).float() if toks else None
        e = p.inputs_embeds if cont is None else torch.cat([p.inputs_embeds, cont], 1)
        n = len(toks)
        pos = p.position_ids
        if n:
            tail = (p.next_position + torch.arange(n, device="cuda")).view(1, 1, -1).expand(3, 1, -1)
            pos = torch.cat([pos, tail], 2)
        seqs.append((e, pos))
    return seqs


def collect_hessians(ref, seqs):
    lm = ref.model.model.language_model
    linears = {}
    for name, mod in lm.named_modules():
        if isinstance(mod, torch.nn.Linear):
            linears["model.language_model." + name] = mod
    linears["lm_head"] = ref.model.lm_head
    H, N, hooks = {}, {}, []

    def mk(key):
        def hook(mod, inp):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            if key not in H:
                H[key] = torch.zeros(x.shape[1], x.shape[1], device="cuda")
                N[key] = 0
            H[key] += x.T @ x
            N[key] += x.shape[0]
        return hook

    for k, mod in linears.items():
        hooks.append(mod.register_forward_pre_hook(mk(k)))
    with torch.no_grad():
        for e, pos in seqs:
            out = lm(inputs_embeds=e, position_ids=pos, attention_mask=torch.ones(1, e.shape[1], dtype=torch.long, device="cuda"))
            ref.model.lm_head(out.last_hidden_state)
    for h in hooks:
        h.remove()
    for k in H:
        H[k] *= 2.0 / N[k]
    return linears, H


# ------------------------------------------------------------------ GPTQ
def find_params(g, shrinks=(1.0, 0.95, 0.9, 0.85, 0.8)):
    """g [rows, group] → (scale, zero) por fila, min-max asimétrico con el 0 incluido + búsqueda de recorte por MSE."""
    xmin = torch.minimum(g.min(1).values, torch.zeros(1, device=g.device))
    xmax = torch.maximum(g.max(1).values, torch.zeros(1, device=g.device))
    best_err = torch.full((g.shape[0],), float("inf"), device=g.device)
    best_s = best_z = None
    for s in shrinks:
        lo, hi = xmin * s, xmax * s
        scale = (hi - lo) / 15.0
        scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        zero = torch.clamp(torch.round(-lo / scale), 0, 15)
        q = torch.clamp(torch.round(g / scale[:, None] + zero[:, None]), 0, 15)
        err = ((q - zero[:, None]) * scale[:, None] - g).pow(2).sum(1)
        if best_s is None:
            best_s, best_z, best_err = scale.clone(), zero.clone(), err
        else:
            upd = err < best_err
            best_s[upd], best_z[upd], best_err[upd] = scale[upd], zero[upd], err[upd]
    return best_s, best_z


def gptq(W, H, group=32, blocksize=128, percdamp=0.01):
    """W [out, in] fp32 (GPU). Devuelve q uint8 [out, in], scale [out, in/group], zero [out, in/group]."""
    W = W.clone().float()
    H = H.clone()
    rows, cols = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += percdamp * torch.mean(torch.diag(H)) * torch.eye(cols, device=W.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)
    Q = torch.zeros(rows, cols, dtype=torch.uint8, device=W.device)
    ng = cols // group
    S = torch.zeros(rows, ng, device=W.device)
    Z = torch.zeros(rows, ng, device=W.device)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                s, z = find_params(W1[:, i:i + group])
                S[:, col // group], Z[:, col // group] = s, z
            s, z = S[:, col // group], Z[:, col // group]
            w = W1[:, i]
            q = torch.clamp(torch.round(w / s + z), 0, 15)
            Q[:, col] = q.to(torch.uint8)
            dq = (q - z) * s
            err = (w - dq) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, S, Z


def write_into_onnx(model, results):
    """Reemplaza los inicializadores de cada MatMulNBits de 4 bits por (q, scale, zero) de GPTQ."""
    init = {i.name: i for i in model.graph.initializer}
    done = 0
    for n in model.graph.node:
        if n.op_type != "MatMulNBits":
            continue
        at = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        if at["bits"] != 4:
            continue
        onnx_w = n.input[1].rsplit("_Q4", 1)[0] if "_Q4" in n.input[1] else None
        key = None
        for k in results:
            if results[k]["onnx_name"] == onnx_w:
                key = k
        if key is None:
            raise SystemExit(f"sin resultado GPTQ para {n.name} ({n.input[1]})")
        q, s, z = results[key]["q"], results[key]["s"], results[key]["z"]
        N, K, bs = at["N"], at["K"], at["block_size"]
        nb = K // bs
        qv = q.reshape(N, nb, bs)
        packed = (qv[..., 0::2] | (qv[..., 1::2] << 4)).astype(np.uint8)
        zpad = np.zeros((N, ((nb + 1) // 2) * 2), np.uint8)
        zpad[:, :nb] = z.astype(np.uint8)
        zpp = (zpad[:, 0::2] | (zpad[:, 1::2] << 4)).astype(np.uint8)
        for name, arr in zip(n.input[1:4], (packed, s.astype(np.float32), zpp)):
            old = numpy_helper.to_array(init[name])
            arr = arr.reshape(old.shape)
            assert old.dtype == arr.dtype, (name, old.dtype, arr.dtype)
            init[name].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(arr), name))
        done += 1
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--q8", default="")
    ap.add_argument("--n-desc", type=int, default=64)
    ap.add_argument("--n-ask", type=int, default=16)
    ap.add_argument("--kl", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    ref = TorchRef(llm_dtype=torch.float32, whisper_dtype=torch.float16)
    seqs = calibration_sequences(ref, a.n_desc, a.n_ask)
    n_tok = sum(e.shape[1] for e, _ in seqs)
    linears, H = collect_hessians(ref, seqs)
    print(f"calibración: {len(seqs)} secuencias, {n_tok} tokens, {len(H)} Hessianos ({time.time() - t0:.0f} s)", flush=True)
    # nombre ONNX de cada peso (W^T en ONNX): inverso de 22_build_decoder.torch_key
    dec32 = onnx.load(str(lab.DEC32), load_external_data=False)
    onnx_names = [i.name for i in dec32.graph.initializer if m22.torch_key(i.name)]
    t2o = {m22.torch_key(n): n for n in onnx_names}
    t2o["lm_head.weight"] = "lm_head.MatMul.weight"
    results = {}
    for k, mod in linears.items():
        tk = k + ".weight" if k != "lm_head" else "lm_head.weight"
        if tk == "lm_head.weight":
            on = "lm_head.MatMul.weight"
        else:
            on = t2o.get(tk)
        if on is None:
            raise SystemExit(f"sin nombre ONNX para {tk}")
        q, s, z = gptq(mod.weight.data.float(), H[k])
        results[k] = {"onnx_name": on, "q": q.cpu().numpy(), "s": s.cpu().numpy(), "z": z.cpu().numpy()}
    print(f"GPTQ listo para {len(results)} capas ({time.time() - t0:.0f} s)", flush=True)
    del ref, H
    torch.cuda.empty_cache()
    path, info = lab.build_mixed(a.name, q8_groups=[g for g in a.q8.split(",") if g])
    m = onnx.load(str(path))
    n = write_into_onnx(m, results)
    m40.save(m, path)
    info.update({"gptq": {"capas_reemplazadas": n, "secuencias_calibracion": len(seqs), "tokens_calibracion": n_tok}})
    if a.kl:
        info.update(lab.kl_calib(path))
    info["minutes"] = round((time.time() - t0) / 60, 1)
    with open(MED / "h5_recipes.jsonl", "a") as fh:
        fh.write(json.dumps(info) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
