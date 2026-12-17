"""H5 · laboratorio de cuantización del decoder en el formato estándar MatMulNBits (uint4/uint8, zp uint8, bloque 32).

Todo se mantiene en el formato que tiene kernels rápidos de ORT (incluido accuracy_level=4 en ARM); no se usan HQQ
(ceros flotantes) ni k-quant (depende de neural_compressor).

Subcomandos:
  sens     Sensibilidad por grupo: todo a 8 bits salvo un grupo a 4 bits (RTN). KL(PyTorch ‖ ONNX) con teacher
           forcing en un conjunto de calibración de work/pt_cache (10 Describir + 10 Preguntar). Escribe
           bitacora/mediciones/h5_sens.jsonl.
  build    Construye una receta: --q8 grupo1,grupo2 (el resto a 4 bits) y/o --clip (búsqueda de recorte por bloque
           que minimiza el MSE). Guarda en work/cand/<nombre>/decoder.onnx.
  kl       KL de calibración de un decoder ya construido.
Grupos: gdn_qkv, gdn_z, gdn_ab, gdn_out, attn_qkv, attn_o, mlp_gate_up, mlp_down, lm_head, early (capas 0–3), late (20–23).
"""
import argparse
import importlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, WORK  # noqa: E402

m40 = importlib.import_module("40_assemble_variants")
m60 = importlib.import_module("60_eval_quality")
DEC32 = WORK / "decoder_fp32" / "decoder.onnx"
CAND = WORK / "cand"
MED = ROOT / "bitacora" / "mediciones"

GROUPS = {
    "gdn_qkv": r"/gdn/in_proj_qkv/", "gdn_z": r"/gdn/in_proj_z/", "gdn_ab": r"/gdn/in_proj_[ab]/",
    "gdn_out": r"/gdn/out_proj/", "attn_qkv": r"/attn/[qkv]_proj/", "attn_o": r"/attn/o_proj/",
    "mlp_gate_up": r"/mlp/(gate|up)_proj/", "mlp_down": r"/mlp/down_proj/", "lm_head": r"^/lm_head/",
    "early": r"/layers\.[0-3]/", "late": r"/layers\.(2[0-3])/",
}


def matmul_nodes(m):
    return [n.name for n in m.graph.node if n.op_type == "MatMul" and len(n.input) > 1
            and any(i.endswith(".weight") for i in n.input)]


def group_nodes(names, groups):
    sel = set()
    for g in groups:
        sel |= {n for n in names if re.search(GROUPS[g], n)}
    return sorted(sel)


def params_of(m, nodes):
    init = {i.name: i for i in m.graph.initializer}
    by_node = {n.name: n for n in m.graph.node}
    tot = 0
    for n in nodes:
        w = by_node[n].input[1]
        tot += int(np.prod(init[w].dims))
    return tot


def build_mixed(name, q8_groups=(), q4_groups=None, clip=False, acc=4):
    """q4_groups=None → todo lo que no esté en q8_groups va a 4 bits. q4_groups=[…] → solo esos a 4 bits, resto a 8."""
    m = onnx.load(str(DEC32))
    names = matmul_nodes(m)
    if q4_groups is None:
        n8 = group_nodes(names, q8_groups)
        n4 = [n for n in names if n not in n8]
    else:
        n4 = group_nodes(names, q4_groups)
        n8 = [n for n in names if n not in n4]
    info = {"name": name, "q8_nodes": len(n8), "q4_nodes": len(n4), "q8_params": params_of(m, n8), "q4_params": params_of(m, n4)}
    w32 = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer if i.name.endswith("MatMul.weight")} if clip else {}
    node_w = {n.name: n.input[1] for n in m.graph.node if len(n.input) > 1}
    q = m40.quantize(m, 4, exclude=n8, accuracy_level=acc) if n4 else m
    if n8:
        from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
        from onnxruntime.quantization.quant_utils import QuantFormat
        algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=False, accuracy_level=acc,
                                            quant_format=QuantFormat.QOperator, bits=8)
        qq = MatMulNBitsQuantizer(q, block_size=32, is_symmetric=False, accuracy_level=acc, algo_config=algo,
                                  nodes_to_include=n8)
        qq.process()
        q = qq.model.model
    if clip:
        info["clip"] = clip_search(q, w32, node_w)
    out = CAND / name / "decoder.onnx"
    m40.save(q, out)
    info["mb"] = round(sum(f.stat().st_size for f in out.parent.glob("decoder.onnx*")) / 1e6, 1)
    return out, info


def clip_search(model, w32, node_w, shrinks=(1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82, 0.79)):
    """Para cada MatMulNBits de 4 bits, por bloque, prueba encoger el rango [min, max] y se queda con el que minimiza
    el error cuadrático de reconstrucción. Reescribe quant/scales/zp en el mismo formato y forma que ORT."""
    init = {i.name: i for i in model.graph.initializer}
    gain = []
    for n in model.graph.node:
        if n.op_type != "MatMulNBits":
            continue
        at = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        if at["bits"] != 4:
            continue
        src = node_w.get(n.name.removesuffix("_Q4"))
        if src is None or src not in w32:
            continue
        W = w32[src].astype(np.float32)  # [K, N]
        K, N, bs = at["K"], at["N"], at["block_size"]
        nb = (K + bs - 1) // bs
        Wt = np.zeros((N, nb * bs), np.float32)
        Wt[:, :K] = W.T
        B = Wt.reshape(N, nb, bs)
        mn, mx = np.minimum(B.min(-1), 0), np.maximum(B.max(-1), 0)  # ORT incluye el 0 en el rango
        best_err = np.full((N, nb), np.inf, np.float32)
        best = None
        for s in shrinks:
            lo, hi = mn * s, mx * s
            scale = (hi - lo) / 15.0
            scale = np.where(scale == 0, 1.0, scale)
            zp = np.clip(np.round(-lo / scale), 0, 15)
            qv = np.clip(np.round(B / scale[..., None] + zp[..., None]), 0, 15)
            err = (((qv - zp[..., None]) * scale[..., None] - B) ** 2).sum(-1)
            upd = err < best_err
            if best is None:
                best = [qv.astype(np.uint8), scale.astype(np.float32), zp.astype(np.uint8)]
                best_err = err
                base_err = err.sum()
            else:
                best[0][upd] = qv[upd].astype(np.uint8)
                best[1][upd] = scale[upd]
                best[2][upd] = zp[upd].astype(np.uint8)
                best_err = np.where(upd, err, best_err)
        qv, scale, zp = best
        packed = (qv[..., 0::2] | (qv[..., 1::2] << 4)).astype(np.uint8)  # [N, nb, bs/2]
        zpp = np.zeros((N, (nb + 1) // 2), np.uint8)
        zpad = np.zeros((N, ((nb + 1) // 2) * 2), np.uint8)
        zpad[:, :nb] = zp
        zpp[:] = zpad[:, 0::2] | (zpad[:, 1::2] << 4)
        for name, arr in zip(n.input[1:4], (packed, scale, zpp)):
            old = numpy_helper.to_array(init[name])
            assert old.shape == arr.shape and old.dtype == arr.dtype, (name, old.shape, arr.shape, old.dtype, arr.dtype)
            init[name].CopyFrom(numpy_helper.from_array(arr, name))
        gain.append(float(1 - best_err.sum() / base_err))
    return {"matmuls": len(gain), "mse_reduccion_media": float(np.mean(gain)) if gain else 0.0}


def calib_items(n_each=10):
    cache = WORK / "pt_cache"
    return [(m, f) for m in ("describir", "preguntar") for f in sorted(cache.glob(f"vz_{m}_*.npz"))[:n_each]]


def kl_calib(decoder_path, threads=8, n_each=10):
    eng = m60.Engine({"decoder": decoder_path, "image": m60.PKG / "onnx/q8/image_encoder.onnx",
                      "audio": m60.PKG / "onnx/q8/audio_encoder.onnx", "embed": m60.PKG / "onnx/q8/embed_tokens.onnx"},
                     threads)
    kls, eq = [], 0
    for mode, f in calib_items(n_each):
        z = np.load(f)
        pt = z["tokens"].tolist()
        img = eng.image_features(z["image_u8"])
        aud = eng.audio_features(z["pcm"]) if mode == "preguntar" else None
        e, pos, nxt = eng.assemble(mode, img, aud)
        lps = eng.forced_logp(e, pos, nxt, pt[:32])
        kls.append(float(np.mean([m60.kl(z["logp"][i], lps[i]) for i in range(min(len(z["logp"]), len(lps)))])))
        toks, _ = eng.generate(e, pos, nxt, 32)
        eq += toks == pt[:32]
    return {"kl_mean": float(np.mean(kls)), "kl_median": float(np.median(kls)), "eq32": eq, "n": len(kls)}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sens")
    b = sub.add_parser("build")
    b.add_argument("--name", required=True)
    b.add_argument("--q8", default="")
    b.add_argument("--clip", action="store_true")
    b.add_argument("--kl", action="store_true")
    k = sub.add_parser("kl")
    k.add_argument("--decoder", required=True)
    k.add_argument("--name", required=True)
    a = ap.parse_args()
    MED.mkdir(parents=True, exist_ok=True)
    if a.cmd == "sens":
        out = open(MED / "h5_sens.jsonl", "a")
        configs = [("all_q8", [], []), ("all_q4", None, None)] + [(f"q4_only_{g}", None, [g]) for g in GROUPS]
        for name, q8g, q4g in configs:
            t0 = time.time()
            if name == "all_q8":
                path, info = build_mixed("sens_tmp", q4_groups=[])
            elif name == "all_q4":
                path, info = build_mixed("sens_tmp", q8_groups=[])
            else:
                path, info = build_mixed("sens_tmp", q4_groups=q4g)
            r = kl_calib(path)
            rec = {"config": name, **info, **r, "minutes": round((time.time() - t0) / 60, 1)}
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(json.dumps(rec), flush=True)
        shutil.rmtree(CAND / "sens_tmp", ignore_errors=True)
    elif a.cmd == "build":
        path, info = build_mixed(a.name, q8_groups=[g for g in a.q8.split(",") if g], clip=a.clip)
        if a.kl:
            info.update(kl_calib(path))
        with open(MED / "h5_recipes.jsonl", "a") as fh:
            fh.write(json.dumps(info) + "\n")
        print(json.dumps(info))
    elif a.cmd == "kl":
        r = {"name": a.name, "decoder": a.decoder, **kl_calib(a.decoder)}
        with open(MED / "h5_recipes.jsonl", "a") as fh:
            fh.write(json.dumps(r) + "\n")
        print(json.dumps(r))


if __name__ == "__main__":
    main()
