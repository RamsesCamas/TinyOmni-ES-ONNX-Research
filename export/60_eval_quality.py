"""Fase de optimización · evaluador de calidad de una variante ONNX contra PyTorch fp32 (zona protegida al congelarse).

Uso:
  python -P export/60_eval_quality.py --name q8_v1.0.0                       # paquete q8 publicado (línea base)
  python -P export/60_eval_quality.py --name X --decoder work/cand/X/decoder.onnx [--image …] [--audio …] [--embed …]
  Opciones: --sets vizwiz,xm,wer (por defecto, los tres) · --threads 8

Conjuntos (fijos):
  vizwiz : 50 fotos de VizWiz-val (las primeras respondibles con consenso ≥ 5) × {Describir, Preguntar}. Las preguntas
           habladas rotan entre 10 plantillas en español (edge-tts es-MX-DaliaNeural, la voz del entrenamiento).
           Mide 32 tokens idénticos a PyTorch, top-1 del primer paso y KL(PyTorch ‖ ONNX) del siguiente token con
           *teacher forcing* sobre los 32 tokens de PyTorch.
  xm     : las primeras 100 de data/phase3/xm3600_es.json (el subconjunto de la evaluación publicada,
           run_phase3_v2.py:324), Describir, greedy hasta 200 tokens → keyword overlap (rewards_v2) con IC 95 % bootstrap.
  wer    : 100 clips de Common Voice ES (hf_test, los del 21.24 %), transcripción con el pipeline ONNX completo.
La referencia PyTorch (fp32; Whisper fp16 como en el entrenamiento) se calcula una vez y se guarda en work/pt_cache/.
Resultados: bitacora/mediciones/calidad.jsonl (una línea por variante) y calidad_<nombre>_items.jsonl (por ítem).
"""
import argparse
import asyncio
import importlib
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, PKG, ROOT, WORK  # noqa: E402

spec = importlib.util.spec_from_file_location("reference", str(PKG / "reference.py"))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
sys.path.insert(0, str(MUE / "src"))

MED = ROOT / "bitacora" / "mediciones"
CACHE = WORK / "pt_cache"
QUESTIONS = ["¿Qué hay en esta imagen?", "¿De qué color es esto?", "¿Qué dice el texto?", "¿Qué objeto es este?",
             "¿Hay alguna persona?", "Describe lo que tengo enfrente.", "¿Qué marca es?", "¿Qué hay sobre la mesa?",
             "¿Está encendida la pantalla?", "¿Qué tipo de producto es este?"]
VOICE = "es-MX-DaliaNeural"
TEXT = {"describir": ("Describe esta imagen en español.", "mrope"),
        "preguntar": ("Responde en español a la pregunta del audio sobre la imagen.", "1d")}
N_TF = 32


# ------------------------------------------------------------------ datos
def vizwiz_items(n=50):
    from datasets import load_from_disk
    ds = load_from_disk(str(MUE / "data" / "vizwiz"))["val"]
    meta = ds.remove_columns(["image"])
    out = []
    for i, r in enumerate(meta):
        if r["category"] == "unanswerable":
            continue
        a, c = Counter(r["answers"]).most_common(1)[0]
        if c < 5 or a in ("unanswerable", "unsuitable"):
            continue
        out.append(i)
        if len(out) == n:
            break
    return ds, out


def tts_pcm(text):
    import librosa
    import edge_tts
    d = CACHE / "tts"
    d.mkdir(parents=True, exist_ok=True)
    mp3 = d / f"q{QUESTIONS.index(text)}.mp3"
    if not mp3.exists() or mp3.stat().st_size == 0:
        asyncio.run(edge_tts.Communicate(text, VOICE).save(str(mp3)))
    pcm, _ = librosa.load(str(mp3), sr=16000, mono=True)
    return pcm.astype(np.float32)


def pad30(x):
    return np.pad(x, (0, 480000 - len(x)))[None].astype(np.float32)


# ------------------------------------------------------------------ referencia PyTorch (cacheada)
def torch_reference(sets):
    CACHE.mkdir(parents=True, exist_ok=True)
    need = []
    if "vizwiz" in sets:
        need += [f"vz_{m}" for m in TEXT]
    if "xm" in sets:
        need += ["xm"]
    if all((CACHE / f"{k}.done").exists() for k in need):
        return
    import torch
    from PIL import Image
    from tinyomni_torch_ref import TorchRef, square_448
    ref = TorchRef(llm_dtype=torch.float32)
    lm, head, emb = ref.model.model.language_model, ref.model.lm_head, ref.model.model.get_input_embeddings()

    def greedy_with_logp(p, max_new, keep):
        S = p.inputs_embeds.shape[1]
        out = lm(inputs_embeds=p.inputs_embeds, position_ids=p.position_ids,
                 attention_mask=torch.ones(1, S, dtype=torch.long, device="cuda"), use_cache=True)
        cache, toks, logps, pos, L = out.past_key_values, [], [], p.next_position, S
        logits = head(out.last_hidden_state[:, -1]).float()
        while len(toks) < max_new:
            if len(logps) < keep:
                logps.append(torch.log_softmax(logits[0], -1).half().cpu().numpy())
            t = int(logits.argmax(-1))
            if t in ref.eos:
                break
            toks.append(t)
            L += 1
            out = lm(inputs_embeds=emb(torch.tensor([[t]], device="cuda")), position_ids=torch.full((3, 1, 1), pos, device="cuda"),
                     past_key_values=cache, attention_mask=torch.ones(1, L, dtype=torch.long, device="cuda"), use_cache=True)
            cache, pos = out.past_key_values, pos + 1
            logits = head(out.last_hidden_state[:, -1]).float()
        return toks, np.stack(logps) if logps else np.zeros((0, 248320), np.float16)

    with torch.no_grad():
        if "vizwiz" in sets and not all((CACHE / f"vz_{m}.done").exists() for m in TEXT):
            ds, idx = vizwiz_items()
            for j, i in enumerate(idx):
                img = square_448(ds[i]["image"])
                u8 = np.asarray(img, dtype=np.uint8)[None]
                q = QUESTIONS[j % len(QUESTIONS)]
                pcm = tts_pcm(q)
                for mode, (text, pos) in TEXT.items():
                    f = CACHE / f"vz_{mode}_{j:03d}.npz"
                    if f.exists():
                        continue
                    p = ref.prepare(img, text, pcm if mode == "preguntar" else None, pos)
                    toks, logp = greedy_with_logp(p, N_TF, N_TF)
                    np.savez(f, image_u8=u8, pcm=pad30(pcm), tokens=np.array(toks, np.int64), logp=logp,
                             qid=ds[i]["question_id"], question=q)
                print(f"  ref VizWiz {j + 1}/{len(idx)}", flush=True)
            for m in TEXT:
                (CACHE / f"vz_{m}.done").touch()
        if "xm" in sets and not (CACHE / "xm.done").exists():
            samples = json.load(open(MUE / "data" / "phase3" / "xm3600_es.json"))[:100]
            for j, s in enumerate(samples):
                f = CACHE / f"xm_{j:03d}.npz"
                if f.exists():
                    continue
                img = square_448(Image.open(s["image_path"]))
                p = ref.prepare(img, TEXT["describir"][0], None, "mrope")
                toks, _ = greedy_with_logp(p, 200, 0)
                np.savez(f, image_u8=np.asarray(img, dtype=np.uint8)[None], tokens=np.array(toks, np.int64),
                         text=ref.decode(toks), gt=s["ground_truth"])
            (CACHE / "xm.done").touch()
    del ref
    import gc
    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ motor ONNX con grafos intercambiables
class _VocabExpand:
    """Envuelve una sesión de decoder con vocabulario podado (H6): expande `logits` [1,1,M] al vocabulario completo
    (−1e30 fuera del subconjunto) usando vocab_map.npy, para que argmax y KL sean comparables con el modelo completo."""

    def __init__(self, sess, vmap, vocab=248320):
        self.s, self.vmap, self.V = sess, vmap, vocab
        # se oculta `next_token`: la referencia v1.0.0 toma el argmax de los logits expandidos (mismo id original)
        self.outs = [o for o in sess.get_outputs() if o.name != "next_token"]
        self.names = [o.name for o in self.outs]

    def get_inputs(self):
        return self.s.get_inputs()

    def get_outputs(self):
        return self.outs

    def run(self, out_names, feeds):
        outs = self.s.run(self.names, feeds)
        i = self.names.index("logits")
        full = np.full(outs[i].shape[:-1] + (self.V,), -1e30, np.float32)
        full[..., self.vmap] = outs[i]
        outs[i] = full
        return outs


class Engine(reference.TinyOmni):
    def __init__(self, graphs, threads):
        super().__init__(str(WORK / "bench_pkg"), threads=threads, variant="q8")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        mk = lambda p: ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])  # noqa: E731
        self.s_image, self.s_audio = mk(graphs["image"]), mk(graphs["audio"])
        self.s_embed, self.s_dec = mk(graphs["embed"]), mk(graphs["decoder"])
        vm = Path(graphs["decoder"]).parent / "vocab_map.npy"
        if vm.exists():
            self.s_dec = _VocabExpand(self.s_dec, np.load(vm))
        self.dec_inputs = {i.name: i for i in self.s_dec.get_inputs()}
        self.dec_outputs = [o.name for o in self.s_dec.get_outputs()]

    def forced_logp(self, e, pos, nxt, forced):
        """log-softmax del siguiente token en cada paso, alimentando los tokens de PyTorch (teacher forcing)."""
        state = self._zero_state()
        S = e.shape[1]
        outs = dict(zip(self.dec_outputs, self.s_dec.run(None, {"inputs_embeds": e, "position_ids": pos,
                                                                "attention_mask": np.ones((1, S), np.int64), **state})))
        res, total, p = [], S, nxt
        for k in range(len(forced) + 1):
            lg = outs["logits"][0, -1].astype(np.float64)
            res.append(lg - lg.max() - np.log(np.exp(lg - lg.max()).sum()))
            if k == len(forced):
                break
            for name, v in outs.items():
                if name.startswith("present"):
                    state[self._past_name(name)] = v
            total += 1
            outs = dict(zip(self.dec_outputs, self.s_dec.run(None, {
                "inputs_embeds": self.embed([forced[k]]), "attention_mask": np.ones((1, total), np.int64),
                "position_ids": np.full((3, 1, 1), p, np.int64), **state})))
            p += 1
        return res


def kl(logp_pt16, logp_onnx):
    """KL(PyTorch ‖ ONNX) del siguiente token. Si el decoder tiene vocabulario podado (logits −1e30 fuera del
    subconjunto), la KL se calcula sobre el subconjunto, renormalizando PyTorch en él; la masa de PyTorch fuera del
    subconjunto se reporta aparte (kl_masa_fuera)."""
    lp = logp_pt16.astype(np.float64)
    lp = lp - np.log(np.exp(lp).sum())
    inside = logp_onnx > -1e20
    if not inside.all():
        p_in = np.exp(lp[inside]).sum()
        kl.masa_fuera.append(float(1 - p_in))
        lp = lp[inside] - np.log(p_in)
        lo = logp_onnx[inside]
        return float((np.exp(lp) * (lp - lo)).sum())
    return float((np.exp(lp) * (lp - logp_onnx)).sum())


kl.masa_fuera = []


def bootstrap_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


# ------------------------------------------------------------------ evaluación
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--variant", default="q8", help="paquete base del que salen los grafos no indicados")
    for g in ("decoder", "image", "audio", "embed"):
        ap.add_argument(f"--{g}", default=None)
    ap.add_argument("--sets", default="vizwiz,xm,wer")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    sets = a.sets.split(",")
    base = PKG / "onnx" / a.variant
    graphs = {"decoder": a.decoder or base / "decoder.onnx", "image": a.image or base / "image_encoder.onnx",
              "audio": a.audio or base / "audio_encoder.onnx", "embed": a.embed or base / "embed_tokens.onnx"}
    torch_reference(sets)
    eng = Engine(graphs, a.threads)
    MED.mkdir(parents=True, exist_ok=True)
    items_f = open(MED / f"calidad_{a.name}_items.jsonl", "w")
    res = {"name": a.name, "graphs": {k: str(v) for k, v in graphs.items()}, "onnxruntime": ort.__version__,
           "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()

    if "vizwiz" in sets:
        for mode in TEXT:
            eq, top1, kls, n = 0, 0, [], 0
            for f in sorted(CACHE.glob(f"vz_{mode}_*.npz")):
                z = np.load(f)
                pt = z["tokens"].tolist()
                r = eng.run(mode, z["image_u8"], z["pcm"] if mode == "preguntar" else None, max_new_tokens=N_TF)
                lps = eng.forced_logp(r["inputs_embeds"], r["position_ids"], eng.prompts["modes"][mode]["next_position"],
                                      pt[:N_TF])
                k = [kl(z["logp"][i], lps[i]) for i in range(min(len(z["logp"]), len(lps)))]
                eq += r["tokens"][:N_TF] == pt[:N_TF]
                top1 += int(np.argmax(r["first_logits"])) == (pt[0] if pt else -1) or (not pt and int(np.argmax(r["first_logits"])) in eng.eos)
                kls.append(float(np.mean(k)))
                n += 1
                items_f.write(json.dumps({"set": "vizwiz", "mode": mode, "item": f.stem, "eq32": r["tokens"][:N_TF] == pt[:N_TF],
                                          "kl_mean": kls[-1], "pt": eng.detok.decode(pt), "onnx": r["text"]},
                                         ensure_ascii=False) + "\n")
            res[f"vizwiz_{mode}"] = {"n": n, "eq32": eq, "top1": top1, "kl_mean": float(np.mean(kls)),
                                     "kl_p95": float(np.percentile(kls, 95))}
            if kl.masa_fuera:
                res[f"vizwiz_{mode}"].update({"kl_sobre_subconjunto": True,
                                              "masa_pytorch_fuera_media": float(np.mean(kl.masa_fuera)),
                                              "masa_pytorch_fuera_max": float(np.max(kl.masa_fuera))})
                kl.masa_fuera.clear()
            print(a.name, mode, res[f"vizwiz_{mode}"], flush=True)

    if "xm" in sets:
        from rewards_v2 import reward_keyword_overlap
        kw_o, kw_p = [], []
        for f in sorted(CACHE.glob("xm_*.npz")):
            z = np.load(f)
            r = eng.run("describir", z["image_u8"], None, max_new_tokens=200)
            gt = str(z["gt"])
            kw_o.append(reward_keyword_overlap([[{"content": r["text"]}]], ground_truth=[gt])[0])
            kw_p.append(reward_keyword_overlap([[{"content": str(z["text"])}]], ground_truth=[gt])[0])
            items_f.write(json.dumps({"set": "xm", "item": f.stem, "kw_onnx": kw_o[-1], "kw_pt": kw_p[-1],
                                      "pt": str(z["text"]), "onnx": r["text"], "gt": gt}, ensure_ascii=False) + "\n")
        res["xm_kw"] = {"n": len(kw_o), "onnx": float(np.mean(kw_o)), "onnx_ci95": bootstrap_ci(kw_o),
                        "pytorch": float(np.mean(kw_p)), "pytorch_ci95": bootstrap_ci(kw_p),
                        "onnx_words": None}
        print(a.name, "xm", res["xm_kw"], flush=True)

    if "wer" in sets:
        from jiwer import wer
        from tokenizers import Tokenizer
        m28 = importlib.import_module("28_build_audio_encoder")
        tok = Tokenizer.from_file(str(PKG / "tokenizer.json"))
        sp = eng.prompts["special_token_ids"]
        prompt = tok.encode("Transcribe el siguiente audio en español:\n", add_special_tokens=False).ids
        ids = [sp["audio_start"]] + [sp["audio_pad"]] * 1500 + [sp["audio_end"]] + prompt
        pos = np.tile(np.arange(len(ids), dtype=np.int64)[None, None], (3, 1, 1))
        refs, hyps = [], []
        for x, s in m28.load_clips(100):
            aud = eng.audio_features(m28.pad30(x))
            e = eng.embed(ids)
            e[0, 1:1501] = aud[0]
            toks, _ = eng.generate(e, pos, len(ids), max_new_tokens=128)
            refs.append(s.lower())
            hyps.append(eng.detok.decode(toks).lower())
            items_f.write(json.dumps({"set": "wer", "ref": refs[-1], "hyp": hyps[-1]}, ensure_ascii=False) + "\n")
        res["wer"] = {"n": len(refs), "wer": float(wer(refs, hyps))}
        print(a.name, "wer", res["wer"], flush=True)

    res["minutes"] = round((time.time() - t0) / 60, 1)
    with open(MED / "calidad.jsonl", "a") as fh:
        fh.write(json.dumps(res, ensure_ascii=False) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
