"""H8 · prefill por bloques: ¿da los mismos tokens que el prefill entero? ¿cuánta RAM y tiempo cuesta?

El decoder de onnx-community acepta `past_*` con longitud > 0 y S > 1, así que el prefill puede hacerse en bloques
de B tokens encadenando los estados (como el decode, pero de B en B). Para cada variante (q8, q4) y cada caso golden:
  - tokens (32 y completos) y max |Δ| de los logits del primer paso, prefill entero contra bloques B ∈ {128, 256, 512}
  - RSS pico de un proceso aislado por configuración (subproceso) y tiempo del prefill
Escribe bitacora/mediciones/h8_chunked_prefill.jsonl.
"""
import importlib.util
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, ROOT, WORK  # noqa: E402

MED = ROOT / "bitacora" / "mediciones"


def chunked_generate(eng, e, pos, nxt, chunk, max_new=200):
    state = eng._zero_state()
    S = e.shape[1]
    B = chunk or S
    done = 0
    t0 = time.perf_counter()
    while done < S:
        c = min(B, S - done)
        outs = dict(zip(eng.dec_outputs, eng.s_dec.run(None, {
            "inputs_embeds": e[:, done:done + c], "position_ids": pos[:, :, done:done + c],
            "attention_mask": np.ones((1, done + c), np.int64), **state})))
        for k, v in outs.items():
            if k.startswith("present"):
                state[eng._past_name(k)] = v
        done += c
    t_pre = (time.perf_counter() - t0) * 1e3
    first = outs["logits"][0, -1].copy()
    logits, toks, total, p = first, [], S, nxt
    while len(toks) < max_new:
        t = int(np.argmax(logits))
        if t in eng.eos:
            break
        toks.append(t)
        total += 1
        outs = dict(zip(eng.dec_outputs, eng.s_dec.run(None, {
            "inputs_embeds": eng.embed([t]), "attention_mask": np.ones((1, total), np.int64),
            "position_ids": np.full((3, 1, 1), p, np.int64), **state})))
        for k, v in outs.items():
            if k.startswith("present"):
                state[eng._past_name(k)] = v
        p += 1
        logits = outs["logits"][0, -1]
    return toks, first, t_pre


def worker(variant, chunk):
    spec = importlib.util.spec_from_file_location("reference", str(PKG / "reference.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    eng = ref.TinyOmni(str(PKG), threads=4, variant=variant)
    g = PKG / "golden"
    out = []
    for c in json.load(open(g / "cases.json")):
        img = np.load(g / "inputs" / c["id"] / "image_u8.npy")
        pcm = np.load(g / "inputs" / c["id"] / "pcm.npy") if c["mode"] == "preguntar" else None
        e, pos, nxt = eng.assemble(c["mode"], eng.image_features(img), eng.audio_features(pcm) if pcm is not None else None)
        toks, first, t_pre = chunked_generate(eng, e, pos, nxt, chunk)
        out.append({"case": c["id"], "tokens": toks, "first_logits": first.tolist(), "t_prefill_ms": t_pre,
                    "S": int(e.shape[1])})
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(json.dumps({"variant": variant, "chunk": chunk, "rss_peak_mb": rss, "cases": out}))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2], int(sys.argv[3]))
        return
    MED.mkdir(parents=True, exist_ok=True)
    fh = open(MED / "h8_chunked_prefill.jsonl", "a")
    for variant in ("q8", "q4"):
        runs = {}
        for chunk in (0, 512, 256, 128):
            r = subprocess.run([sys.executable, "-P", __file__, "--worker", variant, str(chunk)],
                               capture_output=True, text=True, check=True)
            runs[chunk] = json.loads([l for l in r.stdout.splitlines() if l.startswith("{")][-1])
        base = {c["case"]: c for c in runs[0]["cases"]}
        for chunk, r in runs.items():
            for c in r["cases"]:
                b = base[c["case"]]
                rec = {"variant": variant, "chunk": chunk or "entero", "case": c["case"], "S": c["S"],
                       "tokens_iguales": c["tokens"] == b["tokens"], "tokens32_iguales": c["tokens"][:32] == b["tokens"][:32],
                       "max_abs_dlogits_paso1": float(np.abs(np.array(c["first_logits"]) - np.array(b["first_logits"])).max()),
                       "t_prefill_ms": round(c["t_prefill_ms"], 1), "rss_peak_mb_proceso": round(r["rss_peak_mb"], 1)}
                fh.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
