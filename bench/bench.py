#!/usr/bin/env python3
"""bench.py · medición de velocidad de TinyOmni-ES ONNX (x86, Raspberry Pi 5 o Termux en Android).

Solo necesita numpy + onnxruntime y, para el modo pipeline, el reference.py del paquete. Escribe una línea JSON por
medición (mediana e IQR de las repeticiones) en --out y la muestra en pantalla.

Modos:
  decoder   decode sintético con embeddings aleatorios: prefill de S tokens + N pasos de decode, sin parar en EOS.
            Mide la tasa de decode pura de un decoder.onnx (cualquier variante, vía --graph).
  encoders  image_encoder y audio_encoder con las entradas de golden/.
  pipeline  reference.py completo sobre los casos de golden/: TTFT por etapa, tokens y tasa de decode.

Ejemplos:
  python bench.py decoder  --graph onnx/q8/decoder.onnx --threads 1,2,4 --contexts 216,1725 --out m.jsonl
  python bench.py encoders --models . --variant q8 --threads 4 --out m.jsonl
  python bench.py pipeline --models . --variant q4 --threads 4 --out m.jsonl
"""
import argparse
import json
import os
import platform
import resource
import statistics
import sys
import time

import numpy as np
import onnxruntime as ort


def device_info():
    info = {"machine": platform.machine(), "system": platform.system(), "python": platform.python_version(),
            "onnxruntime": ort.__version__, "cpu_count": os.cpu_count()}
    try:
        txt = open("/proc/cpuinfo").read()
        for key in ("model name", "Hardware", "Model", "CPU part"):
            vals = sorted({l.split(":", 1)[1].strip() for l in txt.splitlines() if l.startswith(key)})
            if vals:
                info[key.replace(" ", "_").lower()] = vals
    except OSError:
        pass
    for prop in ("ro.product.model", "ro.soc.model", "ro.board.platform"):
        try:
            v = os.popen(f"getprop {prop} 2>/dev/null").read().strip()
            if v:
                info[prop] = v
        except Exception:
            pass
    return info


def rss_peak_mb():
    try:
        for l in open("/proc/self/status"):
            if l.startswith("VmHWM:"):
                return int(l.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def summarize(xs):
    xs = sorted(xs)
    q = lambda p: xs[min(len(xs) - 1, max(0, round(p * (len(xs) - 1))))]  # noqa: E731
    return {"median": statistics.median(xs), "q1": q(0.25), "q3": q(0.75), "n": len(xs)}


def session(path, threads, level="ALL", spin=None):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = {"ALL": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                                   "BASIC": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC}[level]
    so.log_severity_level = 3
    if spin is not None:
        so.add_session_config_entry("session.intra_op.allow_spinning", "1" if spin else "0")
    t0 = time.perf_counter()
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return s, (time.perf_counter() - t0) * 1e3


def past_name(k):
    if k.startswith("present_conv."):
        return "past_conv." + k.split(".", 1)[1]
    if k.startswith("present_recurrent."):
        return "past_recurrent." + k.split(".", 1)[1]
    return "past_key_values." + k.split(".", 1)[1]


def bench_decoder(a, emit):
    for th in a.threads:
        s, t_load = session(a.graph, th, spin=a.spin)
        ins = {i.name: i for i in s.get_inputs()}
        outs = [o.name for o in s.get_outputs()]
        rng = np.random.default_rng(0)
        for S in a.contexts:
            pre, dec = [], []
            for rep in range(a.warmup + a.reps):
                st = {k: np.zeros([1 if d == "batch_size" else 0 if isinstance(d, str) else d for d in i.shape], np.float32)
                      for k, i in ins.items() if k.startswith("past_")}
                e = (rng.standard_normal((1, S, 1024)) * 0.02).astype(np.float32)
                chunk = a.prefill_chunk or S
                t0 = time.perf_counter()
                done = 0
                while done < S:
                    c = min(chunk, S - done)
                    f = {"inputs_embeds": e[:, done:done + c], "attention_mask": np.ones((1, done + c), np.int64),
                         "position_ids": np.tile(np.arange(done, done + c)[None, None], (3, 1, 1)), **st}
                    o = dict(zip(outs, s.run_with_ort_values(outs, {k: ort.OrtValue.ortvalue_from_numpy(v)
                                                                    if isinstance(v, np.ndarray) else v
                                                                    for k, v in f.items()})))
                    st = {past_name(k): v for k, v in o.items() if not k.startswith("logits") and k != "next_token"}
                    done += c
                tp = time.perf_counter() - t0
                e1 = e[:, :1].copy()
                t0 = time.perf_counter()
                for i in range(a.decode_steps):
                    f = {"inputs_embeds": ort.OrtValue.ortvalue_from_numpy(e1),
                         "attention_mask": ort.OrtValue.ortvalue_from_numpy(np.ones((1, S + i + 1), np.int64)),
                         "position_ids": ort.OrtValue.ortvalue_from_numpy(np.full((3, 1, 1), S + i, np.int64)), **st}
                    o = dict(zip(outs, s.run_with_ort_values(outs, f)))
                    tok = int(o["next_token"].numpy().reshape(-1)[0]) if "next_token" in o else int(np.argmax(o["logits"].numpy()))
                    st = {past_name(k): v for k, v in o.items() if not k.startswith("logits") and k != "next_token"}
                td = time.perf_counter() - t0
                if rep >= a.warmup:
                    pre.append(tp * 1e3)
                    dec.append(a.decode_steps / td)
            emit({"mode": "decoder", "graph": a.graph, "threads": th, "context": S, "prefill_chunk": a.prefill_chunk,
                  "spin": a.spin, "t_load_ms": t_load, "prefill_ms": summarize(pre), "decode_tok_s": summarize(dec),
                  "decode_steps": a.decode_steps, "rss_peak_mb": rss_peak_mb()})
        del s


def bench_encoders(a, emit):
    g = os.path.join(a.models, "golden")
    cases = json.load(open(os.path.join(g, "cases.json")))
    img = np.load(os.path.join(g, "inputs", cases[0]["id"], "image_u8.npy"))
    pc = [c for c in cases if c["mode"] == "preguntar"][0]
    pcm = np.load(os.path.join(g, "inputs", pc["id"], "pcm.npy"))
    for th in a.threads:
        for name, feed in (("image_encoder", {"image": img}), ("audio_encoder", {"pcm": pcm})):
            path = a.graph if (a.graph and name in a.graph) else os.path.join(a.models, "onnx", a.variant, name + ".onnx")
            s, t_load = session(path, th, spin=a.spin)
            if name == "audio_encoder":  # el número de muestras lo fija el grafo (30 s o la candidata de 10 s)
                n = s.get_inputs()[0].shape[1]
                feed = {"pcm": pcm[:, :n] if isinstance(n, int) else pcm}
            ts = []
            for rep in range(a.warmup + a.reps):
                t0 = time.perf_counter()
                s.run(None, feed)
                if rep >= a.warmup:
                    ts.append((time.perf_counter() - t0) * 1e3)
            emit({"mode": "encoder", "graph": path, "threads": th, "t_load_ms": t_load, "run_ms": summarize(ts),
                  "rss_peak_mb": rss_peak_mb()})
            del s


def bench_pipeline(a, emit):
    sys.path.insert(0, a.models)
    import reference  # noqa: E402
    g = os.path.join(a.models, "golden")
    cases = json.load(open(os.path.join(g, "cases.json")))
    for th in a.threads:
        eng = reference.TinyOmni(a.models, th, a.variant)
        for c in cases:
            img = np.load(os.path.join(g, "inputs", c["id"], "image_u8.npy"))
            pcm = np.load(os.path.join(g, "inputs", c["id"], "pcm.npy")) if c["mode"] == "preguntar" else None
            exp = json.load(open(os.path.join(g, a.variant, c["id"], "expected.json")))
            runs = []
            for rep in range(a.warmup + a.reps):
                r = eng.run(c["mode"], img, pcm)
                if rep >= a.warmup:
                    runs.append(r)
            tm = lambda k: summarize([r["timings"].get(k, 0.0) for r in runs])  # noqa: E731
            ttft = [r["timings"]["t_image_ms"] + r["timings"].get("t_audio_ms", 0) + r["timings"]["t_embed_ms"]
                    + r["timings"]["t_prefill_ms"] for r in runs]
            emit({"mode": "pipeline", "variant": a.variant, "case": c["id"], "case_mode": c["mode"], "threads": th,
                  "t_load_ms": eng.t_load_ms, "t_image_ms": tm("t_image_ms"), "t_audio_ms": tm("t_audio_ms"),
                  "t_embed_ms": tm("t_embed_ms"), "t_prefill_ms": tm("t_prefill_ms"), "ttft_ms": summarize(ttft),
                  "decode_tok_s": tm("decode_tok_s"), "decode_tokens": runs[0]["timings"]["decode_tokens"],
                  "prefill_tokens": runs[0]["timings"]["prefill_tokens"],
                  "tokens32_equal_golden": runs[0]["tokens"][:32] == exp["tokens_32"], "rss_peak_mb": rss_peak_mb()})
        del eng


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["decoder", "encoders", "pipeline"])
    ap.add_argument("--models", default=".")
    ap.add_argument("--variant", default="q8")
    ap.add_argument("--graph", default=None)
    ap.add_argument("--threads", default="4")
    ap.add_argument("--contexts", default="216,725,1725")
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--spin", choices=["default", "on", "off"], default="default")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.threads = [int(x) for x in a.threads.split(",")]
    a.contexts = [int(x) for x in a.contexts.split(",")]
    a.spin = None if a.spin == "default" else a.spin == "on"
    if a.mode == "decoder" and not a.graph:
        a.graph = os.path.join(a.models, "onnx", a.variant, "decoder.onnx")
    dev = device_info()
    with open(a.out, "a") as fh:
        def emit(rec):
            rec.update({"tag": a.tag, "device": dev, "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            short = {k: (round(v["median"], 1) if isinstance(v, dict) and "median" in v else v) for k, v in rec.items()
                     if k not in ("device", "time", "graph")}
            print(json.dumps(short, ensure_ascii=False), flush=True)
        {"decoder": bench_decoder, "encoders": bench_encoders, "pipeline": bench_pipeline}[a.mode](a, emit)


if __name__ == "__main__":
    main()
