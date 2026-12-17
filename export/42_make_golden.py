"""Paso 3.2: package/golden/, generado con reference.py sobre los .onnx finales (ORT CPU).

Casos (SPEC): Describir → VizWiz_val_00000170 y VizWiz_val_00000057; Preguntar → VizWiz_val_00002311,
VizWiz_val_00000302 y VizWiz_val_00000203 (la pregunta, con edge-tts es-MX-DaliaNeural, ya en work/preguntar_cmp).

Estructura:
  golden/cases.json
  golden/inputs/<id>/image_u8.npy [1,448,448,3] uint8 · image.png · pcm.npy [1,480000] float32 · question.wav · question.txt
  golden/<variante>/tolerances.json
  golden/<variante>/<id>/image_features.npy · audio_features.npy · inputs_embeds.npy · position_ids.npy · expected.json

Tolerancias (aprobación pendiente, CONSTRAINTS C9): 10 × la máxima diferencia observada entre 6 configuraciones
de ORT (hilos {1,4,6} × optimización {ALL, BASIC}), como estimación de la variación entre kernels; con un piso de 1e-4.
"""
import importlib.util
import json
import shutil
import sys
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, REPORTS, WORK  # noqa: E402

spec = importlib.util.spec_from_file_location("reference", str(PKG / "reference.py"))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

CASES = [
    ("d1_falda", "describir", "VizWiz_val_00000170", None),
    ("d2_almohada", "describir", "VizWiz_val_00000057", None),
    ("p1_billete", "preguntar", "VizWiz_val_00002311", "¿De qué denominación es este billete?"),
    ("p2_playera", "preguntar", "VizWiz_val_00000302", "¿Qué playera es esta?"),
    ("p3_laptop", "preguntar", "VizWiz_val_00000203", "¿Está abierta la pantalla de la laptop?"),
]
SRC = WORK / "preguntar_cmp"
GOLD = PKG / "golden"
CONFIGS = [(t, lvl) for t in (1, 4, 6) for lvl in ("ALL", "BASIC")]


def engine(variant, threads, level="ALL"):
    e = reference.TinyOmni(str(PKG), threads=threads, variant=variant)
    if level != "ALL":  # recrea las sesiones con otro nivel de optimización (cambia los kernels fusionados)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.log_severity_level = 3
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        d = PKG / "onnx" / variant
        e.s_image = ort.InferenceSession(str(d / "image_encoder.onnx"), so, providers=["CPUExecutionProvider"])
        e.s_audio = ort.InferenceSession(str(d / "audio_encoder.onnx"), so, providers=["CPUExecutionProvider"])
        e.s_embed = ort.InferenceSession(str(d / "embed_tokens.onnx"), so, providers=["CPUExecutionProvider"])
        e.s_dec = ort.InferenceSession(str(d / "decoder.onnx"), so, providers=["CPUExecutionProvider"])
    return e


def write_wav(path, pcm):
    x = np.clip(np.round(pcm * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())


def main():
    if GOLD.exists():
        keep = GOLD / "detok_cases.json"
        tmp = WORK / "detok_cases.json"
        shutil.copyfile(keep, tmp)
        shutil.rmtree(GOLD)
        GOLD.mkdir(parents=True)
        shutil.copyfile(tmp, keep)
    cases = []
    for cid, mode, src, q in CASES:
        d = GOLD / "inputs" / cid
        d.mkdir(parents=True)
        shutil.copyfile(SRC / f"{src}.png", d / "image.png")
        from PIL import Image
        u8 = np.asarray(Image.open(d / "image.png").convert("RGB"), dtype=np.uint8)[None]
        np.save(d / "image_u8.npy", u8)
        entry = {"id": cid, "mode": mode, "source": f"VizWiz {src} (CC BY 4.0)"}
        if mode == "preguntar":
            pcm = np.load(SRC / f"{src}_pcm16k.npy").astype(np.float32)
            n_aud = json.load(open(PKG / "prompts.json"))["audio_samples"]
            np.save(d / "pcm.npy", np.pad(pcm[:n_aud], (0, n_aud - len(pcm[:n_aud])))[None].astype(np.float32))
            write_wav(d / "question.wav", pcm)
            (d / "question.txt").write_text(q + "\n", encoding="utf-8")
            entry.update({"question_es": q, "question_tts": "edge-tts es-MX-DaliaNeural",
                          "question_seconds": round(len(pcm) / 16000, 2)})
        cases.append(entry)
    (GOLD / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1))

    log = ["# 3.2 Casos golden", ""]
    for variant in sorted(d.name for d in (PKG / "onnx").iterdir() if d.is_dir()):
        vdir = GOLD / variant
        runs = {}
        for t, lvl in CONFIGS:
            eng = engine(variant, t, lvl)
            for c in cases:
                ind = GOLD / "inputs" / c["id"]
                img = np.load(ind / "image_u8.npy")
                pcm = np.load(ind / "pcm.npy") if c["mode"] == "preguntar" else None
                # la referencia (4 hilos, ALL) genera completo; las demás solo los 32 tokens que se comparan
                mnt = None if (t, lvl) == (4, "ALL") else 32
                runs[(t, lvl, c["id"])] = eng.run(c["mode"], img, pcm, max_new_tokens=mnt)
        # referencia = 4 hilos, ALL (lo que usa la app por defecto)
        maxdiff = {"image_features": 0.0, "audio_features": 0.0, "inputs_embeds": 0.0}
        tok_agree = {}
        for c in cases:
            base = runs[(4, "ALL", c["id"])]
            agree = 0
            for t, lvl in CONFIGS:
                r = runs[(t, lvl, c["id"])]
                for k in maxdiff:
                    if base[k] is not None:
                        maxdiff[k] = max(maxdiff[k], float(np.abs(r[k] - base[k]).max()))
                agree += r["tokens"][:32] == base["tokens"][:32]
            tok_agree[c["id"]] = f"{agree}/{len(CONFIGS)}"
            od = vdir / c["id"]
            od.mkdir(parents=True)
            np.save(od / "image_features.npy", base["image_features"])
            if base["audio_features"] is not None:
                np.save(od / "audio_features.npy", base["audio_features"])
            np.save(od / "inputs_embeds.npy", base["inputs_embeds"])
            np.save(od / "position_ids.npy", base["position_ids"])
            fl = base["first_logits"]
            top5 = [int(i) for i in np.argsort(-fl)[:5]]
            exp = {"tokens": base["tokens"], "text": base["text"], "tokens_32": base["tokens"][:32],
                   "top5_first_step": top5, "top5_first_step_logits": [float(fl[i]) for i in top5],
                   "prefill_tokens": base["timings"]["prefill_tokens"], "variant": variant,
                   **({"trace_32": base["trace"], "stop_reason": base["stop_reason"]} if "trace" in base else {}),
                   "onnxruntime": ort.__version__, "threads": 4}
            (od / "expected.json").write_text(json.dumps(exp, ensure_ascii=False, indent=1))
            log.append(f"- {variant}/{c['id']}: «{base['text']}» (32 tokens iguales en {tok_agree[c['id']]} configuraciones)")
        tol = {k + "_max_abs": max(10 * v, 1e-4) for k, v in maxdiff.items()}
        if "trace" in runs[(4, "ALL", cases[0]["id"])]:
            tol["tie_margin"] = 0.5  # [propuesto] divergencias aceptadas solo en casi empates del golden (bitacora/11)
        tol.update({"parity_tokens": 32, "min_cases_ok": 4,
                    "metodo": "10 × máx. |Δ| observada entre hilos {1,4,6} × optimización {ALL,BASIC} en x86 (ORT "
                              f"{ort.__version__}), con piso de 1e-4. Pendiente de confirmar en ARM (RPi 5).",
                    "observado_max_abs": maxdiff})
        (vdir / "tolerances.json").write_text(json.dumps(tol, ensure_ascii=False, indent=1))
        log.append(f"- {variant}: variación observada {maxdiff} → tolerancias {{"
                   + ", ".join(f"{k}: {v:.2e}" for k, v in tol.items() if k.endswith("_max_abs") and not isinstance(v, dict)) + "}")
    total = sum(f.stat().st_size for f in GOLD.rglob("*") if f.is_file())
    log.append(f"- tamaño de golden/: {total / 1e6:.1f} MB")
    print("\n".join(log))
    (REPORTS / ("42_golden.md" if PKG.name == "package" else f"42_golden_{PKG.name}.md")).write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
