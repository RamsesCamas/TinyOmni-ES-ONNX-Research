"""Paso 1.3: plantilla de texto y posiciones para el modo Preguntar.

10 casos de VizWiz-val (fotos tomadas por personas ciegas; no se usaron en el entrenamiento). Cada pregunta se
traduce al español y se sintetiza con edge-tts es-MX-DaliaNeural, la misma voz del entrenamiento
(src/dataset_phase2.py). El audio se rellena a 30 s (decisión 1.2).

Condiciones (texto × posiciones):
  A = "Responde en español a la pregunta del audio sobre la imagen."
  B = "¿Qué puedes ver en esta imagen?" (plantilla del entrenamiento)
  posiciones: 1d (lo que vio Preguntar en la Phase 2) o mrope (nativo de Qwen3.5)
Referencia que la app no puede usar: C = la pregunta misma como texto, que es como se entrenó (audio + el mismo texto).

Escribe reports/15_preguntar.md y reports/15_preguntar.json. Guarda las entradas en work/preguntar_cmp/.
"""
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import edge_tts
import librosa
import numpy as np
import torch
from datasets import load_from_disk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, REPORTS, WORK  # noqa: E402
from tinyomni_torch_ref import TorchRef, square_448  # noqa: E402

VOICE = "es-MX-DaliaNeural"
CASES = [  # (question_id, pregunta en español)
    ("VizWiz_val_00000011", "¿De qué color es esto?"),
    ("VizWiz_val_00000170", "¿De qué color es esta falda?"),
    ("VizWiz_val_00000002", "¿Cuál es el título de este libro?"),
    ("VizWiz_val_00000028", "¿Es una mujer?"),
    ("VizWiz_val_00000057", "¿Qué hay en la funda de la almohada?"),
    ("VizWiz_val_00000203", "¿Está abierta la pantalla de la laptop?"),
    ("VizWiz_val_00000302", "¿Qué playera es esta?"),
    ("VizWiz_val_00000547", "¿Qué tipo de teléfono es este?"),
    ("VizWiz_val_00000096", "¿Esto tiene cafeína o es descafeinado?"),
    ("VizWiz_val_00002311", "¿De qué denominación es este billete?"),
]
TEXT_A = "Responde en español a la pregunta del audio sobre la imagen."
TEXT_B = "¿Qué puedes ver en esta imagen?"
OUT = WORK / "preguntar_cmp"


async def tts(text, path):
    await edge_tts.Communicate(text, VOICE).save(str(path))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds = load_from_disk(str(MUE / "data" / "vizwiz"))["val"]
    idx = {q: i for i, q in enumerate(ds["question_id"])}
    ref = TorchRef(llm_dtype=torch.float32, whisper_dtype=torch.float16)
    rows = []
    for qid, q_es in CASES:
        r = ds[idx[qid]]
        img = square_448(r["image"])
        img.save(OUT / f"{qid}.png")
        mp3 = OUT / f"{qid}.mp3"
        if not mp3.exists() or mp3.stat().st_size == 0:
            asyncio.run(tts(q_es, mp3))
        pcm, _ = librosa.load(str(mp3), sr=16000, mono=True)
        pcm = pcm.astype(np.float32)
        np.save(OUT / f"{qid}_pcm16k.npy", pcm)
        cons = Counter(r["answers"]).most_common(1)[0][0]
        row = {"qid": qid, "pregunta_en": r["question"], "pregunta_es": q_es, "respuesta_vizwiz": cons,
               "audio_s": round(len(pcm) / 16000, 2)}
        for name, text in (("A", TEXT_A), ("B", TEXT_B), ("C_ref", q_es)):
            for pos in ("1d", "mrope"):
                p = ref.prepare(img, text, pcm, pos)
                row[f"{name}_{pos}"] = ref.decode(ref.greedy(p, 200))
        p = ref.prepare(img, "Describe esta imagen en español.", None, "mrope")
        row["describir"] = ref.decode(ref.greedy(p, 200))
        row["prefill_tokens"] = int(ref.prepare(img, TEXT_A, pcm, "1d").input_ids.shape[1])
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    (REPORTS / "15_preguntar.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))

    md = ["# 1.3 Plantilla y posiciones para Preguntar (10 casos de VizWiz-val, PyTorch fp32, greedy)", "",
          f"- A = «{TEXT_A}»", f"- B = «{TEXT_B}» (plantilla del entrenamiento)",
          "- C_ref = la pregunta como texto, igual que en el entrenamiento. **No es viable en la app** (requeriría ASR); solo sirve de referencia.",
          "- 1d = posiciones secuenciales (lo que vio Preguntar en la Phase 2); mrope = M-RoPE nativo.",
          f"- Audio: edge-tts {VOICE} → 16 kHz → relleno a 30 s. Prefill ≈ {rows[0]['prefill_tokens']} tokens.", ""]
    for r in rows:
        md += [f"## {r['qid']}: «{r['pregunta_es']}» (VizWiz: *{r['respuesta_vizwiz']}*)", "",
               "| Condición | Respuesta |", "|---|---|"]
        for k in ("A_1d", "A_mrope", "B_1d", "B_mrope", "C_ref_1d", "C_ref_mrope", "describir"):
            md.append(f"| {k} | {r[k].strip().replace('|', '/').replace(chr(10), ' ')} |")
        md.append("")
    (REPORTS / "15_preguntar.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
