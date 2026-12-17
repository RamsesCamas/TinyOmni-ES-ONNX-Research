"""Paso 2.5: package/prompts.json, generado con el procesador de HF y get_rope_index, no a mano.

Por modo guarda: el texto, la plantilla renderizada, input_ids, los tramos [inicio, fin) de image_pad y
audio_pad, position_ids [3,S], next_position (= max(position_ids)+1; en Describir NO es S porque la imagen
comprime posiciones) y el esquema de posiciones. Las decisiones vienen del SPEC congelado.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoProcessor
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, REPORTS, WORK  # noqa: E402

MODES = {
    "describir": {"text": "Describe esta imagen en español.", "audio": False, "positions": "mrope"},
    "preguntar": {"text": "Responde en español a la pregunta del audio sobre la imagen.", "audio": True, "positions": "1d"},
}
MAX_PIXELS = 256 * 28 * 28


def span(ids, tid):
    idx = np.flatnonzero(np.asarray(ids) == tid)
    assert len(idx) and np.all(np.diff(idx) == 1), "el placeholder no es contiguo"
    return [int(idx[0]), int(idx[-1]) + 1]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-seconds", type=int, default=30)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--repetition-stop", default="", help="n,k: freno de repeticiones (p. ej. 4,3); vacío = sin freno")
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--generation", action="store_true", help="escribe el bloque generation (v1.1.0)")
    a = ap.parse_args()
    AUDIO_TOKENS = a.audio_seconds * 50
    src = WORK / "tinyomni_fixed"
    proc = AutoProcessor.from_pretrained(str(src), max_pixels=MAX_PIXELS)
    tok = proc.tokenizer
    cfg = AutoConfig.from_pretrained(str(src))
    with torch.device("meta"):
        m = Qwen3_5Model(cfg)
    t = tok.convert_tokens_to_ids
    special = {k: t(v) for k, v in dict(audio_start="<|audio_start|>", audio_pad="<|audio_pad|>", audio_end="<|audio_end|>",
                                         vision_start="<|vision_start|>", image_pad="<|image_pad|>", vision_end="<|vision_end|>",
                                         im_start="<|im_start|>", im_end="<|im_end|>", endoftext="<|endoftext|>").items()}
    dummy = Image.new("RGB", (448, 448), (127, 127, 127))
    out = {"version": 1, "model": "RamsesCamas/TinyOmni-ES-0.8B", "image_size": 448, "image_layout": "NHWC uint8 RGB",
           "image_tokens": 196, "sample_rate": 16000, "audio_samples": a.audio_seconds * 16000, "audio_tokens": AUDIO_TOKENS,
           "eos_token_ids": [special["im_end"], special["endoftext"]], "max_new_tokens": 200,
           "special_token_ids": special, "modes": {}}
    if a.generation:
        out["version"] = 2
        rs = [int(x) for x in a.repetition_stop.split(",")] if a.repetition_stop else None
        out["max_new_tokens"] = a.max_new_tokens
        out["generation"] = {"max_new_tokens": a.max_new_tokens, "prefill_chunk": a.prefill_chunk,
                             "repetition_stop": {"ngram": rs[0], "count": rs[1]} if rs else None}
    lines = ["# 2.5 prompts.json", ""]
    for mode, c in MODES.items():
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": c["text"]}]}]
        chat = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = proc(text=[chat], images=[dummy], return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        assert enc["image_grid_thw"].tolist() == [[1, 28, 28]]
        if c["audio"]:
            ids = [special["audio_start"]] + [special["audio_pad"]] * AUDIO_TOKENS + [special["audio_end"]] + ids
        S = len(ids)
        if c["positions"] == "mrope":
            pos, _ = m.get_rope_index(torch.tensor([ids]), image_grid_thw=enc["image_grid_thw"],
                                      attention_mask=torch.ones(1, S, dtype=torch.long))
            pos = pos[:, 0].tolist()
        else:
            pos = [list(range(S))] * 3
        nxt = int(max(max(r) for r in pos)) + 1
        entry = {"text": c["text"], "chat_template": chat, "positions_scheme": c["positions"],
                 "input_ids": ids, "length": S,
                 "image_pad_span": span(ids, special["image_pad"]),
                 "audio_pad_span": span(ids, special["audio_pad"]) if c["audio"] else None,
                 "position_ids": pos, "next_position": nxt}
        assert entry["image_pad_span"][1] - entry["image_pad_span"][0] == 196
        out["modes"][mode] = entry
        lines.append(f"- {mode}: S={S}, image_pad={entry['image_pad_span']}, audio_pad={entry['audio_pad_span']}, "
                     f"posiciones={c['positions']}, next_position={nxt}")
    (PKG / "prompts.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    lines.append(f"- tamaño: {(PKG / 'prompts.json').stat().st_size / 1e3:.0f} kB")
    print("\n".join(lines))
    (REPORTS / ("31_prompts.md" if PKG.name == "package" else f"31_prompts_{PKG.name}.md")).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
