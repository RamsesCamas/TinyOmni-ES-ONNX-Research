"""Validación de punta a punta de los paquetes q8 y q4 con reference.py (entradas crudas: PNG de 448 y PCM).

1. 10 imágenes de VizWiz × 2 modos: tokens de reference.py (ORT, paquete completo) contra PyTorch fp32 (con
   Whisper fp16 como en el entrenamiento). Se reportan los casos con 32 tokens idénticos, el top-1 del primer
   paso y los textos.
2. WER en Common Voice ES (los 100 clips de hf_test) con el audio_encoder final del paquete (w8, proyector fp32)
   + el LLM bf16 de PyTorch, con el mismo protocolo que 28.
Escribe reports/41_e2e.md.
"""
import importlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from jiwer import wer
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, PKG_ONNX, REPORTS, WORK  # noqa: E402
from tinyomni_torch_ref import TorchRef  # noqa: E402

spec = importlib.util.spec_from_file_location("reference", str(PKG / "reference.py"))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
m28 = importlib.import_module("28_build_audio_encoder")
TEXT = {"describir": ("Describe esta imagen en español.", "mrope"),
        "preguntar": ("Responde en español a la pregunta del audio sobre la imagen.", "1d")}


def main():
    ref = TorchRef(llm_dtype=torch.float32)
    engines = {v: reference.TinyOmni(str(PKG), threads=8, variant=v) for v in ("q8", "q4")}
    cmp_dir = WORK / "preguntar_cmp"
    stats = {v: {"eq32": 0, "top1": 0} for v in engines}
    texts = []
    n = 0
    for png in sorted(cmp_dir.glob("*.png")):
        img = Image.open(png).convert("RGB")
        u8 = np.asarray(img, dtype=np.uint8)[None]
        pcm = np.load(cmp_dir / f"{png.stem}_pcm16k.npy")
        pcm30 = np.pad(pcm, (0, 480000 - len(pcm)))[None].astype(np.float32)
        for mode, (text, pos) in TEXT.items():
            p = ref.prepare(img, text, pcm if mode == "preguntar" else None, pos)
            pt, ptl = ref.greedy(p, 32, return_first_logits=True)
            row = {"img": png.stem, "mode": mode, "PT": ref.decode(pt)}
            for v, eng in engines.items():
                r = eng.run(mode, u8, pcm30 if mode == "preguntar" else None, max_new_tokens=32)
                stats[v]["eq32"] += r["tokens"] == pt
                stats[v]["top1"] += int(np.argmax(r["first_logits"])) == int(ptl.argmax())
                row[v] = r["text"]
            n += 1
            texts.append(row)
            print(row)
    lines = ["# Validación de punta a punta de los paquetes (reference.py con entradas crudas contra PyTorch fp32)", "",
             f"{n} ejecuciones (10 imágenes de VizWiz × 2 modos), greedy de 32 tokens, ORT {ort.__version__} CPU.", "",
             "| Paquete | 32 tokens idénticos a PyTorch | top-1 del primer paso igual |", "|---|---|---|"]
    for v in engines:
        lines.append(f"| {v} | {stats[v]['eq32']}/{n} | {stats[v]['top1']}/{n} |")

    # WER con el audio final del paquete
    clips = m28.load_clips(m28.N_WER)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s_aud = ort.InferenceSession(str(PKG_ONNX / "q8" / "audio_encoder.onnx"), so, providers=["CPUExecutionProvider"])
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    dev = "cuda"
    llm = Qwen3_5ForConditionalGeneration.from_pretrained(str(WORK / "tinyomni_fixed"), dtype=torch.bfloat16,
                                                          attn_implementation="sdpa").to(dev).eval()
    tok = AutoTokenizer.from_pretrained(str(WORK / "tinyomni_fixed"))
    ip, ist, ien = (tok.convert_tokens_to_ids(t) for t in ("<|audio_pad|>", "<|audio_start|>", "<|audio_end|>"))
    pids = tok(m28.PROMPT, add_special_tokens=False).input_ids
    emb = llm.model.get_input_embeddings()
    refs, hyps = [], []
    for x, s in clips:
        a = torch.as_tensor(s_aud.run(None, {"pcm": m28.pad30(x)})[0], device=dev)
        ids = torch.tensor([[ist] + [ip] * a.shape[1] + [ien] + pids], device=dev)
        with torch.no_grad():
            e = emb(ids)
            e = e.masked_scatter((ids == ip).unsqueeze(-1).expand_as(e), a.reshape(-1, a.shape[-1]).to(e.dtype))
            out = llm.generate(inputs_embeds=e, max_new_tokens=128, do_sample=False)
        refs.append(s.lower())
        hyps.append(tok.decode(out[0], skip_special_tokens=True).lower())
    lines += ["", f"WER del `audio_encoder.onnx` final (w8, proyector fp32), 100 clips de Common Voice ES: "
              f"**{100 * wer(refs, hyps):.2f} %** (PyTorch fp16 con el mismo audio: 21.24 %)", "", "## Textos", ""]
    for r in texts:
        lines.append(f"- {r['img']} / {r['mode']}: PT «{r['PT']}» · q8 «{r['q8']}» · q4 «{r['q4']}»")
    (REPORTS / "41_e2e.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
