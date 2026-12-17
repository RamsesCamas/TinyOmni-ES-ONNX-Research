"""Paso 1.2 (decisión 1 del PDF): WER con audio rellenado a 30 s contra recortado a su duración real.

Protocolo copiado de MultimodalUnifiedEncoders/scripts/eval_final.py::eval_audio:
mels_test/*.pt ordenados, los primeros n; Whisper fp16; AudioProjector; prompt
"Transcribe el siguiente audio en español:\n"; greedy con max_new_tokens=128; WER de jiwer
sobre minúsculas.

Diferencias con eval_final, también registradas en CONSTRAINTS.md:
- Carga work/tinyomni_fixed (las claves corregidas del checkpoint publicado) en vez de base + PEFT.
- Atención sdpa en vez de flash_attention_2, que no está instalado.
- El encoder se llama con TrimmableWhisperEncoder en las dos condiciones (con 3000 frames
  equivale a WhisperEncoder; se verifica en la primera muestra).

Condición "recorte": mel[:, :F] con F = N//160 y N = duración[ms]·16. El resto es relleno del
extractor; se verifica que los frames posteriores sean constantes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from jiwer import wer
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, REPORTS, WHISPER_LOCAL, WORK  # noqa: E402
from tinyomni_audio import HOP, TrimmableWhisperEncoder, load_projector  # noqa: E402

CV = MUE / "data" / "common_voice_es"
MELS = CV / "mels_test"
TSV = CV / "cv-corpus-24.0-2025-12-05" / "es"
PROMPT = "Transcribe el siguiente audio en español:\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    dev = "cuda"

    model = Qwen3_5ForConditionalGeneration.from_pretrained(str(WORK / "tinyomni_fixed"), dtype=torch.bfloat16,
                                                            attn_implementation="sdpa").to(dev).eval()
    tok = AutoTokenizer.from_pretrained(str(WORK / "tinyomni_fixed"))
    whisper_full = WhisperModel.from_pretrained(str(WHISPER_LOCAL), dtype=torch.float16)
    hf_enc = whisper_full.encoder.to(dev).eval()
    enc = TrimmableWhisperEncoder(hf_enc).eval()
    proj = load_projector(WORK / "tinyomni_fixed" / "audio_projector.pt", dev)
    pad_id, st_id, en_id = (tok.convert_tokens_to_ids(t) for t in ("<|audio_pad|>", "<|audio_start|>", "<|audio_end|>"))
    prompt_ids = tok(PROMPT, add_special_tokens=False).input_ids
    emb = model.model.get_input_embeddings()

    test = pd.read_csv(TSV / "test.tsv", sep="\t", low_memory=False)
    dur = pd.read_csv(TSV / "clip_durations.tsv", sep="\t").set_index("clip")["duration[ms]"]
    files = sorted(MELS.glob("*.pt"))[: args.n]

    def transcribe(mel):
        with torch.no_grad():
            feats = enc(mel.half())
            a = proj(feats.float())
            ids = torch.tensor([[st_id] + [pad_id] * a.shape[1] + [en_id] + prompt_ids], device=dev)
            e = emb(ids)
            mask = (ids == pad_id).unsqueeze(-1).expand_as(e)
            e = e.masked_scatter(mask, a.reshape(-1, a.shape[-1]).to(e.dtype))
            out = model.generate(inputs_embeds=e, max_new_tokens=128, do_sample=False)
        return tok.decode(out[0], skip_special_tokens=True).lower(), a.shape[1]

    refs, hyp_pad, hyp_trim, rows = [], [], [], []
    nonconst = 0
    checked_equiv = False
    t0 = time.time()
    for f in files:
        i = int(f.stem)
        d = torch.load(f, map_location="cpu", weights_only=False)
        mel = d["mel"].float().unsqueeze(0).to(dev)
        assert str(test.sentence[i]).strip() == d["text"], f"desalineado en {i}"
        n_samples = int(round(dur[test.path[i]] * 16))
        F_ = min(n_samples // HOP, 3000)
        tail = mel[0, :, F_ + 2:]
        if tail.numel() and (tail.max() - tail.min()).item() > 1e-3:
            nonconst += 1
        if not checked_equiv:
            with torch.no_grad():
                ref_h = hf_enc(mel.half()).last_hidden_state
                my_h = enc(mel.half())
            print("equivalencia encoder (3000 frames) max abs:", (ref_h - my_h).abs().max().item())
            checked_equiv = True
        ref = d["text"].strip().lower()
        hp, tp = transcribe(mel)
        ht, tt = transcribe(mel[:, :, :F_])
        refs.append(ref); hyp_pad.append(hp); hyp_trim.append(ht)
        rows.append({"i": i, "ref": ref, "pad": hp, "trim": ht, "tok_pad": tp, "tok_trim": tt, "dur_ms": int(dur[test.path[i]])})
    el = time.time() - t0
    w_pad, w_trim = wer(refs, hyp_pad), wer(refs, hyp_trim)
    mean_tok = sum(r["tok_trim"] for r in rows) / len(rows)
    out = {"n": len(rows), "wer_pad": w_pad, "wer_trim": w_trim, "delta_pp": 100 * (w_trim - w_pad),
           "tokens_pad": 1500, "tokens_trim_mean": mean_tok, "tail_no_constante": nonconst, "segundos": el}
    print(json.dumps(out, indent=1))
    with open(REPORTS / f"14_audio_trim_n{args.n}.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (REPORTS / f"14_audio_trim_n{args.n}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
