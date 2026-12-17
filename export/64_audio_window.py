"""H7 · ventana de audio más corta en Preguntar (PyTorch fp32 + Whisper fp16, como en el entrenamiento).

Para W ∈ {30, 20, 15, 10, 8, 5} s, la pregunta hablada se rellena con ceros hasta W segundos (no se recorta a su
duración exacta: eso ya se probó y rompe el EOS, reports/14). El log-mel se calcula con WhisperLogMel sobre esos W
segundos (sin relleno a 30 s) y el encoder recortable da W·50 tokens de audio.

Mide, sobre las 50 fotos de VizWiz de work/pt_cache (Preguntar, texto A, posiciones 1D), contra W = 30:
  - EOS antes de 200 tokens, bucle (un 4-grama de tokens repetido ≥ 3 veces), longitud
  - respuesta idéntica, primeros 32 tokens idénticos, keyword overlap entre la respuesta con W y con W = 30
Y en transcripción (100 clips de Common Voice ES; los ≥ W s se omiten y se reportan): WER y fracción con EOS.
Escribe bitacora/mediciones/h7_audio_window.json y …_items.jsonl.
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, ROOT, WORK  # noqa: E402
from tinyomni_audio import TrimmableWhisperEncoder, WhisperLogMel  # noqa: E402
from tinyomni_torch_ref import TorchRef  # noqa: E402

sys.path.insert(0, str(MUE / "src"))
WINDOWS = [30, 20, 15, 10, 8, 5]
TEXT_A = "Responde en español a la pregunta del audio sobre la imagen."
MED = ROOT / "bitacora" / "mediciones"


def loops(toks, n=4, k=3):
    c = {}
    for i in range(len(toks) - n + 1):
        g = tuple(toks[i:i + n])
        c[g] = c.get(g, 0) + 1
        if c[g] >= k:
            return True
    return False


def main():
    from jiwer import wer
    from PIL import Image
    from rewards_v2 import reward_keyword_overlap
    m28 = importlib.import_module("28_build_audio_encoder")
    ref = TorchRef(llm_dtype=torch.float32, whisper_dtype=torch.float16)
    logmel = WhisperLogMel(ref.fe.mel_filters).cuda().eval()
    enc = TrimmableWhisperEncoder(ref.whisper).eval()
    ids = ref.ids
    m = ref.model.model

    @torch.no_grad()
    def audio_emb(pcm, W):
        x = np.zeros(W * 16000, np.float32)
        x[:min(len(pcm), W * 16000)] = pcm[:W * 16000]
        mel = logmel(torch.from_numpy(x)[None].cuda())
        return ref.projector(enc(mel.half()).float())

    @torch.no_grad()
    def ask(img, a):
        base = ref.proc(text=[ref.chat_text(TEXT_A)], images=[img], return_tensors="pt")
        prefix = torch.tensor([[ids["audio_start"]] + [ids["audio_pad"]] * a.shape[1] + [ids["audio_end"]]], device="cuda")
        idt = torch.cat([prefix, base["input_ids"].cuda()], 1)
        e = m.get_input_embeddings()(idt).float()
        im = torch.cat(m.get_image_features(base["pixel_values"].cuda(), base["image_grid_thw"].cuda(), return_dict=True).pooler_output, 0).float()
        e = e.masked_scatter((idt == ids["image_pad"]).unsqueeze(-1).expand_as(e), im)
        e = e.masked_scatter((idt == ids["audio_pad"]).unsqueeze(-1).expand_as(e), a.reshape(-1, 1024).float())
        S = idt.shape[1]
        pos = torch.arange(S, device="cuda").view(1, 1, -1).expand(3, 1, -1).clone()
        from tinyomni_torch_ref import Prepared
        return ref.greedy(Prepared(idt, e, pos, S, None, None, None, None), 200), S

    items = open(MED / "h7_audio_window_items.jsonl", "w")
    cache = sorted((WORK / "pt_cache").glob("vz_preguntar_*.npz"))
    res = {"windows": WINDOWS, "preguntar": {}, "wer": {}}
    base_out = {}
    for W in WINDOWS:
        st = {"n": 0, "eos": 0, "loop": 0, "same": 0, "same32": 0, "kw_vs_30": [], "len": [], "prefill_tokens": None}
        for f in cache:
            z = np.load(f)
            pcm = z["pcm"][0]
            nz = np.flatnonzero(np.abs(pcm) > 0)
            pcm = pcm[: (nz[-1] + 1 if len(nz) else 0)]
            img = Image.fromarray(z["image_u8"][0])
            toks, S = ask(img, audio_emb(pcm, W))
            st["prefill_tokens"] = S
            if W == 30:
                base_out[f.stem] = toks
            b = base_out[f.stem]
            st["n"] += 1
            st["eos"] += len(toks) < 200
            st["loop"] += loops(toks)
            st["same"] += toks == b
            st["same32"] += toks[:32] == b[:32]
            st["len"].append(len(toks))
            st["kw_vs_30"].append(reward_keyword_overlap([[{"content": ref.decode(toks)}]], ground_truth=[ref.decode(b)])[0])
            items.write(json.dumps({"W": W, "item": f.stem, "text": ref.decode(toks), "n_tokens": len(toks)},
                                   ensure_ascii=False) + "\n")
        st["kw_vs_30"] = float(np.mean(st["kw_vs_30"]))
        st["len"] = float(np.mean(st["len"]))
        res["preguntar"][W] = st
        print("Preguntar W =", W, st, flush=True)

    clips = m28.load_clips(100)
    tok = ref.tok
    prompt = tok("Transcribe el siguiente audio en español:\n", add_special_tokens=False).input_ids
    for W in WINDOWS:
        refs, hyps, eos, skipped = [], [], 0, 0
        for x, s in clips:
            if len(x) > W * 16000:
                skipped += 1
                continue
            a = audio_emb(x, W)
            idt = torch.tensor([[ids["audio_start"]] + [ids["audio_pad"]] * a.shape[1] + [ids["audio_end"]] + prompt], device="cuda")
            with torch.no_grad():
                e = m.get_input_embeddings()(idt).float()
                e = e.masked_scatter((idt == ids["audio_pad"]).unsqueeze(-1).expand_as(e), a.reshape(-1, 1024).float())
            S = idt.shape[1]
            from tinyomni_torch_ref import Prepared
            pos = torch.arange(S, device="cuda").view(1, 1, -1).expand(3, 1, -1).clone()
            toks = ref.greedy(Prepared(idt, e, pos, S, None, None, None, None), 128)
            eos += len(toks) < 128
            refs.append(s.lower())
            hyps.append(ref.decode(toks).lower())
        res["wer"][W] = {"n": len(refs), "omitidos_mas_largos_que_W": skipped, "wer": float(wer(refs, hyps)), "eos": eos}
        print("WER W =", W, res["wer"][W], flush=True)
    (MED / "h7_audio_window.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
