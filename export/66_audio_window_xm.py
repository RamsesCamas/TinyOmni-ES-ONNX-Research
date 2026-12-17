"""H7b · ventana de audio en Preguntar medida contra una referencia: XM3600 con pregunta hablada.

Es la misma tarea del entrenamiento (Phase 2, audio_vision): imagen de XM3600 + pregunta hablada → caption. Las 100
primeras de xm3600_es.json (las de la evaluación publicada); la pregunta rota entre las 8 plantillas del entrenamiento
(src/dataset_phase2.py::AudioVisionDataset.QUESTION_TEMPLATES), sintetizadas con edge-tts es-MX-DaliaNeural.
Texto de Preguntar «A» y posiciones 1D, como en el paquete. PyTorch fp32 + Whisper fp16.

Para W ∈ {30, 20, 15, 10} s: keyword overlap contra el caption real (IC 95 % bootstrap y diferencia pareada contra
W = 30), EOS, bucles y longitud. Escribe bitacora/mediciones/h7b_audio_window_xm.json y …_items.jsonl.
"""
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, ROOT, WORK  # noqa: E402
from tinyomni_audio import TrimmableWhisperEncoder, WhisperLogMel  # noqa: E402
from tinyomni_torch_ref import Prepared, TorchRef, square_448  # noqa: E402

sys.path.insert(0, str(MUE / "src"))
WINDOWS = [30, 20, 15, 10]
TEXT_A = "Responde en español a la pregunta del audio sobre la imagen."
TEMPLATES = ["¿Qué puedes ver en esta imagen?", "Describe lo que hay en la foto.", "¿Qué objetos hay en la imagen?",
             "Dime qué está pasando en esta escena.", "¿Puedes describir esta imagen para mí?",
             "¿Qué hay frente a la cámara?", "Necesito que me digas qué muestra esta foto.",
             "¿Qué elementos importantes ves en la imagen?"]
MED = ROOT / "bitacora" / "mediciones"


def loops(toks, n=4, k=3):
    c = {}
    for i in range(len(toks) - n + 1):
        g = tuple(toks[i:i + n])
        c[g] = c.get(g, 0) + 1
        if c[g] >= k:
            return True
    return False


def tts(i):
    import edge_tts
    import librosa
    d = WORK / "pt_cache" / "tts_train"
    d.mkdir(parents=True, exist_ok=True)
    mp3 = d / f"t{i}.mp3"
    if not mp3.exists() or mp3.stat().st_size == 0:
        asyncio.run(edge_tts.Communicate(TEMPLATES[i], "es-MX-DaliaNeural").save(str(mp3)))
    x, _ = librosa.load(str(mp3), sr=16000, mono=True)
    return x.astype(np.float32)


def boot(x, seed=0, n=2000):
    rng = np.random.default_rng(seed)
    x = np.asarray(x)
    b = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    from PIL import Image
    from rewards_v2 import reward_keyword_overlap
    ref = TorchRef(llm_dtype=torch.float32, whisper_dtype=torch.float16)
    logmel = WhisperLogMel(ref.fe.mel_filters).cuda().eval()
    enc = TrimmableWhisperEncoder(ref.whisper).eval()
    ids, m = ref.ids, ref.model.model
    pcms = [tts(i) for i in range(len(TEMPLATES))]
    samples = json.load(open(MUE / "data" / "phase3" / "xm3600_es.json"))[:100]

    @torch.no_grad()
    def answer(img, pcm, W):
        x = np.zeros(W * 16000, np.float32)
        x[:min(len(pcm), W * 16000)] = pcm[:W * 16000]
        a = ref.projector(enc(logmel(torch.from_numpy(x)[None].cuda()).half()).float())
        base = ref.proc(text=[ref.chat_text(TEXT_A)], images=[img], return_tensors="pt")
        prefix = torch.tensor([[ids["audio_start"]] + [ids["audio_pad"]] * a.shape[1] + [ids["audio_end"]]], device="cuda")
        idt = torch.cat([prefix, base["input_ids"].cuda()], 1)
        e = m.get_input_embeddings()(idt).float()
        im = torch.cat(m.get_image_features(base["pixel_values"].cuda(), base["image_grid_thw"].cuda(),
                                            return_dict=True).pooler_output, 0).float()
        e = e.masked_scatter((idt == ids["image_pad"]).unsqueeze(-1).expand_as(e), im)
        e = e.masked_scatter((idt == ids["audio_pad"]).unsqueeze(-1).expand_as(e), a.reshape(-1, 1024).float())
        S = idt.shape[1]
        pos = torch.arange(S, device="cuda").view(1, 1, -1).expand(3, 1, -1).clone()
        return ref.greedy(Prepared(idt, e, pos, S, None, None, None, None), 200)

    items = open(MED / "h7b_audio_window_xm_items.jsonl", "w")
    kw = {W: [] for W in WINDOWS}
    st = {W: {"eos": 0, "loop": 0, "len": []} for W in WINDOWS}
    for j, s in enumerate(samples):
        img = square_448(Image.open(s["image_path"]))
        pcm = pcms[j % len(TEMPLATES)]
        for W in WINDOWS:
            toks = answer(img, pcm, W)
            txt = ref.decode(toks)
            kw[W].append(reward_keyword_overlap([[{"content": txt}]], ground_truth=[s["ground_truth"]])[0])
            st[W]["eos"] += len(toks) < 200
            st[W]["loop"] += loops(toks)
            st[W]["len"].append(len(toks))
            items.write(json.dumps({"item": j, "W": W, "text": txt, "gt": s["ground_truth"], "kw": kw[W][-1]},
                                   ensure_ascii=False) + "\n")
        if (j + 1) % 20 == 0:
            print(j + 1, {W: round(float(np.mean(kw[W])), 4) for W in WINDOWS}, flush=True)
    res = {}
    for W in WINDOWS:
        d = np.array(kw[W]) - np.array(kw[30])
        res[W] = {"n": len(kw[W]), "kw": float(np.mean(kw[W])), "kw_ci95": boot(kw[W]),
                  "delta_vs_30": float(d.mean()), "delta_vs_30_ci95": boot(d), "eos": st[W]["eos"],
                  "loop": st[W]["loop"], "len_media": float(np.mean(st[W]["len"]))}
        print(W, res[W], flush=True)
    (MED / "h7b_audio_window_xm.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
