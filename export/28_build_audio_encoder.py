"""Paso 2.3: audio_encoder.onnx = log-mel + encoder de Whisper-small + AudioProjector.

Entrada `pcm` float32 [1,480000] (30 s, relleno con ceros; decisión 1.2) → `audio_features` float32 [1,1500,1024].

1. Paridad en torch: el log-mel (Conv1d con base DFT) contra WhisperFeatureExtractor, y el encoder completo
   contra HF Whisper fp32 + proyector.
2. Exporta fp32 (torch.onnx, dynamo) a work/audio_fp32/ y valida ORT contra torch.
3. Cuantiza el encoder de Whisper (el proyector queda en fp32) en dos variantes:
     dyn8 : quantize_dynamic int8 en los MatMul (pesos y activaciones int8; es lo que decía el plan)
     w8   : MatMulNBits de 8 bits solo en los pesos (activaciones en fp32)
4. WER en Common Voice ES (hf_test: el mismo test y el mismo orden que mels_test; primeros 100 clips) con cada
   variante ONNX + el LLM de PyTorch, contra la ruta de PyTorch con Whisper fp16 sobre el mismo audio crudo.
Escribe reports/28_audio_encoder.md. No copia nada a package/: eso se decide con el reporte.
"""
import io
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
from datasets import Audio, load_from_disk
from jiwer import wer
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from onnxruntime.quantization.quant_utils import QuantFormat
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, WhisperFeatureExtractor, WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, REPORTS, WHISPER_LOCAL, WORK  # noqa: E402
from tinyomni_audio import N_SAMPLES_30S, AudioEncoder, load_projector  # noqa: E402

HF_TEST = MUE / "data" / "common_voice_es" / "hf_test"
PROMPT = "Transcribe el siguiente audio en español:\n"
N_WER = 100


def load_clips(n):
    d = load_from_disk(str(HF_TEST)).cast_column("audio", Audio(decode=False))
    out = []
    for i in range(n):
        r = d[i]
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
        x = x.mean(1)
        if sr != 16000:
            x = librosa.resample(x, orig_sr=sr, target_sr=16000)
        out.append((x[:N_SAMPLES_30S].astype(np.float32), r["sentence"].strip()))
    return out


def pad30(x):
    return np.pad(x, (0, N_SAMPLES_30S - len(x)))[None].astype(np.float32)


def projector_matmul_nodes(model):
    """Nombres de los MatMul/Gemm cuyo peso es del proyector (no se cuantizan)."""
    proj_inits = {i.name for i in model.graph.initializer if "projector" in i.name}
    names = []
    for n in model.graph.node:
        if n.op_type in ("MatMul", "Gemm") and any(x in proj_inits for x in n.input):
            names.append(n.name)
    return names


def main():
    log = ["# 2.3 audio_encoder.onnx", ""]
    fe = WhisperFeatureExtractor.from_pretrained(str(WHISPER_LOCAL))
    whisper32 = WhisperModel.from_pretrained(str(WHISPER_LOCAL), dtype=torch.float32).encoder.eval()
    proj = load_projector(WORK / "tinyomni_fixed" / "audio_projector.pt", "cpu")
    mod = AudioEncoder(fe.mel_filters, whisper32, proj).eval()
    clips = load_clips(N_WER)

    # 1. paridad en torch
    mel_max, enc_max = 0.0, 0.0
    for x, _ in clips[:5]:
        pcm = pad30(x)
        hf_mel = fe(x, sampling_rate=16000, return_tensors="pt").input_features
        with torch.no_grad():
            my_mel = mod.logmel(torch.from_numpy(pcm))
            mel_max = max(mel_max, float((hf_mel - my_mel).abs().max()))
            ref = proj(whisper32(hf_mel).last_hidden_state)
            mine = mod(torch.from_numpy(pcm))
            enc_max = max(enc_max, float((ref - mine).abs().max()))
    log += [f"- log-mel torch contra WhisperFeatureExtractor (5 clips): max abs Δ = {mel_max:.3e}",
            f"- AudioEncoder torch contra HF Whisper fp32 + proyector: max abs Δ = {enc_max:.3e}"]

    # 2. exportación fp32
    out32 = WORK / "audio_fp32" / "audio_encoder.onnx"
    out32.parent.mkdir(parents=True, exist_ok=True)
    for f in out32.parent.glob("audio_encoder.onnx*"):
        f.unlink()
    ex = torch.from_numpy(pad30(clips[0][0]))
    prog = torch.onnx.export(mod, (ex,), dynamo=True, input_names=["pcm"], output_names=["audio_features"],
                             opset_version=21, external_data=True, optimize=True)
    prog.save(str(out32), external_data=True)
    m = onnx.load(str(out32))
    onnx.save_model(m, str(out32), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="audio_encoder.onnx_data", size_threshold=1024)
    for f in out32.parent.iterdir():
        if f.name not in ("audio_encoder.onnx", "audio_encoder.onnx_data"):
            f.unlink()
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s32 = ort.InferenceSession(str(out32), so, providers=["CPUExecutionProvider"])
    log.append(f"- fp32 exportado: E/S {[(i.name, i.shape, i.type) for i in s32.get_inputs()]} → "
               f"{[(o.name, o.shape, o.type) for o in s32.get_outputs()]}")
    with torch.no_grad():
        tref = mod(ex).numpy()
    o32 = s32.run(None, {"pcm": ex.numpy()})[0]
    log.append(f"- ORT fp32 contra torch fp32: max abs Δ = {np.abs(o32 - tref).max():.3e}")

    # 3. variantes cuantizadas
    excl = projector_matmul_nodes(m)
    log.append(f"- MatMul/Gemm del proyector excluidos de la cuantización: {excl}")
    variants = {"fp32": out32}
    p = WORK / "audio_variants" / "dyn8" / "audio_encoder.onnx"
    p.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(out32), str(p), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"],
                     nodes_to_exclude=excl, per_channel=False, use_external_data_format=True)
    variants["dyn8"] = p
    p = WORK / "audio_variants" / "w8" / "audio_encoder.onnx"
    p.parent.mkdir(parents=True, exist_ok=True)
    algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=False, accuracy_level=None,
                                        quant_format=QuantFormat.QOperator, bits=8)
    q = MatMulNBitsQuantizer(onnx.load(str(out32)), block_size=32, is_symmetric=False, accuracy_level=None,
                             algo_config=algo, nodes_to_exclude=excl)
    q.process()
    onnx.save_model(q.model.model, str(p), save_as_external_data=True, all_tensors_to_one_file=True,
                    location="audio_encoder.onnx_data", size_threshold=1024)
    variants["w8"] = p
    sizes = {k: sum(f.stat().st_size for f in v.parent.glob("audio_encoder.onnx*")) / 1e6 for k, v in variants.items()}
    sess = {k: ort.InferenceSession(str(v), so, providers=["CPUExecutionProvider"]) for k, v in variants.items()}

    # 4. WER
    dev = "cuda"
    llm = Qwen3_5ForConditionalGeneration.from_pretrained(str(WORK / "tinyomni_fixed"), dtype=torch.bfloat16,
                                                          attn_implementation="sdpa").to(dev).eval()
    tok = AutoTokenizer.from_pretrained(str(WORK / "tinyomni_fixed"))
    w16 = WhisperModel.from_pretrained(str(WHISPER_LOCAL), dtype=torch.float16).encoder.to(dev).eval()
    proj_gpu = load_projector(WORK / "tinyomni_fixed" / "audio_projector.pt", dev)
    ids_pad, ids_st, ids_en = (tok.convert_tokens_to_ids(t) for t in ("<|audio_pad|>", "<|audio_start|>", "<|audio_end|>"))
    prompt_ids = tok(PROMPT, add_special_tokens=False).input_ids
    emb = llm.model.get_input_embeddings()

    def transcribe(a):
        a = torch.as_tensor(a, device=dev)
        ids = torch.tensor([[ids_st] + [ids_pad] * a.shape[1] + [ids_en] + prompt_ids], device=dev)
        with torch.no_grad():
            e = emb(ids)
            e = e.masked_scatter((ids == ids_pad).unsqueeze(-1).expand_as(e), a.reshape(-1, a.shape[-1]).to(e.dtype))
            out = llm.generate(inputs_embeds=e, max_new_tokens=128, do_sample=False)
        return tok.decode(out[0], skip_special_tokens=True).lower()

    refs = [s.lower() for _, s in clips]
    hyps = {k: [] for k in ["torch_fp16"] + list(sess)}
    feat_dev = {k: 0.0 for k in sess}
    t_ort = {k: 0.0 for k in sess}
    for x, _ in clips:
        mel = fe(x, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        with torch.no_grad():
            a16 = proj_gpu(w16(mel.half()).last_hidden_state.float())
        hyps["torch_fp16"].append(transcribe(a16))
        pcm = pad30(x)
        for k, s in sess.items():
            t0 = time.perf_counter()
            a = s.run(None, {"pcm": pcm})[0]
            t_ort[k] += time.perf_counter() - t0
            feat_dev[k] = max(feat_dev[k], float(np.abs(a - a16.cpu().numpy()).max()))
            hyps[k].append(transcribe(a))
    log += ["", f"## WER en Common Voice ES (hf_test, primeros {N_WER} clips, mismo LLM bf16 y mismo protocolo que eval_final)", "",
            "| Ruta de audio | Tamaño (MB) | WER | max abs Δ contra torch fp16 | ms/clip ORT CPU (x86) |", "|---|---|---|---|---|",
            f"| torch Whisper fp16 (como en el entrenamiento) | — | {100 * wer(refs, hyps['torch_fp16']):.2f} % | — | — |"]
    for k in sess:
        log.append(f"| ONNX {k} | {sizes[k]:.1f} | {100 * wer(refs, hyps[k]):.2f} % | {feat_dev[k]:.3f} | "
                   f"{1e3 * t_ort[k] / len(clips):.0f} |")
    print("\n".join(log))
    (REPORTS / "28_audio_encoder.md").write_text("\n".join(log) + "\n")
    (REPORTS / "28_audio_hyps.json").write_text(json.dumps({"refs": refs, **hyps}, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
