"""Fase de optimización · candidatas de encoders para medir en ARM (ronda A).

  work/cand/vit_fp32/image_encoder.onnx   preproceso + vision_encoder fp32 de onnx-community
  work/cand/vit_w8/image_encoder.onnx     preproceso + ViT con MatMulNBits de 8 bits (pesos), accuracy_level=0
  work/cand/vit_w8a4/image_encoder.onnx   igual, con accuracy_level=4
  work/cand/aud_w8a4/audio_encoder.onnx   audio_encoder publicado (30 s) con accuracy_level=4 en Whisper
  work/cand/aud10_w8/audio_encoder.onnx   ventana de 10 s: pcm [1,160000] → [1,500,1024] (solo para medir costo; la
                                          calidad de la ventana corta se evalúa en H7)
Reutiliza 24_build_image_and_embed (preproc_graph, clean_vision) y 40_assemble_variants (quantize, save, projector_nodes).
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from transformers import WhisperFeatureExtractor, WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OC_ONNX, PKG_ONNX, WHISPER_LOCAL, WORK  # noqa: E402
from tinyomni_audio import AudioEncoder, load_projector  # noqa: E402

m24 = importlib.import_module("24_build_image_and_embed")
m40 = importlib.import_module("40_assemble_variants")
m70 = importlib.import_module("70_make_candidates")
CAND = WORK / "cand"


def merged_vit(vis):
    vis, _ = m24.clean_vision(vis)
    return onnx.compose.merge_models(m24.preproc_graph(), vis, io_map=[("pixel_values", "pixel_values"),
                                                                      ("image_grid_thw", "image_grid_thw")])


def main():
    m40.save(merged_vit(onnx.load(str(OC_ONNX / "vision_encoder.onnx"))), CAND / "vit_fp32" / "image_encoder.onnx")
    m40.save(merged_vit(m40.quantize(onnx.load(str(OC_ONNX / "vision_encoder.onnx")), 8)),
             CAND / "vit_w8" / "image_encoder.onnx")
    m40.save(merged_vit(m40.quantize(onnx.load(str(OC_ONNX / "vision_encoder.onnx")), 8, accuracy_level=4)),
             CAND / "vit_w8a4" / "image_encoder.onnx")

    a = onnx.load(str(PKG_ONNX / "q8" / "audio_encoder.onnx"))
    m70.set_accuracy_level(a, 4)
    m40.save(a, CAND / "aud_w8a4" / "audio_encoder.onnx")

    # ventana de 10 s
    fe = WhisperFeatureExtractor.from_pretrained(str(WHISPER_LOCAL))
    w = WhisperModel.from_pretrained(str(WHISPER_LOCAL), dtype=torch.float32).encoder.eval()
    mod = AudioEncoder(fe.mel_filters, w, load_projector(WORK / "tinyomni_fixed" / "audio_projector.pt", "cpu")).eval()
    tmp = WORK / "aud10_fp32" / "audio_encoder.onnx"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    ex = torch.zeros(1, 160000)
    prog = torch.onnx.export(mod, (ex,), dynamo=True, input_names=["pcm"], output_names=["audio_features"],
                             opset_version=21, external_data=True, optimize=True)
    prog.save(str(tmp), external_data=True)
    m32 = onnx.load(str(tmp))
    q = m40.quantize(m32, 8, m40.projector_nodes(m32))
    m40.save(q, CAND / "aud10_w8" / "audio_encoder.onnx")
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(str(CAND / "aud10_w8" / "audio_encoder.onnx"), so, providers=["CPUExecutionProvider"])
    out = s.run(None, {"pcm": np.zeros((1, 160000), np.float32)})[0]
    print("aud10_w8:", s.get_inputs()[0].shape, "→", out.shape)
    for p in sorted(CAND.glob("*/*.onnx_data")):
        print(p.parent.name, p.name, f"{p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
