"""Paso 2.2b (diagnóstico): calidad de las variantes del ViT y su efecto en el texto final.

Variantes:
  oc_fp32 / oc_fp16 / oc_q4  → vision_encoder{,_fp16,_q4} de onnx-community
  my_q4                      → vision_encoder fp32 de onnx-community cuantizado con MatMulNBitsQuantizer
                               (4 bits, bloque 32, asimétrico) solo en los MatMul; pos_embed y el resto en fp32
  my_w8                      → igual, pero con 8 bits (pesos; activaciones en fp32)
Métricas: coseno por token contra PyTorch fp32 y efecto en Describir (decoder PyTorch fp32, greedy de 32 tokens,
M-RoPE), con las 10 imágenes de work/preguntar_cmp.
Solo mide: no cambia el paquete. Escribe reports/25_vit_variants.md.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OC_ONNX, REPORTS, WORK  # noqa: E402
from tinyomni_torch_ref import TorchRef  # noqa: E402
import importlib  # noqa: E402

quantize_q4 = importlib.import_module("21_validate_quantizer").quantize_q4


def build_my_q4():
    out = WORK / "vit_my_q4" / "vision_encoder_my_q4.onnx"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    q = quantize_q4(onnx.load(str(OC_ONNX / "vision_encoder.onnx")))
    onnx.save_model(q, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=out.name + "_data", size_threshold=1024)
    return out


def build_my_w8():
    """MatMulNBits de 8 bits solo en los pesos (activaciones fp32), bloque 32, asimétrico."""
    from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
    from onnxruntime.quantization.quant_utils import QuantFormat
    out = WORK / "vit_my_w8" / "vision_encoder_my_w8.onnx"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=False, accuracy_level=None,
                                        quant_format=QuantFormat.QOperator, bits=8)
    qq = MatMulNBitsQuantizer(onnx.load(str(OC_ONNX / "vision_encoder.onnx")), block_size=32, is_symmetric=False,
                              accuracy_level=None, algo_config=algo)
    qq.process()
    q = qq.model.model
    onnx.save_model(q, str(out), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=out.name + "_data", size_threshold=1024)
    return out


def main():
    so = ort.SessionOptions()
    so.log_severity_level = 3
    paths = {"oc_fp32": OC_ONNX / "vision_encoder.onnx", "oc_fp16": OC_ONNX / "vision_encoder_fp16.onnx",
             "oc_q4": OC_ONNX / "vision_encoder_q4.onnx", "my_q4": build_my_q4(), "my_w8": build_my_w8()}
    S = {k: ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"]) for k, p in paths.items()}
    sizes = {k: sum(f.stat().st_size for f in p.parent.glob(p.name + "*")) / 1e6 for k, p in paths.items()}
    ref = TorchRef(llm_dtype=torch.float32)
    text = "Describe esta imagen en español."
    stats = {k: {"cos_min": 1.0, "cos_mean": [], "same32": 0, "same_text": 0} for k in S}
    examples = []
    pngs = sorted((WORK / "preguntar_cmp").glob("*.png"))
    for p in pngs:
        img = Image.open(p).convert("RGB")
        prep = ref.prepare(img, text, None, "mrope")
        base_toks = ref.greedy(prep, 32)
        enc = ref.proc.image_processor(images=[img], return_tensors="pt")
        tf = prep.image_embeds.cpu().numpy()
        ex = {"img": p.stem, "torch": ref.decode(base_toks)}
        for k, s in S.items():
            dt = np.float16 if "float16" in s.get_inputs()[0].type else np.float32
            of = s.run(None, {"pixel_values": enc["pixel_values"].numpy().astype(dt),
                              "image_grid_thw": enc["image_grid_thw"].numpy()})[0].astype(np.float32)
            cos = (tf * of).sum(-1) / (np.linalg.norm(tf, axis=-1) * np.linalg.norm(of, axis=-1))
            stats[k]["cos_min"] = min(stats[k]["cos_min"], float(cos.min()))
            stats[k]["cos_mean"].append(float(cos.mean()))
            # mismo prefill, pero con las features de esta variante en las filas de image_pad
            e = prep.inputs_embeds.clone()
            mask = (prep.input_ids == ref.ids["image_pad"])[0]
            e[0, mask] = torch.from_numpy(of).to(e.device)
            alt = type(prep)(prep.input_ids, e, prep.position_ids, prep.next_position, None, None, None, None)
            toks = ref.greedy(alt, 32)
            stats[k]["same32"] += int(toks == base_toks)
            stats[k]["same_text"] += int(ref.decode(toks) == ex["torch"])
            ex[k] = ref.decode(toks)
        examples.append(ex)
        print(ex)
    lines = ["# 2.2b Variantes del ViT: calidad de las features y efecto en Describir", "",
             f"{len(pngs)} imágenes 448×448 (VizWiz-val); decoder PyTorch fp32; greedy de 32 tokens.", "",
             "| Variante | Tamaño (MB) | Coseno medio | Coseno mínimo por token | 32 tokens idénticos a PyTorch |",
             "|---|---|---|---|---|"]
    for k, st in stats.items():
        lines.append(f"| {k} | {sizes[k]:.1f} | {np.mean(st['cos_mean']):.4f} | {st['cos_min']:.4f} | "
                     f"{st['same32']}/{len(pngs)} |")
    lines += ["", "## Ejemplos", ""]
    for ex in examples:
        lines.append(f"- **{ex['img']}**: torch «{ex['torch']}»")
        for k in S:
            lines.append(f"  - {k}: «{ex[k]}»")
    (REPORTS / "25_vit_variants.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:10 + len(S)]))


if __name__ == "__main__":
    main()
