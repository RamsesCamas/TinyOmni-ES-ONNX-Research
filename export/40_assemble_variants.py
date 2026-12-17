"""Paso 2 (final): arma package/onnx/q8 y package/onnx/q4 desde fuentes reproducibles.

| Archivo            | q8 (por defecto)                         | q4 (la del PDF)                          |
|--------------------|------------------------------------------|------------------------------------------|
| decoder.onnx       | work/decoder_fp32 → MatMulNBits de 8 bits, accuracy_level=4 | work/decoder_fp32 → MatMulNBits de 4 bits |
| image_encoder.onnx | preproceso + vision_encoder_fp16 (oc)    | preproceso + vision_encoder_q4 (oc)      |
| audio_encoder.onnx | work/audio_fp32 → Whisper con MatMulNBits de 8 bits; proyector fp32 (los dos iguales) |
| embed_tokens.onnx  | embed_tokens_q4 (oc), igual en los dos                                               |
Cuantización: bloque 32, asimétrica, RTN (MatMulNBitsQuantizer de ORT 1.32.0), validada en 21.
Escribe reports/40_variants.md con tamaños y SHA-256.
"""
import hashlib
import importlib
import shutil
import sys
from pathlib import Path

import onnx
import onnxruntime as ort
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from onnxruntime.quantization.quant_utils import QuantFormat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OC_ONNX, PKG_ONNX, REPORTS, WORK  # noqa: E402

m24 = importlib.import_module("24_build_image_and_embed")


def quantize(model, bits, exclude=(), accuracy_level=None):
    algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=False, accuracy_level=accuracy_level,
                                        quant_format=QuantFormat.QOperator, bits=bits)
    q = MatMulNBitsQuantizer(model, block_size=32, is_symmetric=False, accuracy_level=accuracy_level, algo_config=algo,
                             nodes_to_exclude=list(exclude))
    q.process()
    return q.model.model


def save(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for f in path.parent.glob(path.name + "*"):
        f.unlink()
    onnx.save_model(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                    location=path.name + "_data", size_threshold=1024)
    so = ort.SessionOptions()
    so.log_severity_level = 3
    ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])  # validación: ORT CPU crea la sesión


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def projector_nodes(m):
    """MatMul del AudioProjector: los únicos con una dimensión de 2048 (768→2048 y 2048→1024); Whisper solo usa 768/3072."""
    init = {i.name: tuple(i.dims) for i in m.graph.initializer}
    out = [n.name for n in m.graph.node if n.op_type in ("MatMul", "Gemm")
           and any(x in init and 2048 in init[x] for x in n.input)]
    assert len(out) == 2, out
    return out


def main():
    log = ["# Paquetes q8 y q4", ""]
    old_q4 = PKG_ONNX / "q4" / "decoder.onnx_data"
    old_sha = sha(old_q4) if old_q4.exists() else None

    dec32 = WORK / "decoder_fp32" / "decoder.onnx"
    save(quantize(onnx.load(str(dec32)), 4), PKG_ONNX / "q4" / "decoder.onnx")
    new_sha = sha(PKG_ONNX / "q4" / "decoder.onnx_data")
    log.append(f"- decoder q4 reconstruido; SHA-256 del .onnx_data igual al de 22: {old_sha == new_sha if old_sha else 'sin previo'}")
    # accuracy_level=4 (cómputo int8 por bloques): sin él, ORT 1.32 no tiene kernel rápido de 8 bits en CPU y el decode
    # cae a 1.2 tok/s (reports/45, 46). Aprobado por el usuario el 2026-12-17 (CONSTRAINTS C10).
    qd = quantize(onnx.load(str(dec32)), 8, accuracy_level=4)
    assert all(any(a.name == "accuracy_level" and a.i == 4 for a in n.attribute)
               for n in qd.graph.node if n.op_type == "MatMulNBits")
    save(qd, PKG_ONNX / "q8" / "decoder.onnx")

    for v in ("q8", "q4"):  # se carga de nuevo cada vez: save_model convierte el proto en memoria a referencias externas
        save(onnx.load(str(OC_ONNX / "embed_tokens_q4.onnx")), PKG_ONNX / v / "embed_tokens.onnx")

    for v, src in (("q8", "vision_encoder_fp16.onnx"), ("q4", "vision_encoder_q4.onnx")):
        vis, notes = m24.clean_vision(onnx.load(str(OC_ONNX / src)))
        merged = onnx.compose.merge_models(m24.preproc_graph(), vis, io_map=[("pixel_values", "pixel_values"),
                                                                            ("image_grid_thw", "image_grid_thw")])
        save(merged, PKG_ONNX / v / "image_encoder.onnx")
        log.append(f"- image_encoder {v}: preproceso + {src} ({'; '.join(notes)})")

    a32 = onnx.load(str(WORK / "audio_fp32" / "audio_encoder.onnx"))
    excl = projector_nodes(a32)
    aq = quantize(a32, 8, excl)
    save(aq, PKG_ONNX / "q8" / "audio_encoder.onnx")
    for f in ("audio_encoder.onnx", "audio_encoder.onnx_data"):
        shutil.copyfile(PKG_ONNX / "q8" / f, PKG_ONNX / "q4" / f)
    n_nbits = sum(1 for n in aq.graph.node if n.op_type == "MatMulNBits")
    log.append(f"- audio_encoder (q8 = q4): {n_nbits} MatMulNBits de 8 bits; proyector en fp32 (excluidos: {excl})")

    log += ["", "| Variante | Archivo | MB | SHA-256 |", "|---|---|---|---|"]
    for v in ("q8", "q4"):
        tot = 0
        for f in sorted((PKG_ONNX / v).iterdir()):
            f.chmod(0o644)
            tot += f.stat().st_size
            log.append(f"| {v} | {f.name} | {f.stat().st_size / 1e6:.1f} | `{sha(f)[:16]}…` |")
        log.append(f"| {v} | **total** | **{tot / 1e6:.0f}** | |")
    print("\n".join(log))
    (REPORTS / "40_variants.md").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
