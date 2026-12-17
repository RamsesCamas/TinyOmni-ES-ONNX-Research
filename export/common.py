"""Rutas y constantes compartidas por los scripts de exportación.

Las revisiones fijadas aquí son las del SPEC.md; cambiarlas es una desviación.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THIRD = ROOT / "third_party"
OC_DIR = THIRD / "onnx-community" / "Qwen3.5-0.8B-ONNX"
OC_ONNX = OC_DIR / "onnx"
PKG = Path(os.environ["TINYOMNI_PKG"]).resolve() if os.environ.get("TINYOMNI_PKG") else ROOT / "package"  # paquete destino
PKG_ONNX = PKG / "onnx"
REPORTS = ROOT / "reports"
WORK = ROOT / "work"  # intermedios grandes, fuera del paquete

MUE = Path("/home/ramses/Research/MultimodalUnifiedEncoders")
QWEN_BASE_LOCAL = MUE / "models" / "Qwen3.5-0.8B"
WHISPER_LOCAL = MUE / "models" / "whisper-small"

REV = {
    "RamsesCamas/TinyOmni-ES-0.8B": "defdeb8a17557305777b12da48e447480f8fabae",
    "onnx-community/Qwen3.5-0.8B-ONNX": "8fe9dbe3fb39fe902e18df9be84b6a0ac77ae0f6",
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "openai/whisper-small": "973afd24965f72e36ca33b3055d56a652f456b4d",
}

TINYOMNI_DIR = THIRD / "TinyOmni-ES-0.8B"

IMAGE_SIZE = 448
SAMPLE_RATE = 16000
