"""Paso 3.4: package/manifest.json, con lo que descarga la app (por variante) y el nombre, tamaño y SHA-256 de cada archivo.

La app arma la URL como https://huggingface.co/RamsesCamas/TinyOmni-ES-0.8B-ONNX/resolve/<revisión>/<path>.
Se recomienda fijar la revisión (el commit) en la app, no usar `main`.
"""
import hashlib
import json
import sys
from pathlib import Path

import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG  # noqa: E402


def entry(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return {"path": p.relative_to(PKG).as_posix(), "size": p.stat().st_size, "sha256": h.hexdigest()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--default-variant", default="q8")
    ap.add_argument("--version", default="1.0.0")
    a = ap.parse_args()
    shared = [entry(PKG / "prompts.json"), entry(PKG / "tokenizer.json")]
    variants = {}
    for v in sorted(d.name for d in (PKG / "onnx").iterdir() if d.is_dir()):
        files = [entry(f) for f in sorted((PKG / "onnx" / v).iterdir())]
        variants[v] = {"files": files, "total_bytes": sum(f["size"] for f in files) + sum(f["size"] for f in shared)}
    man = {"package": "RamsesCamas/TinyOmni-ES-0.8B-ONNX", "version": a.version, "onnxruntime": ort.__version__,
           "default_variant": a.default_variant, "url_template": "https://huggingface.co/RamsesCamas/TinyOmni-ES-0.8B-ONNX/resolve/{revision}/{path}",
           "layout": "Cada archivo se guarda en <dir_modelos>/<path>; cada .onnx necesita su .onnx_data al lado.",
           "shared": shared, "variants": variants}
    (PKG / "manifest.json").write_text(json.dumps(man, indent=1))
    for v, d in variants.items():
        print(v, f"{d['total_bytes'] / 1e9:.3f} GB", len(d["files"]) + len(shared), "archivos")


if __name__ == "__main__":
    main()
