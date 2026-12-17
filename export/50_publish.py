"""Paso 5: publicación en Hugging Face (aprobada por el usuario el 2026-12-16/17).

  --onnx      crea RamsesCamas/TinyOmni-ES-0.8B-ONNX (público) y sube package/ en un solo commit
  --original  sube a RamsesCamas/TinyOmni-ES-0.8B el model.safetensors con las claves corregidas y el README
              corregido, en un solo commit
  --verify    compara el repo -ONNX contra manifest.json (tamaños y SHA-256 de LFS) y comprueba que el original
              cargue con 0 claves faltantes
Usa el login guardado (hf auth login), no HF_TOKEN.
"""
import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, REPORTS, WORK  # noqa: E402

ONNX_REPO = "RamsesCamas/TinyOmni-ES-0.8B-ONNX"
ORIG_REPO = "RamsesCamas/TinyOmni-ES-0.8B"
ORIG_REV = "defdeb8a17557305777b12da48e447480f8fabae"


def publish_onnx(api):
    api.create_repo(ONNX_REPO, repo_type="model", private=False, exist_ok=False)
    info = api.upload_folder(repo_id=ONNX_REPO, folder_path=str(PKG), repo_type="model",
                             commit_message="TinyOmni-ES-0.8B ONNX v1.0.0: paquetes q8 (por defecto) y q4, contrato, golden y reference.py")
    print("ONNX publicado:", info.commit_url)
    return info.oid


def publish_original(api):
    cur = api.model_info(ORIG_REPO).sha
    if cur != ORIG_REV:
        raise SystemExit(f"el repo original cambió desde la revisión fijada ({cur} ≠ {ORIG_REV}); revisar antes de subir")
    ops = [CommitOperationAdd("model.safetensors", str(WORK / "tinyomni_fixed" / "model.safetensors")),
           CommitOperationAdd("README.md", str(WORK / "original_card" / "README.md"))]
    info = api.create_commit(ORIG_REPO, ops, parent_commit=ORIG_REV,
                             commit_message="Corrige los nombres de clave de model.safetensors (los tensores no cambian), 18 DeltaNet + 6 de atención en la tarjeta y enlace al repo ONNX")
    print("original actualizado:", info.commit_url)
    return info.oid


def verify(api):
    man = json.loads((PKG / "manifest.json").read_text())
    files = {f.rfilename: f for f in api.model_info(ONNX_REPO, files_metadata=True).siblings}
    bad = []
    for e in man["shared"] + [x for v in man["variants"].values() for x in v["files"]]:
        f = files.get(e["path"])
        sha = f.lfs.sha256 if f and f.lfs else None
        if f is None or f.size != e["size"] or (sha and sha != e["sha256"]):
            bad.append(e["path"])
    local = {p.relative_to(PKG).as_posix() for p in PKG.rglob("*") if p.is_file()}
    missing = sorted(local - set(files))
    print(f"-ONNX: {len(files)} archivos en el Hub; del manifest con tamaño/SHA distinto: {bad}; locales sin subir: {missing[:5]}")

    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    m, info = Qwen3_5ForConditionalGeneration.from_pretrained(ORIG_REPO, dtype=torch.bfloat16, output_loading_info=True)
    counts = {k: len(v) for k, v in info.items()}
    print("original desde el Hub:", counts)
    return not bad and not missing and counts["missing_keys"] == 0 and counts["unexpected_keys"] == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--original", action="store_true")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    api = HfApi()
    rep = REPORTS / "50_publish.json"
    out = json.loads(rep.read_text()) if rep.exists() else {}
    if a.onnx:
        out["onnx_commit"] = publish_onnx(api)
    if a.original:
        out["original_commit"] = publish_original(api)
    if a.verify:
        out["verify_ok"] = verify(api)
    print(json.dumps(out))
    (REPORTS / "50_publish.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
