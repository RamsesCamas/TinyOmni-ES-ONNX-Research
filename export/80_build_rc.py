"""Paso 4 (borrador) · arma un paquete candidato v1.1.0 en staging/<nombre>/ a partir de candidatas ya validadas.

No toca package/ (v1.0.0). Las opciones reflejan las recomendaciones de la bitácora y se cambian por argumentos;
la decisión final es del punto de control A.

  decoder q4 : work/cand/q4r_gptq_vp   (GPTQ 4 bits + vocabulario español∪ASCII + next_token, accuracy_level=4)
  decoder q8 : package/onnx/q8 podado con el mismo vocabulario (accuracy_level=4) → work/cand/q8_vp
  image      : --vit {fp16 (package q8), fp32, w8, w8a4} (work/cand/vit_*)
  audio      : --window {30 (package), 10 (work/cand/aud10_w8)}
  embed      : package/onnx/q8/embed_tokens (q4 de onnx-community)
  prompts    : 31_build_prompts --audio-seconds W --generation --max-new-tokens 64 --repetition-stop 4,3 --prefill-chunk 256
  reference  : export/templates/reference_v110.py
Después: TINYOMNI_PKG=staging/<nombre> → 42_make_golden, 43_io_contract, 44_manifest.
"""
import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, WORK  # noqa: E402

PUB = ROOT / "package"
CAND = WORK / "cand"


def copy_graph(src: Path, dst_dir: Path, name: str):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for suf in ("", "_data"):
        s = src.parent / (src.name + suf)
        d = dst_dir / (name + ".onnx" + suf)
        shutil.copyfile(s, d)
        d.chmod(0o644)
    # el .onnx apunta a su archivo de datos por nombre: si cambia el nombre, se reescribe la referencia
    if src.name != name + ".onnx":
        import onnx
        m = onnx.load(str(dst_dir / (name + ".onnx")), load_external_data=False)
        for t in list(m.graph.initializer):
            for kv in t.external_data:
                if kv.key == "location":
                    kv.value = name + ".onnx_data"
        onnx.save_model(m, str(dst_dir / (name + ".onnx")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v1.1.0-rc")
    ap.add_argument("--window", type=int, default=10, choices=[10, 30])
    ap.add_argument("--vit", default="fp16", choices=["fp16", "fp32", "w8", "w8a4"])
    ap.add_argument("--default-variant", default="q4")
    ap.add_argument("--skip-golden", action="store_true")
    a = ap.parse_args()
    out = ROOT / "staging" / a.name
    if out.exists():
        shutil.rmtree(out)
    (out / "onnx").mkdir(parents=True)
    py = [sys.executable, "-P"]

    # decoder q8 podado (si no existe)
    if not (CAND / "q8_vp" / "decoder.onnx").exists():
        m63 = importlib.import_module("63_vocab_prune")
        import numpy as np
        m63.prune_graph(PUB / "onnx" / "q8", "q8_vp", np.load(CAND / "q4r_gptq_vp" / "vocab_map.npy"))
    vit = {"fp16": PUB / "onnx" / "q8" / "image_encoder.onnx", "fp32": CAND / "vit_fp32" / "image_encoder.onnx",
           "w8": CAND / "vit_w8" / "image_encoder.onnx", "w8a4": CAND / "vit_w8a4" / "image_encoder.onnx"}[a.vit]
    aud = PUB / "onnx" / "q8" / "audio_encoder.onnx" if a.window == 30 else CAND / "aud10_w8" / "audio_encoder.onnx"
    for v, dec in (("q4", CAND / "q4r_gptq_vp" / "decoder.onnx"), ("q8", CAND / "q8_vp" / "decoder.onnx")):
        d = out / "onnx" / v
        copy_graph(dec, d, "decoder")
        copy_graph(vit, d, "image_encoder")
        copy_graph(aud, d, "audio_encoder")
        copy_graph(PUB / "onnx" / "q8" / "embed_tokens.onnx", d, "embed_tokens")
    shutil.copyfile(PUB / "tokenizer.json", out / "tokenizer.json")
    shutil.copyfile(ROOT / "export" / "templates" / "reference_v110.py", out / "reference.py")
    shutil.copyfile(ROOT / "export" / "templates" / "README_v110.md", out / "README.md")
    (out / "golden").mkdir()
    shutil.copyfile(PUB / "golden" / "detok_cases.json", out / "golden" / "detok_cases.json")
    env = {**os.environ, "TINYOMNI_PKG": str(out)}
    subprocess.run(py + [str(ROOT / "export" / "31_build_prompts.py"), "--audio-seconds", str(a.window), "--generation",
                         "--max-new-tokens", "64", "--repetition-stop", "4,3", "--prefill-chunk", "256"], env=env, check=True)
    if not a.skip_golden:
        subprocess.run(py + [str(ROOT / "export" / "42_make_golden.py")], env=env, check=True)
        shutil.copyfile(ROOT / "export" / "templates" / "golden_README_v110.md", out / "golden" / "README.md")
        subprocess.run(py + [str(ROOT / "export" / "43_io_contract.py")], env=env, check=True)
    subprocess.run(py + [str(ROOT / "export" / "44_manifest.py"), "--default-variant", a.default_variant,
                         "--version", a.name.lstrip("v")], env=env, check=True)
    print("paquete candidato en", out)


if __name__ == "__main__":
    main()
