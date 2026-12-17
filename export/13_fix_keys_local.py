"""Paso 1.1c: copia local de TinyOmni-ES con las claves corregidas (work/tinyomni_fixed/).

Solo renombra claves; los tensores se copian bit a bit. Después verifica que
from_pretrained cargue sin claves faltantes ni inesperadas y que cada tensor
cargado sea idéntico al publicado.
"""
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TINYOMNI_DIR, WORK  # noqa: E402

OUT = WORK / "tinyomni_fixed"


def remap(k: str) -> str:
    k = k.replace("model.language_model.language_model.language_model.", "model.language_model.", 1)
    k = k.replace("model.language_model.visual.", "model.visual.", 1)
    return k


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tensors = {}
    with safe_open(TINYOMNI_DIR / "model.safetensors", "pt") as f:
        for k in f.keys():
            nk = remap(k)
            assert nk not in tensors, nk
            tensors[nk] = f.get_tensor(k)
    save_file(tensors, str(OUT / "model.safetensors"), metadata={"format": "pt"})
    for name in ["config.json", "generation_config.json", "processor_config.json", "tokenizer_config.json",
                 "chat_template.jinja", "tokenizer.json", "audio_projector.py", "audio_projector.pt"]:
        shutil.copyfile(TINYOMNI_DIR / name, OUT / name)

    from transformers import Qwen3_5ForConditionalGeneration
    m, info = Qwen3_5ForConditionalGeneration.from_pretrained(str(OUT), dtype=torch.bfloat16, output_loading_info=True)
    print({k: len(v) for k, v in info.items()}, {k: sorted(v)[:5] for k, v in info.items() if v})
    sd = m.state_dict()
    bad = [k for k, v in tensors.items() if not torch.equal(sd[k], v)]
    print("tensores cargados distintos al archivo:", len(bad), bad[:5])
    if any(len(v) for v in info.values()) or bad:
        raise SystemExit("FALLA: la copia corregida no carga limpia")
    print("OK:", OUT)


if __name__ == "__main__":
    main()
