"""Paso 1.1b: el checkpoint publicado tiene prefijos de claves rotos. Este script:

1. Normaliza las claves publicadas:
     model.language_model.language_model.language_model.* -> model.language_model.*
     model.language_model.visual.*                        -> model.visual.*
2. Fusiona a mano base + adaptador LoRA (checkpoints/grpo_unified/final): W + (alpha/r)·B@A.
3. Compara (1) contra (2) y (1) contra la base, por grupo, y escribe reports/12_published_weights.md.

No escribe pesos; solo lee.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, QWEN_BASE_LOCAL, REPORTS, TINYOMNI_DIR  # noqa: E402

PUB = TINYOMNI_DIR / "model.safetensors"
BASE = QWEN_BASE_LOCAL / "model.safetensors-00001-of-00001.safetensors"
ADAPTER = MUE / "checkpoints" / "grpo_unified" / "final"


def remap(k: str) -> str:
    k = k.replace("model.language_model.language_model.language_model.", "model.language_model.", 1)
    k = k.replace("model.language_model.visual.", "model.visual.", 1)
    return k


def group(name: str) -> str:
    if ".visual." in name or name.startswith("model.visual"):
        return "visual"
    if "embed_tokens" in name:
        return "embed_tokens"
    m = re.search(r"\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj|conv1d|A_log|dt_bias|q_norm|k_norm|input_layernorm|post_attention_layernorm|norm)\b", name)
    return "LLM." + (m.group(1) if m else name)


def main():
    cfg = json.loads((ADAPTER / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    if cfg.get("use_rslora"):
        scale = cfg["lora_alpha"] / (cfg["r"] ** 0.5)
    ad = load_file(str(ADAPTER / "adapter_model.safetensors"))
    # base_model.model.<clave>.lora_A.weight -> <clave>.weight
    lora = defaultdict(dict)
    for k, v in ad.items():
        m = re.match(r"base_model\.model\.(.*)\.lora_([AB])(?:\.default)?\.weight$", k)
        if not m:
            raise SystemExit(f"clave de adaptador no reconocida: {k}")
        lora[m.group(1) + ".weight"][m.group(2)] = v.float()

    stats = defaultdict(lambda: {"n": 0, "pub_eq_base": 0, "pub_vs_merge_max": 0.0, "pub_vs_merge_n": 0,
                                 "merge_rel_err_max": 0.0})
    unmatched_lora = set(lora)
    with safe_open(PUB, "pt") as fp, safe_open(BASE, "pt") as fb:
        base_keys = set(fb.keys())
        for kp in fp.keys():
            k = remap(kp)
            if k not in base_keys:
                raise SystemExit(f"clave publicada sin par en la base tras remapear: {kp} -> {k}")
            p, b = fp.get_tensor(kp), fb.get_tensor(k)
            g = group(k)
            s = stats[g]
            s["n"] += 1
            if torch.equal(p, b):
                s["pub_eq_base"] += 1
            if k in lora:
                unmatched_lora.discard(k)
                A, B = lora[k]["A"], lora[k]["B"]
                merged = b.float() + scale * (B @ A)
                d = (p.float() - merged).abs().max().item()
                delta = (scale * (B @ A)).abs().max().item()
                s["pub_vs_merge_n"] += 1
                s["pub_vs_merge_max"] = max(s["pub_vs_merge_max"], d)
                s["merge_rel_err_max"] = max(s["merge_rel_err_max"], d / max(delta, 1e-12))
        only_base = sorted(base_keys - {remap(k) for k in fp.keys()})

    lines = ["# 1.1b Verificación del checkpoint publicado", "",
             f"Adaptador: `{ADAPTER}` (r={cfg['r']}, alpha={cfg['lora_alpha']}, escala={scale}, objetivos={cfg['target_modules']})", "",
             "| Grupo | Tensores | Idénticos a la base | Con LoRA | max abs(pub − (base + s·B@A)) | max (error / max abs LoRA Δ) |",
             "|---|---|---|---|---|---|"]
    for g in sorted(stats):
        s = stats[g]
        lines.append(f"| {g} | {s['n']} | {s['pub_eq_base']} | {s['pub_vs_merge_n']} | "
                     f"{s['pub_vs_merge_max']:.3e} | {s['merge_rel_err_max']:.3e} |")
    lines += ["", f"Tensores LoRA sin pareja en el publicado: {len(unmatched_lora)} {sorted(unmatched_lora)[:5]}",
              f"Claves solo en la base tras remapear ({len(only_base)}): {only_base[:6]}{' …' if len(only_base) > 6 else ''}"]
    out = "\n".join(lines)
    print(out)
    (REPORTS / "12_published_weights.md").write_text(out + "\n")


if __name__ == "__main__":
    main()
