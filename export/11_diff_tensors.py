"""Paso 1.1 (decisión 5 del PDF): diff tensor por tensor de TinyOmni-ES contra Qwen3.5-0.8B.

Agrupa por módulo y por tipo de proyección y escribe reports/11_diff_tensors.md.
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import QWEN_BASE_LOCAL, REPORTS, TINYOMNI_DIR  # noqa: E402

TINY = TINYOMNI_DIR / "model.safetensors"
BASE = QWEN_BASE_LOCAL / "model.safetensors-00001-of-00001.safetensors"


def group(name: str) -> str:
    n = re.sub(r"\.\d+\.", ".N.", name)
    if "visual" in n:
        return "visual"
    if "embed_tokens" in n:
        return "embed_tokens"
    if "lm_head" in n:
        return "lm_head"
    if n.startswith("mtp"):
        return "mtp"
    m = re.search(r"\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj|gate_proj|up_proj|down_proj|conv1d|A_log|dt_bias|norm|q_norm|k_norm|input_layernorm|post_attention_layernorm)\b", n)
    return "LLM." + (m.group(1) if m else n)


def main():
    rows = defaultdict(lambda: [0, 0, 0.0])  # iguales, distintos, max|Δ|
    only_t, only_b = [], []
    with safe_open(TINY, "pt") as ft, safe_open(BASE, "pt") as fb:
        kt, kb = set(ft.keys()), set(fb.keys())
        only_t = sorted(kt - kb)
        only_b = sorted(kb - kt)
        for k in sorted(kt & kb):
            a, b = ft.get_tensor(k), fb.get_tensor(k)
            g = group(k)
            if a.shape != b.shape:
                rows[g][1] += 1
                continue
            if torch.equal(a, b):
                rows[g][0] += 1
            else:
                rows[g][1] += 1
                rows[g][2] = max(rows[g][2], (a.float() - b.float()).abs().max().item())
    lines = ["# 1.1 Diff de tensores: TinyOmni-ES-0.8B contra Qwen3.5-0.8B", "",
             f"- TinyOmni: `{TINY}`", f"- Base: `{BASE}`", "",
             "| Grupo | Iguales | Distintos | max abs Δ |", "|---|---|---|---|"]
    for g in sorted(rows):
        i, d, m = rows[g]
        lines.append(f"| {g} | {i} | {d} | {m:.3e} |")
    lines += ["", f"Solo en TinyOmni ({len(only_t)}): {only_t[:10]}",
              f"Solo en base ({len(only_b)}): {only_b[:10]}{' …' if len(only_b) > 10 else ''}"]
    out = "\n".join(lines)
    print(out)
    (REPORTS / "11_diff_tensors.md").write_text(out + "\n")


if __name__ == "__main__":
    main()
