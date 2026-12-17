#!/usr/bin/env python3
"""Convierte prompts.json, cases.json y los expected.json del paquete a texto plano para tinyomni_bench (C++),
para no depender de un parser JSON en el binario. Escribe <models>/bench_data/.

  modes.txt                      una línea por modo: nombre S next_position img_a img_b aud_a aud_b (aud = -1 -1 si no hay)
  ids_<modo>.txt                 input_ids separados por espacios
  pos_<modo>.txt                 3 líneas: position_ids[0..2]
  eos.txt                        ids de fin
  cases.txt                      id modo
  expected_<variante>_<id>.txt   tokens esperados (golden) de esa variante
"""
import json
import os
import sys

models = sys.argv[1] if len(sys.argv) > 1 else "."
out = os.path.join(models, "bench_data")
os.makedirs(out, exist_ok=True)
P = json.load(open(os.path.join(models, "prompts.json")))
with open(os.path.join(out, "modes.txt"), "w") as f:
    for name, m in P["modes"].items():
        a = m["audio_pad_span"] or [-1, -1]
        f.write(f"{name} {m['length']} {m['next_position']} {m['image_pad_span'][0]} {m['image_pad_span'][1]} {a[0]} {a[1]}\n")
        open(os.path.join(out, f"ids_{name}.txt"), "w").write(" ".join(map(str, m["input_ids"])) + "\n")
        open(os.path.join(out, f"pos_{name}.txt"), "w").write("\n".join(" ".join(map(str, r)) for r in m["position_ids"]) + "\n")
open(os.path.join(out, "eos.txt"), "w").write(" ".join(map(str, P["eos_token_ids"])) + "\n")
cases = json.load(open(os.path.join(models, "golden", "cases.json")))
open(os.path.join(out, "cases.txt"), "w").write("".join(f"{c['id']} {c['mode']}\n" for c in cases))
for v in os.listdir(os.path.join(models, "golden")):
    vdir = os.path.join(models, "golden", v)
    if not os.path.isdir(vdir) or v == "inputs":
        continue
    for c in cases:
        e = os.path.join(vdir, c["id"], "expected.json")
        if os.path.exists(e):
            toks = json.load(open(e))["tokens"]
            open(os.path.join(out, f"expected_{v}_{c['id']}.txt"), "w").write(" ".join(map(str, toks)) + "\n")
print("bench_data listo en", out)
