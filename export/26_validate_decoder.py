"""Paso 2.4b: validación del decoder.

Con las mismas entradas (inputs_embeds y position_ids preparados en PyTorch), en los 10 casos de VizWiz y en los
dos modos, compara:
  PT        : PyTorch fp32 (tinyomni_torch_ref.greedy)
  onnx_fp32 : work/decoder_fp32 (pesos intercambiados + Slice), con embeddings exactos para los pasos de decode
  onnx_q4   : package/onnx/decoder.onnx, con embeddings exactos (aísla el efecto de cuantizar el decoder)
  pkg_q4    : package/onnx/decoder.onnx + embed_tokens q4 (lo que corre la app)
Criterio del SPEC: onnx_fp32 tiene 32/32 tokens idénticos a PT en todos los casos.
Escribe reports/26_decoder.md.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, PKG_ONNX, REPORTS, WORK  # noqa: E402
from tinyomni_torch_ref import TorchRef  # noqa: E402

spec = importlib.util.spec_from_file_location("reference", str(PKG / "reference.py"))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

TEXT = {"describir": ("Describe esta imagen en español.", "mrope"),
        "preguntar": ("Responde en español a la pregunta del audio sobre la imagen.", "1d")}
N = 32


class DecOnly(reference.TinyOmni):
    def __init__(self, dec_path, embed_fn, eos):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 8
        so.log_severity_level = 3
        self.s_dec = ort.InferenceSession(str(dec_path), so, providers=["CPUExecutionProvider"])
        self.dec_inputs = {i.name: i for i in self.s_dec.get_inputs()}
        self.dec_outputs = [o.name for o in self.s_dec.get_outputs()]
        self.eos = eos
        self._embed_fn = embed_fn

    def embed(self, ids):
        return self._embed_fn(np.asarray(ids, dtype=np.int64).reshape(1, -1))


def main():
    ref = TorchRef(llm_dtype=torch.float32)
    table = ref.model.model.get_input_embeddings().weight.detach().float().cpu().numpy()
    exact = lambda ids: table[ids]  # noqa: E731
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s_emb = ort.InferenceSession(str(PKG_ONNX / "embed_tokens.onnx"), so, providers=["CPUExecutionProvider"])
    q4emb = lambda ids: s_emb.run(None, {"input_ids": ids})[0]  # noqa: E731
    eos = ref.eos
    runners = {"onnx_fp32": DecOnly(WORK / "decoder_fp32" / "decoder.onnx", exact, eos),
               "onnx_q4": DecOnly(PKG_ONNX / "decoder.onnx", exact, eos),
               "pkg_q4": DecOnly(PKG_ONNX / "decoder.onnx", q4emb, eos)}
    cmp_dir = WORK / "preguntar_cmp"
    rows = []
    for png in sorted(cmp_dir.glob("*.png")):
        img = Image.open(png).convert("RGB")
        pcm = np.load(cmp_dir / f"{png.stem}_pcm16k.npy")
        for mode, (text, pos) in TEXT.items():
            p = ref.prepare(img, text, pcm if mode == "preguntar" else None, pos)
            pt, pt_logits = ref.greedy(p, N, return_first_logits=True)
            e = p.inputs_embeds.cpu().numpy()
            pos_np = p.position_ids.cpu().numpy()
            row = {"img": png.stem, "mode": mode, "S": int(e.shape[1]), "PT": ref.decode(pt)}
            for name, r in runners.items():
                ee = e
                if name == "pkg_q4":
                    ids = p.input_ids.cpu().numpy()
                    ee = q4emb(ids)
                    mask = np.ones(ids.shape[1], bool)
                    mask &= ids[0] != ref.ids["image_pad"]
                    mask &= ids[0] != ref.ids["audio_pad"]
                    ee[0, ~mask] = e[0, ~mask]  # las filas multimodales vienen de los encoders (aquí, PyTorch)
                toks, fl = r.generate(ee, pos_np, p.next_position, N)
                row[name] = ref.decode(toks)
                row[name + "_eq32"] = toks == pt
                row[name + "_logit_max_abs"] = float(np.abs(fl - pt_logits.cpu().numpy()).max())
                row[name + "_top1_eq"] = int(fl.argmax()) == int(pt_logits.argmax())
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))
    n = len(rows)
    lines = ["# 2.4b Validación del decoder (10 imágenes × 2 modos, greedy de 32 tokens)", "",
             "| Variante | 32 tokens idénticos a PT | top-1 del primer paso igual | max abs Δ logits del primer paso (peor caso) |",
             "|---|---|---|---|"]
    for name in runners:
        lines.append(f"| {name} | {sum(r[name + '_eq32'] for r in rows)}/{n} | {sum(r[name + '_top1_eq'] for r in rows)}/{n} | "
                     f"{max(r[name + '_logit_max_abs'] for r in rows):.4f} |")
    lines += ["", "## Textos", ""]
    for r in rows:
        lines.append(f"- {r['img']} / {r['mode']} (S={r['S']}): PT «{r['PT']}»")
        for name in runners:
            if not r[name + "_eq32"]:
                lines.append(f"  - {name}: «{r[name]}»")
    (REPORTS / "26_decoder.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:7]))


if __name__ == "__main__":
    main()
