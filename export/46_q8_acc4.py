"""Diagnóstico: el decoder q8 con accuracy_level=4 (cómputo int8 por bloques) frente a accuracy_level=0, contra PyTorch fp32.
Mismo protocolo que 27: 10 imágenes × 2 modos, embeddings exactos, greedy de 32 tokens. Escribe reports/46_q8_acc4.md.
Motivo: con accuracy_level=0, ORT 1.32 no tiene kernel rápido de 8 bits en CPU y el decode cae a 1.2 tok/s (reports/45)."""
import importlib, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPORTS, WORK, PKG_ONNX  # noqa
from tinyomni_torch_ref import TorchRef  # noqa
v26 = importlib.import_module("26_validate_decoder")
ref = TorchRef(llm_dtype=torch.float32)
table = ref.model.model.get_input_embeddings().weight.detach().float().cpu().numpy()
variants = {"q8_acc0": PKG_ONNX / "q8" / "decoder.onnx", "q8_acc4": WORK / "acc_test" / "q8_acc4" / "decoder.onnx"}
runners = {k: v26.DecOnly(p, lambda ids: table[ids], ref.eos) for k, p in variants.items()}
res = {k: [0, 0] for k in variants}; diffs = []; n = 0
for png in sorted((WORK / "preguntar_cmp").glob("*.png")):
    img = Image.open(png).convert("RGB"); pcm = np.load(WORK / "preguntar_cmp" / f"{png.stem}_pcm16k.npy")
    for mode, (text, pos) in v26.TEXT.items():
        p = ref.prepare(img, text, pcm if mode == "preguntar" else None, pos)
        pt, ptl = ref.greedy(p, 32, return_first_logits=True); n += 1
        for k, r in runners.items():
            toks, fl = r.generate(p.inputs_embeds.cpu().numpy(), p.position_ids.cpu().numpy(), p.next_position, 32)
            res[k][0] += toks == pt; res[k][1] += int(fl.argmax()) == int(ptl.argmax())
            if k == "q8_acc4" and toks != pt: diffs.append(f"- {png.stem}/{mode}: PT «{ref.decode(pt)}» → «{ref.decode(toks)}»")
lines = ["# q8 con accuracy_level 0 contra 4 (decoder solo, embeddings exactos, 32 tokens)", "",
         "| Variante | 32 tokens idénticos a PyTorch | top-1 del primer paso |", "|---|---|---|"]
lines += [f"| {k} | {v[0]}/{n} | {v[1]}/{n} |" for k, v in res.items()] + ["", "## Diferencias de q8_acc4", ""] + diffs
(REPORTS / "46_q8_acc4.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
