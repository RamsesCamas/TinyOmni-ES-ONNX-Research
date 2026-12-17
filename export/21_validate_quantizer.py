"""Paso 2.4a: ¿el cuantizador de ORT reproduce el q4 de onnx-community?

Cuantiza el decoder fp32 base de onnx-community con MatMulNBitsQuantizer (4 bits, bloque 32,
asimétrico, RTN) y compara peso a peso contra decoder_model_merged_q4 (quant, scales, zp),
emparejando cada MatMulNBits por el nombre del peso fp32 que consume.
Escribe reports/21_quantizer.md. Los intermedios van a work/.
"""
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import DefaultWeightOnlyQuantConfig, MatMulNBitsQuantizer
from onnxruntime.quantization.quant_utils import QuantFormat

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OC_ONNX, REPORTS, WORK  # noqa: E402

QCFG = dict(block_size=32, is_symmetric=False, accuracy_level=None)


def quantize_q4(model: onnx.ModelProto) -> onnx.ModelProto:
    algo = DefaultWeightOnlyQuantConfig(block_size=QCFG["block_size"], is_symmetric=QCFG["is_symmetric"],
                                        accuracy_level=QCFG["accuracy_level"], quant_format=QuantFormat.QOperator,
                                        bits=4)
    q = MatMulNBitsQuantizer(model, block_size=QCFG["block_size"], is_symmetric=QCFG["is_symmetric"],
                             accuracy_level=QCFG["accuracy_level"], algo_config=algo)
    q.process()
    return q.model.model


def nbits_by_weight(model: onnx.ModelProto, fp32_weight_of_node):
    init = {i.name: i for i in model.graph.initializer}
    out = {}
    for n in model.graph.node:
        if n.op_type != "MatMulNBits":
            continue
        key = fp32_weight_of_node(n)
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        arrs = [numpy_helper.to_array(init[x]) if x in init else None for x in n.input[1:4]]
        out[key] = (attrs, arrs)
    return out


def main():
    WORK.mkdir(exist_ok=True)
    base = onnx.load(str(OC_ONNX / "decoder_model_merged.onnx"))
    # nombre del nodo MatMul fp32 → peso
    w_of_matmul = {n.name: n.input[1] for n in base.graph.node if n.op_type == "MatMul"}
    mine = quantize_q4(base)
    theirs = onnx.load(str(OC_ONNX / "decoder_model_merged_q4.onnx"))

    def key_mine(n):  # el cuantizador de ORT conserva el nombre del nodo con el sufijo _Q4
        return w_of_matmul[n.name.removesuffix("_Q4")]

    def key_theirs(n):
        return w_of_matmul[n.name.removesuffix("_Quant")]

    a, b = nbits_by_weight(mine, key_mine), nbits_by_weight(theirs, key_theirs)
    lines = ["# 2.4a ¿El cuantizador de ORT reproduce el q4 de onnx-community?", "",
             f"Configuración: MatMulNBitsQuantizer {QCFG}, RTN (DEFAULT), ORT {__import__('onnxruntime').__version__}", "",
             f"- MatMulNBits propios: {len(a)}, de onnx-community: {len(b)}, comunes: {len(set(a) & set(b))}"]
    exact = {"quant": 0, "scales": 0, "zp": 0}
    worst = []
    attr_diff = 0
    for k in sorted(set(a) & set(b)):
        (aa, xa), (ab, xb) = a[k], b[k]
        if {x: aa[x] for x in ("bits", "block_size", "K", "N")} != {x: ab[x] for x in ("bits", "block_size", "K", "N")}:
            attr_diff += 1
        for name, u, v in zip(("quant", "scales", "zp"), xa, xb):
            if u is not None and v is not None and u.shape == v.shape and np.array_equal(u, v):
                exact[name] += 1
            elif name == "scales" and u is not None and v is not None and u.shape == v.shape:
                worst.append((float(np.max(np.abs(u - v) / (np.abs(v) + 1e-12))), k))
    n = len(set(a) & set(b))
    lines += [f"- Atributos (bits, block_size, K, N) distintos: {attr_diff}",
              f"- Arreglos idénticos bit a bit: quant {exact['quant']}/{n}, scales {exact['scales']}/{n}, zp {exact['zp']}/{n}"]
    if worst:
        worst.sort(reverse=True)
        lines.append(f"- Peor error relativo de scales: {worst[0][0]:.3e} ({worst[0][1]})")
    out = "\n".join(lines)
    print(out)
    (REPORTS / "21_quantizer.md").write_text(out + "\n")


if __name__ == "__main__":
    main()
