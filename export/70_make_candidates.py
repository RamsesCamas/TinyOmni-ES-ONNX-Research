"""Fase de optimización · candidatas de decoder que solo cambian el grafo (los pesos se comparten).

Cada candidata queda en work/cand/<nombre>/decoder.onnx con una copia de decoder.onnx_data (ORT rechaza symlinks
que salen de la carpeta del modelo, y onnx.load rechaza datos con varios hard links).

  q8_pub        el decoder q8 publicado (accuracy_level=4)
  q4_pub        el decoder q4 publicado (accuracy_level por defecto = 0)
  q4_acc4       H1: q4 con accuracy_level=4 (cómputo int8 por bloques)
  *_nt          H3: además de `logits`, una salida `next_token` int64 [1,1] = ArgMax(logits) dentro del grafo
"""
import argparse
import shutil
import sys
from pathlib import Path

import onnx
from onnx import TensorProto, helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG_ONNX, WORK  # noqa: E402

CAND = WORK / "cand"


def set_accuracy_level(m, level):
    n_changed = 0
    for n in m.graph.node:
        if n.op_type == "MatMulNBits":
            for a in list(n.attribute):
                if a.name == "accuracy_level":
                    n.attribute.remove(a)
            if level is not None:
                n.attribute.append(helper.make_attribute("accuracy_level", level))
            n_changed += 1
    return n_changed


def add_next_token(m):
    """ArgMax sobre el vocabulario del último token: next_token int64 [batch, 1]."""
    if any(o.name == "next_token" for o in m.graph.output):
        return
    m.graph.node.append(helper.make_node("ArgMax", ["logits"], ["next_token_3d"], axis=-1, keepdims=0,
                                         name="/next_token/ArgMax"))
    m.graph.node.append(helper.make_node("Identity", ["next_token_3d"], ["next_token"], name="/next_token/Identity"))
    m.graph.output.append(helper.make_tensor_value_info("next_token", TensorProto.INT64, ["batch_size", 1]))


def make(name, src_dir: Path, accuracy_level="keep", next_token=False):
    out = CAND / name
    out.mkdir(parents=True, exist_ok=True)
    m = onnx.load(str(src_dir / "decoder.onnx"), load_external_data=False)
    if accuracy_level != "keep":
        set_accuracy_level(m, accuracy_level)
    if next_token:
        add_next_token(m)
    onnx.save_model(m, str(out / "decoder.onnx"))
    data = out / "decoder.onnx_data"
    if not data.exists() or data.stat().st_nlink > 1:
        if data.exists():
            data.unlink()
        shutil.copyfile(src_dir / "decoder.onnx_data", data)
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    ort.InferenceSession(str(out / "decoder.onnx"), so, providers=["CPUExecutionProvider"])
    print("candidata:", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="base", choices=["base"])
    ap.parse_args()
    make("q8_pub", PKG_ONNX / "q8")
    make("q4_pub", PKG_ONNX / "q4")
    make("q4_acc4", PKG_ONNX / "q4", accuracy_level=4)
    make("q8_pub_nt", PKG_ONNX / "q8", next_token=True)
    make("q4_acc4_nt", PKG_ONNX / "q4", accuracy_level=4, next_token=True)


if __name__ == "__main__":
    main()
