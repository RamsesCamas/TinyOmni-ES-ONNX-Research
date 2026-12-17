"""H6 · poda del vocabulario de salida (lm_head) a un subconjunto para español.

1. Subconjunto: tokens que aparecen en validated_sentences.tsv de Common Voice ES y en los 3600 captions en español
   de XM3600, más los 256 tokens de un byte (cualquier texto sigue siendo representable) y todos los tokens añadidos
   (EOS incluidos).
2. Cobertura en texto que no se usó para construirlo: las salidas de PyTorch en work/pt_cache (VizWiz y XM3600):
   fracción de tokens fuera del subconjunto, masa de probabilidad fuera del subconjunto en cada paso (teacher forcing)
   y pasos en los que el argmax de PyTorch cae fuera.
3. Grafo: a partir de un decoder candidato, recorta las filas de lm_head (MatMulNBits: quant/scales/zp por fila de
   salida, N → M) y añade `next_token` = vocab_map[ArgMax(logits)] (ids originales). `logits` queda [1,1,M].
   Guarda work/cand/<nombre>/decoder.onnx + vocab_map.npy.
Escribe bitacora/mediciones/h6_vocab.json.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, PKG, ROOT, WORK  # noqa: E402

m40 = importlib.import_module("40_assemble_variants")
MED = ROOT / "bitacora" / "mediciones"
CV = MUE / "data" / "common_voice_es" / "cv-corpus-24.0-2025-12-05" / "es" / "validated_sentences.tsv"
XM = MUE / "data" / "phase3" / "xm3600_es.json"


def build_subset(min_count=1, ascii_union=True):
    import pandas as pd
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(PKG / "tokenizer.json"))
    tj = json.load(open(PKG / "tokenizer.json"))
    sents = pd.read_csv(CV, sep="\t", usecols=["sentence"], low_memory=False)["sentence"].dropna().astype(str).tolist()
    caps = [s["ground_truth"] for s in json.load(open(XM))]
    counts = np.zeros(248320, np.int64)
    for i in range(0, len(sents) + len(caps), 20000):
        batch = (sents + caps)[i:i + 20000]
        for enc in tok.encode_batch(batch, add_special_tokens=False):
            np.add.at(counts, enc.ids, 1)
        # también con espacio inicial: dentro de una respuesta las palabras suelen ir precedidas de espacio
        for enc in tok.encode_batch([" " + b for b in batch], add_special_tokens=False):
            np.add.at(counts, enc.ids, 1)
    keep = set(np.flatnonzero(counts >= min_count).tolist())
    import importlib.util
    spec = importlib.util.spec_from_file_location("reference", str(PKG / "reference.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    b2u = ref._bytes_to_unicode()
    vocab = tj["model"]["vocab"]
    keep |= {vocab[c] for c in b2u.values() if c in vocab}  # 256 tokens de un byte
    keep |= {a["id"] for a in tj["added_tokens"]}
    n_es = len(keep)
    if ascii_union:
        # tokens solo-ASCII: préstamos del inglés, marcas y siglas que se leen en la imagen (TEXAS, DVD, T-shirt…),
        # que el corpus en español no cubre (bitacora/07_h6_poda_vocabulario.md)
        det = ref.Detokenizer(str(PKG / "tokenizer.json"))
        keep |= {i for i in range(248077) if (bb := det.bytes_of(i)) and all(0x20 <= x < 0x7F or x in (9, 10, 13) for x in bb)}
    vmap = np.array(sorted(keep), np.int64)
    return vmap, {"frases_cv": len(sents), "captions_xm": len(caps), "M_espanol": n_es, "union_ascii": ascii_union,
                  "M": int(len(vmap))}


def coverage(vmap):
    inset = np.zeros(248320, bool)
    inset[vmap] = True
    cache = WORK / "pt_cache"
    tot = out = 0
    mass, argmax_out, steps = [], 0, 0
    for f in sorted(cache.glob("vz_*.npz")) + sorted(cache.glob("xm_*.npz")):
        z = np.load(f)
        t = z["tokens"]
        tot += len(t)
        out += int((~inset[t]).sum())
        if "logp" in z.files and len(z["logp"]):
            lp = z["logp"].astype(np.float32)
            p = np.exp(lp)
            mass += (p[:, ~inset].sum(-1)).tolist()
            argmax_out += int((~inset[lp.argmax(-1)]).sum())
            steps += len(lp)
    return {"tokens_pytorch": tot, "tokens_fuera": out, "frac_fuera": out / max(tot, 1),
            "masa_fuera_media": float(np.mean(mass)), "masa_fuera_max": float(np.max(mass)),
            "pasos_argmax_fuera": argmax_out, "pasos": steps}


def prune_graph(src_dir: Path, name: str, vmap):
    m = onnx.load(str(src_dir / "decoder.onnx"))
    g = m.graph
    init = {i.name: i for i in g.initializer}
    node = [n for n in g.node if "logits" in n.output][0]
    assert node.op_type == "MatMulNBits", node.op_type
    at = {a.name: a for a in node.attribute}
    N = at["N"].i
    for nm in node.input[1:4]:
        if nm in init:
            arr = numpy_helper.to_array(init[nm])
            arr2 = arr.reshape(N, -1)[vmap].reshape((len(vmap),) + arr.shape[1:]) if arr.shape[0] == N else \
                arr.reshape(N, -1)[vmap].reshape(-1)
            init[nm].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(arr2), nm))
    at["N"].i = len(vmap)
    out = [o for o in g.output if o.name == "logits"][0]
    out.type.tensor_type.shape.dim[2].dim_value = len(vmap)
    g.initializer.append(numpy_helper.from_array(vmap, "vocab_map"))
    g.node.extend([helper.make_node("ArgMax", ["logits"], ["nt_sub"], axis=-1, keepdims=0, name="/next_token/ArgMax"),
                   helper.make_node("Gather", ["vocab_map", "nt_sub"], ["next_token"], axis=0, name="/next_token/Map")])
    g.output.append(helper.make_tensor_value_info("next_token", TensorProto.INT64, ["batch_size", 1]))
    dst = WORK / "cand" / name / "decoder.onnx"
    m40.save(m, dst)
    np.save(dst.parent / "vocab_map.npy", vmap)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(WORK / "cand" / "q4_acc4"))
    ap.add_argument("--name", default="q4_acc4_vp")
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--solo-espanol", action="store_true", help="sin la unión con los tokens ASCII")
    a = ap.parse_args()
    vmap, info = build_subset(a.min_count, ascii_union=not a.solo_espanol)
    info["cobertura"] = coverage(vmap)
    dst = prune_graph(Path(a.src), a.name, vmap)
    info["grafo"] = str(dst)
    info["decoder_mb"] = round(sum(f.stat().st_size for f in dst.parent.glob("decoder.onnx*")) / 1e6, 1)
    MED.mkdir(parents=True, exist_ok=True)
    (MED / f"h6_vocab_{a.name}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
