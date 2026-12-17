"""Paso 0.2: prueba rápida de los grafos q4 de onnx-community en ORT CPU.

- Lista entradas/salidas y tipos de operador de los 3 grafos.
- Hace prefill + decode greedy de un prompt de texto con embed_tokens_q4 + decoder q4.
No modifica nada; solo lee third_party/.
"""
import json
import sys
import time
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
from tokenizers import Tokenizer

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from common import OC_DIR, OC_ONNX  # noqa: E402

GRAPHS = {
    "embed_tokens_q4": OC_ONNX / "embed_tokens_q4.onnx",
    "vision_encoder_q4": OC_ONNX / "vision_encoder_q4.onnx",
    "decoder_model_merged_q4": OC_ONNX / "decoder_model_merged_q4.onnx",
}


def describe(name, path):
    m = onnx.load(str(path), load_external_data=False)
    ops = Counter(f"{n.domain or 'ai.onnx'}::{n.op_type}" for n in m.graph.node)
    print(f"\n== {name} ({path.name}) opset={[(o.domain or 'ai.onnx', o.version) for o in m.opset_import]}")
    print("ops:", dict(sorted(ops.items())))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for i in sess.get_inputs():
        print("  IN ", i.name, i.shape, i.type)
    for o in sess.get_outputs()[:8]:
        print("  OUT", o.name, o.shape, o.type)
    if len(sess.get_outputs()) > 8:
        print(f"  ... ({len(sess.get_outputs())} salidas en total)")
    return sess


def main():
    print("onnxruntime", ort.__version__)
    sessions = {k: describe(k, p) for k, p in GRAPHS.items()}

    tok = Tokenizer.from_file(str(OC_DIR / "tokenizer.json"))
    text = "<|im_start|>user\n¿Cuál es la capital de Francia?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ids = tok.encode(text, add_special_tokens=False).ids
    print("\nprompt ids:", len(ids))

    emb = sessions["embed_tokens_q4"]
    dec = sessions["decoder_model_merged_q4"]
    feeds_spec = {i.name: i for i in dec.get_inputs()}

    def zero_state(name, batch=1):
        spec = feeds_spec[name]
        shape = []
        for d in spec.shape:
            if isinstance(d, int):
                shape.append(d)
            elif "batch" in str(d):
                shape.append(batch)
            else:
                shape.append(0)
        dtype = np.float16 if "float16" in spec.type else np.float32
        return np.zeros(shape, dtype=dtype)

    past = {n: zero_state(n) for n in feeds_spec if n.startswith("past_")}
    for n in list(past)[:3] + [k for k in past if k.startswith("past_recurrent")][:1]:
        print("  estado inicial", n, past[n].shape)

    eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    out_ids = []
    cur = np.array([ids], dtype=np.int64)
    pos = 0
    total = len(ids)
    t0 = time.time()
    for step in range(40):
        e = emb.run(None, {"input_ids": cur})[0]
        S = cur.shape[1]
        position_ids = np.tile(np.arange(pos, pos + S, dtype=np.int64)[None, None, :], (3, 1, 1))
        feeds = {"inputs_embeds": e, "attention_mask": np.ones((1, pos + S), dtype=np.int64),
                 "position_ids": position_ids, **past}
        outs = dec.run(None, feeds)
        names = [o.name for o in dec.get_outputs()]
        res = dict(zip(names, outs))
        logits = res["logits"]
        if step == 0:
            print("  logits prefill:", logits.shape, "t_prefill=%.2fs" % (time.time() - t0))
        nxt = int(np.argmax(logits[0, -1]))
        for n in past:
            past[n] = res[n.replace("past_key_values", "present").replace("past_", "present_")]
        pos += S
        if nxt in eos:
            break
        out_ids.append(nxt)
        cur = np.array([[nxt]], dtype=np.int64)
    print("tokens:", len(out_ids), "tiempo total %.2fs" % (time.time() - t0))
    print("texto:", repr(tok.decode(out_ids)))


if __name__ == "__main__":
    main()
