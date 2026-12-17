#!/usr/bin/env python3
"""reference.py (v1.1.0): referencia ejecutable de TinyOmni-ES-0.8B en ONNX Runtime (solo numpy + onnxruntime).

Cambios respecto de v1.0.0: prefill por bloques, salida `next_token` (vocabulario podado), freno de repeticiones y
parámetros de generación en prompts.json ("generation"); ventana de audio leída de prompts.json ("audio_samples").

Es la especificación que replica la app de Android: las mismas 4 sesiones, el mismo ensamblado y el mismo
bucle greedy. Si la app y este archivo difieren, manda este archivo.

Uso:
  python reference.py --check golden/                 # paridad contra los casos dorados (código de salida 0 = OK)
  python reference.py --describe foto.png              # modo Describir (requiere Pillow solo para leer la imagen)
  python reference.py --ask foto.png pregunta.wav      # modo Preguntar (WAV PCM de 16 bits, mono, 16 kHz)
  Opciones: --variant q4|q8 (por defecto q4), --models DIR (por defecto, la carpeta de este archivo),
            --threads N, --max-new-tokens N

Archivos que lee (todos en --models): onnx/<variante>/{image_encoder,audio_encoder,embed_tokens,decoder}.onnx
(+ .onnx_data), prompts.json y tokenizer.json. Las dos variantes tienen las mismas entradas y salidas.
"""
import argparse
import json
import os
import sys
import time
import wave

import numpy as np

try:  # RSS pico: `resource` solo existe en Linux y macOS; en Windows se omite la métrica
    import resource
except ImportError:
    resource = None
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))


# ----------------------------------------------------------------------------------------------------------
# Detokenizador byte-level (el de Qwen: tokenizer.json → decoder.type = "ByteLevel")
# ----------------------------------------------------------------------------------------------------------
def _bytes_to_unicode():
    """Tabla estándar de GPT-2: cada byte 0..255 se representa con un carácter Unicode imprimible."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class Detokenizer:
    """id → bytes UTF-8. Los tokens especiales se omiten; los añadidos no especiales se emiten tal cual.
    Los ids de relleno del vocabulario (248077..248319) no tienen texto y se omiten."""

    def __init__(self, tokenizer_json):
        with open(tokenizer_json, encoding="utf-8") as f:
            tj = json.load(f)
        byte_decoder = {c: b for b, c in _bytes_to_unicode().items()}
        self.tok_bytes = {}
        for tok, i in tj["model"]["vocab"].items():
            self.tok_bytes[i] = bytes(byte_decoder[c] for c in tok)
        self.special = set()
        for a in tj["added_tokens"]:
            if a["special"]:
                self.special.add(a["id"])
            else:
                self.tok_bytes[a["id"]] = a["content"].encode("utf-8")

    def bytes_of(self, token_id):
        if token_id in self.special:
            return b""
        return self.tok_bytes.get(token_id, b"")

    def decode(self, ids):
        return b"".join(self.bytes_of(i) for i in ids).decode("utf-8", errors="replace")


class Utf8Stream:
    """Búfer para emitir texto token a token sin romper caracteres multibyte (ñ, á, ¿ ocupan 2 bytes)."""

    def __init__(self):
        self.pending = b""

    def push(self, data: bytes) -> str:
        buf = self.pending + data
        # retrocede hasta el inicio del último carácter si está incompleto
        cut = len(buf)
        i = len(buf) - 1
        while i >= 0 and i >= len(buf) - 4:
            b = buf[i]
            if b & 0xC0 == 0x80:  # byte de continuación
                i -= 1
                continue
            need = 1 if b < 0x80 else 2 if b >> 5 == 0b110 else 3 if b >> 4 == 0b1110 else 4 if b >> 3 == 0b11110 else 1
            if len(buf) - i < need:
                cut = i
            break
        self.pending = buf[cut:]
        return buf[:cut].decode("utf-8", errors="replace")

    def flush(self) -> str:
        out, self.pending = self.pending.decode("utf-8", errors="replace"), b""
        return out


# ----------------------------------------------------------------------------------------------------------
# Motor
# ----------------------------------------------------------------------------------------------------------
class TinyOmni:
    def __init__(self, models_dir=HERE, threads=4, variant="q4"):
        self.dir = models_dir
        self.variant = variant
        with open(os.path.join(models_dir, "prompts.json"), encoding="utf-8") as f:
            self.prompts = json.load(f)
        self.detok = Detokenizer(os.path.join(models_dir, "tokenizer.json"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        t0 = time.perf_counter()
        load = lambda n: ort.InferenceSession(os.path.join(models_dir, "onnx", variant, n + ".onnx"), so,  # noqa: E731
                                              providers=["CPUExecutionProvider"])
        self.s_image = load("image_encoder")
        self.s_audio = load("audio_encoder")
        self.s_embed = load("embed_tokens")
        self.s_dec = load("decoder")
        self.t_load_ms = (time.perf_counter() - t0) * 1e3
        self.dec_inputs = {i.name: i for i in self.s_dec.get_inputs()}
        self.dec_outputs = [o.name for o in self.s_dec.get_outputs()]
        self.eos = set(self.prompts["eos_token_ids"])

    # --- etapas ---
    def image_features(self, image_u8):
        """image_u8: uint8 [1,448,448,3] RGB (NHWC) → float32 [196,1024]"""
        assert image_u8.dtype == np.uint8 and image_u8.shape == (1, 448, 448, 3), image_u8.shape
        return self.s_image.run(None, {"image": image_u8})[0]

    def audio_features(self, pcm):
        """pcm: float32 [1, audio_samples] en [-1,1], 16 kHz mono, relleno con ceros hasta la ventana de prompts.json
        (audio_samples) → float32 [1, audio_tokens, 1024]"""
        assert pcm.dtype == np.float32 and pcm.shape == (1, self.prompts["audio_samples"]), pcm.shape
        return self.s_audio.run(None, {"pcm": pcm})[0]

    def embed(self, ids):
        return self.s_embed.run(None, {"input_ids": np.asarray(ids, dtype=np.int64).reshape(1, -1)})[0]

    def assemble(self, mode, img_feat, aud_feat=None):
        """Embeddings de la plantilla con las filas de los placeholders reemplazadas (masked_scatter = copiar filas)."""
        p = self.prompts["modes"][mode]
        e = self.embed(p["input_ids"])  # [1,S,1024]
        a, b = p["image_pad_span"]
        assert b - a == img_feat.shape[0]
        e[0, a:b] = img_feat
        if p["audio_pad_span"] is not None:
            a, b = p["audio_pad_span"]
            assert aud_feat is not None and b - a == aud_feat.shape[1]
            e[0, a:b] = aud_feat[0]
        pos = np.asarray(p["position_ids"], dtype=np.int64)[:, None, :]  # [3,1,S]
        return e, pos, int(p["next_position"])

    def _zero_state(self):
        st = {}
        for name, spec in self.dec_inputs.items():
            if not name.startswith("past_"):
                continue
            shape = [1 if d == "batch_size" else 0 if isinstance(d, str) else d for d in spec.shape]
            st[name] = np.zeros(shape, dtype=np.float32)
        return st

    @staticmethod
    def _past_name(present_name):
        if present_name.startswith("present_conv."):
            return "past_conv." + present_name.split(".", 1)[1]
        if present_name.startswith("present_recurrent."):
            return "past_recurrent." + present_name.split(".", 1)[1]
        return "past_key_values." + present_name.split(".", 1)[1]  # present.N.key → past_key_values.N.key

    def generate(self, inputs_embeds, position_ids, next_position, max_new_tokens=None, on_token=None, timings=None):
        """Greedy (v1.1.0). Devuelve (tokens, logits del primer paso, motivo de parada).

        - Prefill por bloques de `generation.prefill_chunk` tokens (0 = de una vez): cada bloque recibe los present_*
          del anterior como past_*, y attention_mask/position_ids con las posiciones absolutas.
        - El token sale de la salida `next_token` del grafo si existe (vocabulario podado, ids originales);
          si no, de argmax(logits).
        - Para en eos_token_ids, en max_new_tokens o con el freno de repeticiones `generation.repetition_stop`
          ({"ngram": n, "count": k}): si el n-grama que termina en el token actual aparece por k-ésima vez, se corta
          la salida al inicio de su segunda aparición. Con streaming, la UI debe reemplazar el texto mostrado por el
          texto final cuando el motivo es "repeticion".
        """
        gen = self.prompts.get("generation", {})
        max_new = max_new_tokens or gen.get("max_new_tokens") or self.prompts.get("max_new_tokens", 200)
        rs = gen.get("repetition_stop")
        state = self._zero_state()
        S = inputs_embeds.shape[1]
        chunk = gen.get("prefill_chunk") or S
        e32 = inputs_embeds.astype(np.float32)
        t0 = time.perf_counter()
        done = 0
        while done < S:
            c = min(chunk, S - done)
            outs = dict(zip(self.dec_outputs, self.s_dec.run(None, {
                "inputs_embeds": e32[:, done:done + c], "position_ids": position_ids[:, :, done:done + c],
                "attention_mask": np.ones((1, done + c), dtype=np.int64), **state})))
            for k, v in outs.items():
                if k.startswith("present"):
                    state[self._past_name(k)] = v
            done += c
        if timings is not None:
            timings["t_prefill_ms"] = (time.perf_counter() - t0) * 1e3
            timings["prefill_tokens"] = S
        first_logits = outs["logits"][0, -1].copy()
        nt = lambda o: int(o["next_token"].reshape(-1)[0]) if "next_token" in o else int(np.argmax(o["logits"][0, -1]))  # noqa: E731
        trace = []  # por paso: (argmax, segundo, margen) en el índice de `logits`; para la paridad tolerante a empates

        def note(o):
            if len(trace) < 32:
                lg = o["logits"][0, -1]
                i2, i1 = np.argpartition(lg, -2)[-2:]
                if lg[i2] > lg[i1]:
                    i1, i2 = i2, i1
                trace.append((int(i1), int(i2), float(lg[i1] - lg[i2])))
        note(outs)
        tok = nt(outs)
        tokens, total, pos, seen, reason = [], S, next_position, {}, "max_new_tokens"
        t1 = time.perf_counter()
        while len(tokens) < max_new:
            if tok in self.eos:
                reason = "eos"
                break
            tokens.append(tok)
            if on_token:
                on_token(tok)
            if rs and len(tokens) >= rs["ngram"]:
                g = tuple(tokens[-rs["ngram"]:])
                seen.setdefault(g, []).append(len(tokens) - rs["ngram"])
                if len(seen[g]) == rs["count"]:
                    tokens = tokens[:seen[g][1]]
                    reason = "repeticion"
                    break
            if len(tokens) == max_new:
                break
            total += 1
            outs = dict(zip(self.dec_outputs, self.s_dec.run(None, {
                "inputs_embeds": self.embed([tok]), "attention_mask": np.ones((1, total), dtype=np.int64),
                "position_ids": np.full((3, 1, 1), pos, dtype=np.int64), **state})))
            for k, v in outs.items():
                if k.startswith("present"):
                    state[self._past_name(k)] = v
            pos += 1
            note(outs)
            tok = nt(outs)
        if timings is not None:
            dt = time.perf_counter() - t1
            timings["decode_tokens"] = len(tokens)
            timings["decode_tok_s"] = (len(tokens) - 1) / dt if len(tokens) > 1 and dt > 0 else 0.0
            timings["stop_reason"] = reason
        self.last_trace = trace
        return tokens, first_logits, reason

    def forced_argmax(self, inputs_embeds, position_ids, next_position, forced):
        """Teacher forcing para la paridad: alimenta los tokens `forced` (los del golden) y devuelve, en cada paso,
        el índice argmax de `logits` (len(forced) + 1 pasos). Mismo prefill por bloques que generate()."""
        gen = self.prompts.get("generation", {})
        state = self._zero_state()
        S = inputs_embeds.shape[1]
        chunk = gen.get("prefill_chunk") or S
        e32 = inputs_embeds.astype(np.float32)
        done = 0
        while done < S:
            c = min(chunk, S - done)
            outs = dict(zip(self.dec_outputs, self.s_dec.run(None, {
                "inputs_embeds": e32[:, done:done + c], "position_ids": position_ids[:, :, done:done + c],
                "attention_mask": np.ones((1, done + c), dtype=np.int64), **state})))
            for k, v in outs.items():
                if k.startswith("present"):
                    state[self._past_name(k)] = v
            done += c
        res, total, pos = [int(np.argmax(outs["logits"][0, -1]))], S, next_position
        for t in forced:
            total += 1
            outs = dict(zip(self.dec_outputs, self.s_dec.run(None, {
                "inputs_embeds": self.embed([t]), "attention_mask": np.ones((1, total), dtype=np.int64),
                "position_ids": np.full((3, 1, 1), pos, dtype=np.int64), **state})))
            for k, v in outs.items():
                if k.startswith("present"):
                    state[self._past_name(k)] = v
            pos += 1
            res.append(int(np.argmax(outs["logits"][0, -1])))
        return res

    def run(self, mode, image_u8, pcm=None, max_new_tokens=None, stream=False):
        tm = {}
        t0 = time.perf_counter()
        img = self.image_features(image_u8)
        tm["t_image_ms"] = (time.perf_counter() - t0) * 1e3
        aud = None
        if mode == "preguntar":
            t1 = time.perf_counter()
            aud = self.audio_features(pcm)
            tm["t_audio_ms"] = (time.perf_counter() - t1) * 1e3
        t2 = time.perf_counter()
        e, pos, nxt = self.assemble(mode, img, aud)
        tm["t_embed_ms"] = (time.perf_counter() - t2) * 1e3
        out = Utf8Stream()
        cb = (lambda t: print(out.push(self.detok.bytes_of(t)), end="", flush=True)) if stream else None
        toks, first, reason = self.generate(e, pos, nxt, max_new_tokens, cb, tm)
        if stream:
            print(out.flush())
        tm["t_total_ms"] = (time.perf_counter() - t0) * 1e3
        if resource is not None:
            tm["rss_peak_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
        return {"tokens": toks, "text": self.detok.decode(toks), "first_logits": first, "image_features": img,
                "audio_features": aud, "inputs_embeds": e, "position_ids": pos, "timings": tm, "stop_reason": reason,
                "trace": self.last_trace}


# ----------------------------------------------------------------------------------------------------------
# Entradas
# ----------------------------------------------------------------------------------------------------------
def load_image_448(path):
    from PIL import Image  # solo para la CLI

    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((448, 448), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)[None]


def load_wav_16k(path, n_samples=480000):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, \
            "se requiere WAV PCM de 16 bits, mono, 16 kHz"
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    x = x[:n_samples]
    return np.pad(x, (0, n_samples - len(x)))[None].astype(np.float32)


# ----------------------------------------------------------------------------------------------------------
# Paridad contra golden/
# ----------------------------------------------------------------------------------------------------------
def check(engine, golden_dir):
    """golden/cases.json + golden/inputs/<id>/ (entradas compartidas) + golden/<variante>/<id>/ (salidas esperadas)."""
    vdir = os.path.join(golden_dir, engine.variant)
    with open(os.path.join(vdir, "tolerances.json"), encoding="utf-8") as f:
        tol = json.load(f)
    with open(os.path.join(golden_dir, "cases.json"), encoding="utf-8") as f:
        cases = json.load(f)
    n_ok, rows = 0, []
    for c in cases:
        ind = os.path.join(golden_dir, "inputs", c["id"])
        d = os.path.join(vdir, c["id"])
        img = np.load(os.path.join(ind, "image_u8.npy"))
        pcm = np.load(os.path.join(ind, "pcm.npy")) if c["mode"] == "preguntar" else None
        r = engine.run(c["mode"], img, pcm)
        res = {"id": c["id"], "mode": c["mode"]}
        g_img = np.load(os.path.join(d, "image_features.npy"))
        res["image_max_abs"] = float(np.abs(r["image_features"] - g_img).max())
        ok = res["image_max_abs"] <= tol["image_features_max_abs"]
        if pcm is not None:
            g_aud = np.load(os.path.join(d, "audio_features.npy"))
            res["audio_max_abs"] = float(np.abs(r["audio_features"] - g_aud).max())
            ok &= res["audio_max_abs"] <= tol["audio_features_max_abs"]
        g_pos = np.load(os.path.join(d, "position_ids.npy"))
        ok &= bool(np.array_equal(r["position_ids"], g_pos))
        g_e = np.load(os.path.join(d, "inputs_embeds.npy"))
        res["embeds_max_abs"] = float(np.abs(r["inputs_embeds"] - g_e).max())
        ok &= res["embeds_max_abs"] <= tol["inputs_embeds_max_abs"]
        with open(os.path.join(d, "expected.json"), encoding="utf-8") as f:
            exp = json.load(f)
        n = tol["parity_tokens"]
        res["tokens_equal"] = r["tokens"][:n] == exp["tokens"][:n]
        res["tie_accepted"] = False
        if "trace_32" in exp and "tie_margin" in tol:
            # Paridad con teacher forcing (v1.1.0): se alimentan los tokens del golden y en CADA paso el argmax de
            # `logits` debe coincidir con el del golden; solo se perdona elegir el segundo candidato del golden en
            # pasos donde su margen era menor que tie_margin (casi empate). Así un volteo legítimo no oculta los pasos
            # siguientes.
            trace = exp["trace_32"]
            e_, pos_, nxt_ = engine.assemble(c["mode"], r["image_features"], r["audio_features"])
            dev = engine.forced_argmax(e_, pos_, nxt_, exp["tokens"][:len(trace) - 1])
            steps_ok, ties = 0, []
            for k, (g1, g2, gm) in enumerate(trace[:len(dev)]):
                if dev[k] == g1:
                    steps_ok += 1
                elif dev[k] == g2 and gm < tol["tie_margin"]:
                    steps_ok += 1
                    ties.append(k)
            res["forced_steps_ok"] = f"{steps_ok}/{min(len(trace), len(dev))}"
            res["forced_ties"] = ties
            res["tie_accepted"] = steps_ok == min(len(trace), len(dev)) and not res["tokens_equal"]
            res["forced_ok"] = steps_ok == min(len(trace), len(dev))
        res["top5_first_step"] = [int(i) for i in np.argsort(-r["first_logits"])[:5]]  # índices de `logits` del grafo
        res["top5_equal"] = res["top5_first_step"] == exp["top5_first_step"]
        res["stop_reason"] = r["stop_reason"]
        ok &= res.get("forced_ok", res["tokens_equal"])
        res["ok"] = bool(ok)
        res["text"] = r["text"]
        res.update({k: round(v, 1) if isinstance(v, float) else v for k, v in r["timings"].items()})
        n_ok += ok
        rows.append(res)
        print(json.dumps(res, ensure_ascii=False))
    need = tol["min_cases_ok"]
    print(f"\nRESULTADO [{engine.variant}]: {n_ok}/{len(cases)} casos OK (se requieren {need}). onnxruntime {ort.__version__}, "
          f"t_load_ms={engine.t_load_ms:.0f}")
    return n_ok >= need


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=HERE)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--variant", default="q4", choices=["q4", "q8"])
    ap.add_argument("--max-new-tokens", type=int, default=None)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", metavar="GOLDEN_DIR")
    g.add_argument("--describe", metavar="IMAGEN")
    g.add_argument("--ask", nargs=2, metavar=("IMAGEN", "WAV"))
    a = ap.parse_args()
    eng = TinyOmni(a.models, a.threads, a.variant)
    if a.check:
        sys.exit(0 if check(eng, a.check) else 1)
    if a.describe:
        r = eng.run("describir", load_image_448(a.describe), None, a.max_new_tokens, stream=True)
    else:
        r = eng.run("preguntar", load_image_448(a.ask[0]), load_wav_16k(a.ask[1], eng.prompts["audio_samples"]),
                    a.max_new_tokens, stream=True)
    print(json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in r["timings"].items()}))


if __name__ == "__main__":
    main()
