"""H11 · freno de repeticiones en el bucle greedy (y tope de tokens), evaluado sin volver a generar.

El greedy es determinista: parar antes equivale a truncar la salida ya generada. Regla propuesta (de fácil
implementación en Kotlin): al generar el token t, si el 4-grama que termina en t aparece por TERCERA vez, se detiene la
generación y la salida se corta al inicio de su SEGUNDA aparición (queda una sola copia de la frase repetida).
Además, tope `max_new_tokens` ∈ {200 (actual), 64, 48}.

Se aplica a las salidas largas que ya existen (Describir en XM3600, hasta 200 tokens; ONNX q8 y q4, y PyTorch) y se mide:
bucles detectados, tokens ahorrados (≈ tiempo de decode ahorrado) y keyword overlap contra el caption real antes y
después. Escribe bitacora/mediciones/h11_repetition_stop.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUE, PKG, ROOT  # noqa: E402

sys.path.insert(0, str(MUE / "src"))
MED = ROOT / "bitacora" / "mediciones"


def stop_rule(toks, n=4, k=3):
    """Devuelve (tokens_truncados, se_detuvo). Simula el freno paso a paso."""
    seen = {}
    for i in range(n - 1, len(toks)):
        g = tuple(toks[i - n + 1:i + 1])
        seen.setdefault(g, []).append(i - n + 1)
        if len(seen[g]) == k:
            return toks[:seen[g][1]], True
    return toks, False


def main():
    from rewards_v2 import reward_keyword_overlap
    tok = Tokenizer.from_file(str(PKG / "tokenizer.json"))
    kwf = lambda t, gt: reward_keyword_overlap([[{"content": t}]], ground_truth=[gt])[0]  # noqa: E731
    res = {}
    for name in ("q8_v1.0.0", "q4_v1.0.0"):
        rows = [json.loads(l) for l in open(MED / f"calidad_{name}_items.jsonl") if '"set": "xm"' in l]
        for who in ("onnx", "pt"):
            key = f"{name}/{who}" if who == "onnx" else "pytorch"
            if f"{key}/max200" in res:
                continue
            for cap in (200, 64, 48):
                kw0, kw1, saved, stopped, total0, total1 = [], [], 0, 0, 0, 0
                for r in rows:
                    ids = tok.encode(r[who], add_special_tokens=False).ids
                    t, s = stop_rule(ids)
                    t = t[:cap]
                    stopped += s
                    total0 += len(ids)
                    total1 += len(t)
                    kw0.append(kwf(r[who], r["gt"]))
                    kw1.append(kwf(tok.decode(t), r["gt"]))
                res[f"{key}/max{cap}"] = {"n": len(rows), "frenados_por_repeticion": stopped,
                                          "tokens_totales_antes": total0, "tokens_totales_despues": total1,
                                          "ahorro_tokens_pct": round(100 * (1 - total1 / total0), 1),
                                          "kw_antes": float(np.mean(kw0)), "kw_despues": float(np.mean(kw1)),
                                          "max_tokens_despues": None}
                print(f"{key}/max{cap}", res[f"{key}/max{cap}"])
    (MED / "h11_repetition_stop.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
