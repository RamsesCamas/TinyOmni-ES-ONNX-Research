"""Paso 3 (soporte): el Detokenizer y el Utf8Stream de reference.py contra la librería tokenizers.

1. Cada id del vocabulario (0..248076) decodificado solo: bytes iguales a los de tokenizers
   (decode con skip_special_tokens=True).
2. 2000 secuencias de texto en español, tokenizadas y decodificadas: el texto es idéntico.
3. Streaming: emitir token a token con Utf8Stream reconstruye el texto completo, y ningún trozo emitido
   contiene U+FFFD (ningún carácter partido).
Además genera package/golden/detok_cases.json con casos de prueba que lleva el paquete.
"""
import importlib.util
import json
import random
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, REPORTS, TINYOMNI_DIR  # noqa: E402

spec = importlib.util.spec_from_file_location("reference", str(PKG / "reference.py"))
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

FRASES = ["El niño está en el año 2026, ¿verdad?", "Señalización: ¡cuidado con el escalón!", "Pingüino, cigüeña y ñandú.",
          "Está lloviendo; lleva paraguas.", "Café con azúcar — 20 °C", "Él dijo: «sí, mañana»", "Acción, emoción, canción.",
          "¿Qué hay frente a la cámara?", "Foto de un billete de 20 dólares", "Ácido, éxito, íntegro, óvalo, único, Ñandú."]


def main():
    tok = Tokenizer.from_file(str(TINYOMNI_DIR / "tokenizer.json"))
    det = reference.Detokenizer(str(TINYOMNI_DIR / "tokenizer.json"))
    log = ["# Pruebas del detokenizador de reference.py contra tokenizers", ""]

    # 1. tokens sueltos
    bad = 0
    n_ids = 248077
    for i in range(n_ids):
        a = det.decode([i])
        b = tok.decode([i], skip_special_tokens=True)
        if a != b:
            bad += 1
    log.append(f"- Ids sueltos 0..{n_ids - 1}: {n_ids - bad}/{n_ids} decodifican igual que tokenizers")

    # 2. secuencias
    rng = random.Random(0)
    words = " ".join(FRASES).split()
    seqs = FRASES + [" ".join(rng.choice(words) for _ in range(rng.randint(3, 25))) for _ in range(1990)]
    eq = 0
    stream_ok = 0
    for s in seqs:
        ids = tok.encode(s, add_special_tokens=False).ids
        if det.decode(ids) == tok.decode(ids, skip_special_tokens=True) == s:
            eq += 1
        st = reference.Utf8Stream()
        parts = [st.push(det.bytes_of(i)) for i in ids] + [st.flush()]
        if "".join(parts) == s and all("�" not in p for p in parts):
            stream_ok += 1
    log += [f"- Secuencias: {eq}/{len(seqs)} con decode idéntico al texto original y a tokenizers",
            f"- Streaming con Utf8Stream: {stream_ok}/{len(seqs)} reconstruyen el texto sin caracteres partidos"]

    # casos para el paquete: ids → texto esperado, con tokens que parten caracteres multibyte
    cases = []
    for s in FRASES:
        ids = tok.encode(s, add_special_tokens=False).ids
        split = [i for i in ids if not det.bytes_of(i).decode("utf-8", errors="ignore") == det.bytes_of(i).decode("utf-8", errors="replace")]
        cases.append({"ids": ids, "text": s, "ids_que_parten_utf8": split})
    cases.append({"ids": [248046], "text": "", "nota": "<|im_end|> es especial: no produce texto"})
    out = PKG / "golden" / "detok_cases.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=1))
    log.append(f"- {out.relative_to(PKG)}: {len(cases)} casos; "
               f"{sum(1 for c in cases if c.get('ids_que_parten_utf8'))} incluyen tokens que no son UTF-8 válido por sí solos")
    print("\n".join(log))
    (REPORTS / "30_detok.md").write_text("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
