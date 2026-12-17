"""Paso 3.3: package/docs/io_contract.md.

Las tablas de E/S salen de onnxruntime (session.get_inputs/get_outputs) y la lista de operadores de onnx,
recorriendo también los subgrafos `If`; no se escriben a mano. Se comprueba que q8 y q4 tienen E/S idénticas.
El pseudocódigo y las trampas son texto fijo de este script.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PKG, PKG_ONNX  # noqa: E402

GRAPHS = ["image_encoder", "audio_encoder", "embed_tokens", "decoder"]


def ops(path):
    m = onnx.load(str(path), load_external_data=False)
    c = Counter()

    def walk(g):
        for n in g.node:
            c[f"{n.domain or 'ai.onnx'}::{n.op_type}"] += 1
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g)
                for sg in a.graphs:
                    walk(sg)
    walk(m.graph)
    return c


def io(path):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    return ([(i.name, i.shape, i.type) for i in s.get_inputs()], [(o.name, o.shape, o.type) for o in s.get_outputs()])


def fmt_shape(sh):
    return "[" + ", ".join(str(d) for d in sh) + "]"


def table(rows):
    out = ["| Nombre | Forma | Tipo |", "|---|---|---|"]
    out += [f"| `{n}` | `{fmt_shape(s)}` | `{t.replace('tensor(', '').rstrip(')')}` |" for n, s, t in rows]
    return out


def main():
    P = json.loads((PKG / "prompts.json").read_text())
    md = [
        "# Contrato de entradas y salidas: TinyOmni-ES-0.8B en ONNX Runtime",
        "",
        "Este documento lo genera `export/43_io_contract.py` a partir de los `.onnx` publicados. Las tablas salen de "
        f"`onnxruntime {ort.__version__}` (`get_inputs()`/`get_outputs()`). Verifícalas abriendo cada grafo en "
        "[Netron](https://netron.app): los nombres deben coincidir letra por letra.",
        "",
        "La especificación ejecutable es `reference.py`. Si este documento y `reference.py` difieren, manda `reference.py`.",
        "",
        "## Archivos",
        "",
        "- `onnx/q8/` (**por defecto**) y `onnx/q4/`: mismos 4 grafos, mismas entradas y salidas, distinta cuantización.",
        "- Cada `X.onnx` necesita su `X.onnx_data` **en la misma carpeta y con ese mismo nombre**. En Android, crea la "
        "sesión desde la **ruta del archivo** (`OrtEnvironment.createSession(path, options)`), no desde un `ByteArray`: "
        "así ORT encuentra los datos externos.",
        "- `prompts.json`: ids de cada modo, tramos de los placeholders, `position_ids` del prefill y `next_position`.",
        "- `tokenizer.json`: solo para decodificar (el vocabulario byte-level).",
        "",
    ]
    io_by_variant = {}
    VARS = sorted(d.name for d in PKG_ONNX.iterdir() if d.is_dir())
    for v in VARS:
        io_by_variant[v] = {g: io(PKG_ONNX / v / f"{g}.onnx") for g in GRAPHS}
    assert all(io_by_variant[v] == io_by_variant[VARS[0]] for v in VARS), "las variantes no tienen las mismas E/S"
    G = P.get("generation")  # presente desde v1.1.0
    win = P["audio_samples"] // 16000
    desc = {
        "image_encoder": "Preproceso (normalización (x−127.5)/127.5 y parches de 16 px, igual que Qwen2VLImageProcessor) "
                         "+ ViT de Qwen3.5 + merge 2×2. 448×448 → 28×28 parches → 196 tokens.",
        "audio_encoder": "Log-mel de Whisper (n_fft 400, hop 160, 80 bandas) + encoder de Whisper-small + AudioProjector "
                         + ("(768→1024). Siempre 30 s: se rellena con ceros hasta 480 000 muestras → 1500 tokens." if not G else
                          f"(768→1024). Ventana fija de {win} s: se rellena con ceros hasta "
                          f"{format(P['audio_samples'], ',').replace(',', ' ')} muestras → {P['audio_tokens']} tokens."),
        "embed_tokens": "Tabla de embeddings (q4). Se usa para la plantilla y para cada token generado.",
        "decoder": "Qwen3.5-0.8B con los pesos de TinyOmni-ES: 24 capas, 18 Gated DeltaNet (estados conv + recurrente) "
                   "y 6 de atención completa (caché KV), en las capas 3, 7, 11, 15, 19 y 23. Devuelve los logits **solo del "
                   "último token**." + (" Desde v1.1.0 devuelve además `next_token` (int64 `[1,1]`, id original del "
                   "vocabulario completo): usa esa salida, no el argmax de `logits`, porque `logits` cubre solo el "
                   "vocabulario podado." if G else ""),
    }
    for g in GRAPHS:
        ins, outs = io_by_variant[VARS[0]][g]
        md += [f"## `{g}.onnx`", "", desc[g], "", "**Entradas**", ""]
        if g == "decoder":
            main_in = [r for r in ins if not r[0].startswith("past_")]
            md += table(main_in)
            md += ["", f"Más {len(ins) - len(main_in)} entradas de estado (ver la tabla de estados).", "", "**Salidas**", ""]
            main_out = [r for r in outs if not r[0].startswith("present")]
            md += table(main_out)
            md += ["", f"Más {len(outs) - len(main_out)} salidas de estado.", ""]
            md += ["### Estados del decoder", "",
                   "| Entrada (past) | Salida (present) | Forma | Capas | Valor inicial |", "|---|---|---|---|---|"]
            kv = [r for r in ins if r[0].startswith("past_key_values")]
            conv = [r for r in ins if r[0].startswith("past_conv")]
            rec = [r for r in ins if r[0].startswith("past_recurrent")]
            layers = lambda rows: ", ".join(sorted({r[0].split(".")[1] for r in rows}, key=int))  # noqa: E731
            md += [f"| `past_key_values.N.key` / `.value` | `present.N.key` / `.value` | `{fmt_shape(kv[0][1])}` | {layers(kv)} | "
                   "`[1, 2, 0, 256]` (longitud 0) |",
                   f"| `past_conv.N` | `present_conv.N` | `{fmt_shape(conv[0][1])}` | {layers(conv)} | ceros `[1, 6144, 4]` |",
                   f"| `past_recurrent.N` | `present_recurrent.N` | `{fmt_shape(rec[0][1])}` | {layers(rec)} | ceros `[1, 16, 128, 128]` |",
                   "", "Todos los estados son `float32`. `present.N.key/value` ya incluye el pasado más el token nuevo "
                   "(no concatenes tú); `present_conv`/`present_recurrent` **reemplazan** al estado anterior.", ""]
        else:
            md += table(ins) + ["", "**Salidas**", ""] + table(outs) + [""]
        allops = sorted(set().union(*[set(ops(PKG_ONNX / v / f"{g}.onnx")) for v in VARS]))
        md += ["<details><summary>Operadores (q8 ∪ q4, incluyendo subgrafos)</summary>", "",
               ", ".join(f"`{o}`" for o in allops), "", "</details>", ""]

    d, q = P["modes"]["describir"], P["modes"]["preguntar"]
    md += [
        "## `prompts.json`", "",
        "| Campo | Describir | Preguntar |", "|---|---|---|",
        f"| `text` | «{d['text']}» | «{q['text']}» |",
        f"| `length` (S) | {d['length']} | {q['length']} |",
        f"| `audio_pad_span` [inicio, fin) | — | `{q['audio_pad_span']}` |",
        f"| `image_pad_span` [inicio, fin) | `{d['image_pad_span']}` | `{q['image_pad_span']}` |",
        f"| `positions_scheme` | `{d['positions_scheme']}` (M-RoPE) | `{q['positions_scheme']}` (secuencial) |",
        f"| `next_position` | **{d['next_position']}** | {q['next_position']} |",
        "", f"`eos_token_ids` = `{P['eos_token_ids']}` (`<|im_end|>`, `<|endoftext|>`), `max_new_tokens` = {P['max_new_tokens']}.",
        "`position_ids` es `[3][S]`; la app lo envía como tensor `int64 [3, 1, S]`.", "",
        "## Pseudocódigo", "",
        "```text",
        "# --- una vez ---",
        "sesiones ← crear 4 sesiones de ORT (CPU EP, intra_op_num_threads = hilos)",
        "P ← leer prompts.json ; V ← vocabulario byte-level de tokenizer.json",
        "",
        "# --- por consulta ---",
        "img ← foto RGB recortada al cuadrado central y escalada a 448×448 → uint8 [1,448,448,3] (NHWC, R,G,B)",
        "F_img ← image_encoder(image = img)                                  # float32 [196,1024]",
        "si modo == preguntar:",
        f"    pcm ← AudioRecord 16 kHz mono PCM16 / 32768.0, máximo {P['audio_samples'] // 16000} s, RELLENO con ceros hasta {P['audio_samples']}",
        f"    F_aud ← audio_encoder(pcm = pcm[1,{P['audio_samples']}])                       # float32 [1,{P['audio_tokens']},1024]",
        "",
        "m ← P.modes[modo]",
        "E ← embed_tokens(input_ids = m.input_ids como int64 [1,S])         # float32 [1,S,1024]",
        "E[0, m.image_pad_span[0] : m.image_pad_span[1], :] ← F_img          # copiar 196 filas",
        f"si modo == preguntar: E[0, m.audio_pad_span[0] : m.audio_pad_span[1], :] ← F_aud[0]   # {P['audio_tokens']} filas",
        "",
        "estado ← { past_key_values.N.key/value: ceros [1,2,0,256] ; past_conv.N: ceros [1,6144,4] ;",
        "           past_recurrent.N: ceros [1,16,128,128] }",
        "",
    ]
    md += (
        [
        "# prefill por bloques de B = generation.prefill_chunk tokens (0 = de una vez)",
        "for (i = 0; i < S; i += B):  c ← min(B, S − i)",
        "    out ← decoder(inputs_embeds = E[:, i:i+c], attention_mask = unos int64 [1, i+c],",
        "                  position_ids = m.position_ids[:, :, i:i+c] (int64 [3,1,c]), **estado)",
        "    estado ← { past_* ← present_* correspondiente }",
        "pos ← m.next_position ; total ← S ; generados ← [] ; vistos ← mapa vacío (n-grama → posiciones)",
        "t ← out.next_token[0,0]                                            # id original; NO uses argmax(logits)",
        "repetir hasta generation.max_new_tokens:",
        "    si t ∈ eos_token_ids: terminar",
        "    generados.agregar(t) ; emitir(detok.push(bytes(t)))",
        "    # freno de repeticiones: n = generation.repetition_stop.ngram, k = .count",
        "    g ← últimos n tokens de generados ; vistos[g].agregar(len(generados) − n)",
        "    si |vistos[g]| = k: generados ← generados[: vistos[g][1]] ; texto final = detok(generados) ; terminar",
        "    total ← total + 1",
        "    out ← decoder(inputs_embeds = embed_tokens([[t]]),               # [1,1,1024]",
        "                  attention_mask = unos int64 [1,total],",
        "                  position_ids = [[[pos]],[[pos]],[[pos]]] (int64 [3,1,1]), **estado)",
        "    estado ← { past_* ← present_* correspondiente } ; pos ← pos + 1 ; t ← out.next_token[0,0]",
        "emitir(detok.flush())",
        ] if G else [
        "# prefill",
        "out ← decoder(inputs_embeds = E, attention_mask = unos int64 [1,S],",
        "              position_ids = m.position_ids como int64 [3,1,S], **estado)",
        "pos ← m.next_position ; total ← S ; generados ← []",
        "repetir hasta max_new_tokens:",
        "    t ← argmax(out.logits[0, 0, :])                                 # greedy; logits es [1,1,248320]",
        "    si t ∈ eos_token_ids: terminar",
        "    generados.agregar(t) ; emitir(detok.push(bytes(t)))",
        "    estado ← { past_* ← present_* correspondiente }                 # present.N.key → past_key_values.N.key",
        "    total ← total + 1",
        "    out ← decoder(inputs_embeds = embed_tokens([[t]]),               # [1,1,1024]",
        "                  attention_mask = unos int64 [1,total],",
        "                  position_ids = [[[pos]],[[pos]],[[pos]]] (int64 [3,1,1]), **estado)",
        "    pos ← pos + 1",
        "emitir(detok.flush())",
        ]
    )
    md += [
        "```", "",
        "### Detokenizador (byte-level de Qwen)", "",
        "```text",
        "bytes_to_unicode: la tabla de GPT-2 (256 bytes ↔ 256 caracteres imprimibles); se invierte una vez.",
        "Para cada (token, id) en tokenizer.json.model.vocab: bytes[id] ← [byte_decoder[c] para c en token].",
        "added_tokens con special=true → no producen texto; con special=false → su `content` en UTF-8.",
        "ids 248077…248319 (relleno del vocabulario) → sin texto.",
        "",
        "push(b): buf ← pendiente + b ; si buf termina con un carácter UTF-8 incompleto (lead byte 110xxxxx,",
        "         1110xxxx o 11110xxx sin todos sus bytes de continuación 10xxxxxx), guárdalo en pendiente",
        "         y devuelve solo la parte completa decodificada. flush(): decodifica lo pendiente.",
        "```", "",
        "`golden/detok_cases.json` trae casos `ids → texto` con ñ, á, ¿ y «» (2 de ellos con tokens que por sí solos no "
        "son UTF-8 válido).", "",
        "## Trampas conocidas", "",
        f"1. **La posición del decode no es S.** En Describir la imagen comprime las posiciones (M-RoPE): con S = {d['length']}, el "
        f"primer token generado usa la posición **{d['next_position']}**. Usa siempre `next_position`.",
        "2. **Preguntar usa posiciones secuenciales (1D)**, Describir usa M-RoPE. Es lo que vio el modelo en el entrenamiento: "
        "no «corrijas» Preguntar a M-RoPE.",
        (f"3. **El audio va siempre relleno a la ventana fija de {win} s** ({P['audio_samples']} muestras). Recortarlo a la "
         "duración exacta rompe el EOS (WER 21 % → 168 %); la ventana fija de 10 s se validó en `bitacora/05_h7_ventana_audio.md`. "
         f"La app debe limitar la grabación a {win} s." if G else
         "3. **El audio siempre va relleno a 30 s.** Si se recorta a su duración, el modelo no emite EOS y entra en bucles "
         "(WER 21 % → 168 %). La latencia del prefill de Preguntar (1725 tokens) es un hallazgo para la tesis, no un bug."),
        ("4. **`logits` cubre solo el vocabulario podado** (español ∪ ASCII) y solo el último token: el id del siguiente token "
         "sale de `next_token`." if G else "4. **Logits solo del último token** (`[1,1,248320]`): no hay logits por posición."),
        "5. `attention_mask` crece 1 en cada paso: su longitud es la de la secuencia total (S + tokens ya enviados).",
        "6. Imagen en **NHWC, RGB, uint8**. En Android, `Bitmap.getPixels` da ARGB empaquetado: extrae R, G y B y descarta alfa. "
        "No mandes BGR ni normalices tú: el grafo normaliza.",
        "7. Todas las fronteras son `float32`/`int64`/`uint8`; el fp16 del ViT de q8 es interno.",
        "8. El EOS principal es `<|im_end|>` (248046). `generation_config.json` del modelo solo lista 248044: por eso "
        "`generate()` de transformers sigue después de `<|im_end|>`. La app para en ambos.",
        "9. Cancelación: comprueba la bandera entre pasos del decoder (cada `run` es atómico).",
        "10. Memoria por consulta (además de los pesos): los estados DeltaNet ocupan 18 × 16×128×128×4 B ≈ 18.9 MB (fijo); la caché KV, "
        "6 capas × 2 × 2×L×256×4 B ≈ 24 KB por token (≈ 46 MB a 1925 tokens).",
    ]
    if G:
        md += [
            "11. **Freno de repeticiones:** el modelo base entra en bucles en ≈ 4 % de las descripciones («de cartón de cartón…»). "
            "Si el freno corta, el texto final es más corto que lo ya emitido por streaming: la UI reemplaza el texto mostrado "
            "por el final, y la voz (que lee por oraciones) no debe leer la parte cortada.",
            "12. **Prefill por bloques:** reduce la RAM pico 20–30 % y permite cancelar y mostrar avance entre bloques. Con el "
            "cómputo int8 (`accuracy_level=4`), el redondeo depende del tamaño de bloque: usa exactamente "
            "`generation.prefill_chunk` para reproducir los golden.",
            "13. **No conviertas los estados a arreglos de Kotlin:** pasa los `OnnxTensor` de `present_*` directamente como "
            "`past_*` del siguiente `run` (son ≈ 20–60 MB por paso).",
        ]
    md += [
        "",
        "## Cómo verificar tu implementación", "",
        "1. Abre los 4 `.onnx` en Netron y compara los nombres y formas con este documento.",
        f"2. Corre `python reference.py --check golden/ --variant {VARS[-1] if not G else 'q4'}` en tu PC: debe decir `5/5 casos OK`.",
        ("3. En Android, carga `golden/inputs/<id>/`, ejecuta cada etapa y compara contra `golden/<variante>/<id>/` con las "
         "tolerancias de `golden/<variante>/tolerances.json`. **Paridad del decoder con teacher forcing:** alimenta al decoder "
         "los tokens de `expected.json` (no los tuyos) y, en cada paso k, el argmax de `logits` debe ser `trace_32[k][0]`; "
         "solo se acepta `trace_32[k][1]` si `trace_32[k][2] < tie_margin` (casi empate). Un caso pasa si pasan todos sus pasos "
         "y sus encoders están en tolerancia; el paquete pasa con ≥ 4 de 5 casos (`bitacora/11_paridad_tolerante.md`)."
         if G else
         "3. En Android, carga `golden/inputs/<id>/`, ejecuta cada etapa y compara contra `golden/q8/<id>/` con las tolerancias "
         "de `golden/q8/tolerances.json`. Criterio del plan: 32 tokens idénticos en al menos 4 de 5 casos."),
        "",
    ]
    out = PKG / "docs" / "io_contract.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(md))
    print(f"escrito {out} ({out.stat().st_size / 1e3:.1f} kB)")


if __name__ == "__main__":
    main()
