#!/usr/bin/env python3
"""summarize.py · JSONL de bench.py / tinyomni_bench → tablas Markdown para la bitácora.

  python summarize.py archivo.jsonl [más.jsonl …] > resumen.md
  … | python summarize.py --live          (una línea legible por medición, para ver el progreso)
"""
import json
import sys


def med(v):
    return v["median"] if isinstance(v, dict) else v


def iqr(v):
    return f"{v['q1']:.1f}–{v['q3']:.1f}" if isinstance(v, dict) and "q1" in v else ""


def name_of(r):
    g = r.get("decoder") or r.get("graph") or ""
    parts = [p for p in g.split("/") if p]
    return "/".join(parts[-3:-1]) if len(parts) >= 3 else g


def live():
    for line in sys.stdin:
        line = line.strip()
        if not line.startswith("{"):
            if line:
                print("   ", line)
            continue
        r = json.loads(line)
        m = r.get("mode")
        if m == "decoder":
            print(f"   {r['tag']}: hilos={r['threads']} S={r['context']} chunk={r.get('prefill_chunk', 0)} "
                  f"prefill={med(r['prefill_ms']):.0f} ms decode={med(r['decode_tok_s']):.1f} tok/s RSS={r['rss_peak_mb']:.0f} MB")
        elif m == "encoder":
            print(f"   {r['tag']}: {name_of(r)} hilos={r['threads']} {med(r['run_ms']):.0f} ms (carga {r['t_load_ms']:.0f} ms)")
        elif m == "pipeline":
            print(f"   {r['tag']}: {r['case']} TTFT={med(r['ttft_ms']):.0f} ms (img {med(r['t_image_ms']):.0f}, aud "
                  f"{med(r['t_audio_ms']):.0f}, prefill {med(r['t_prefill_ms']):.0f}) decode={med(r['decode_tok_s']):.1f} tok/s "
                  f"golden32={r['tokens32_equal_golden']} forzado={r.get('forced_ok', '-')} RSS={r['rss_peak_mb']:.0f} MB")


def tables(paths):
    rows = [json.loads(l) for p in paths for l in open(p, encoding="utf-8") if l.startswith("{")]
    dev = next((r["device"] for r in rows if "device" in r), {})
    out = [f"# Resumen de mediciones", "", f"Archivos: {', '.join(paths)}", "", f"Dispositivo: `{json.dumps(dev, ensure_ascii=False)}`", ""]
    dec = [r for r in rows if r.get("mode") == "decoder"]
    if dec:
        out += ["## Decoder (sintético)", "",
                "| Etiqueta | Grafo | Hilos | Contexto | Bloque prefill | Prefill ms (med) | Decode tok/s (med) | IQR tok/s | RSS MB |",
                "|---|---|---|---|---|---|---|---|---|"]
        for r in dec:
            out.append(f"| {r['tag']} | {name_of(r)} | {r['threads']} | {r['context']} | {r.get('prefill_chunk') or '—'} | "
                       f"{med(r['prefill_ms']):.0f} | **{med(r['decode_tok_s']):.1f}** | {iqr(r['decode_tok_s'])} | {r['rss_peak_mb']:.0f} |")
        out.append("")
    enc = [r for r in rows if r.get("mode") == "encoder"]
    if enc:
        out += ["## Encoders", "", "| Etiqueta | Grafo | Hilos | ms (med) | IQR | carga ms |", "|---|---|---|---|---|---|"]
        for r in enc:
            out.append(f"| {r['tag']} | {name_of(r)}/{(r.get('graph') or '').split('/')[-1]} | {r['threads']} | "
                       f"**{med(r['run_ms']):.0f}** | {iqr(r['run_ms'])} | {r['t_load_ms']:.0f} |")
        out.append("")
    pip = [r for r in rows if r.get("mode") == "pipeline"]
    if pip:
        out += ["## Pipeline sobre golden", "",
                "| Etiqueta | Caso | Hilos | image ms | audio ms | prefill (tokens) ms | TTFT ms | Decode tok/s | 32 tokens = golden | paridad forzada | RSS MB |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in pip:
            out.append(f"| {r['tag']} | {r['case']} | {r['threads']} | {med(r['t_image_ms']):.0f} | {med(r['t_audio_ms']):.0f} | "
                       f"({r['prefill_tokens']}) {med(r['t_prefill_ms']):.0f} | **{med(r['ttft_ms']):.0f}** | "
                       f"**{med(r['decode_tok_s']):.1f}** | {r['tokens32_equal_golden']} | "
                       f"{(str(r.get('forced_steps_ok')) + '/' + str(r.get('forced_steps'))) if r.get('forced_steps', -1) >= 0 else '—'} | "
                       f"{r['rss_peak_mb']:.0f} |")
        out.append("")
    th = [r for r in rows if r.get("mode") == "thermal"]
    if th:
        out += ["## Temperatura de batería al inicio de cada bloque", "",
                " · ".join(f"{r['tag']}: {r['battery_temp_c']} °C" for r in th), ""]
    return "\n".join(out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--live":
        live()
    else:
        print(tables(sys.argv[1:]))
