#!/usr/bin/env python3
"""telefono.py · probar y medir TinyOmni-ES en tu teléfono Android, sin app, con un solo comando.

Requisitos en la PC: Python 3.9+, `pip install -r requirements.txt` y `adb` (Android Platform Tools).
En el teléfono: Opciones de desarrollador → Depuración USB activada, conectado por USB y autorizado.

    python telefono/telefono.py verificar                    ¿la PC ve tu teléfono? ¿hay espacio?
    python telefono/telefono.py demo                         primera prueba: describe una foto y responde una pregunta
    python telefono/telefono.py foto MI_FOTO.jpg             describe TU foto en el teléfono
    python telefono/telefono.py foto MI_FOTO.jpg PREGUNTA.wav    responde TU pregunta hablada (WAV, ≤ 10 s)
    python telefono/telefono.py paridad                      prueba de paridad contra los casos golden (G0)
    python telefono/telefono.py medir                        ronda de medición para la tesis (30–60 min)
    python telefono/telefono.py medir --prueba               la misma ronda en versión mínima, solo para verificar
    python telefono/telefono.py limpiar                      borra del teléfono todo lo que copió esta herramienta

Opciones: --variante q4|q8 (por defecto q4) · --hilos N (por defecto 4)
Los resultados quedan en la carpeta `resultados/` del paquete.
"""
import argparse
import datetime
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

sys.dont_write_bytecode = True  # no dejar __pycache__ en las carpetas del paquete
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent          # carpeta raíz del paquete de la pasantía
MODELO = ROOT / "modelo"                               # el paquete ONNX v1.1.0
TEL = ROOT / "telefono"                                # binarios y datos de esta herramienta
RES = ROOT / "resultados"
D = "/data/local/tmp/tinyomni"                         # carpeta de trabajo en el teléfono (no necesita root)


def titulo(t):
    print("\n" + "=" * 70 + f"\n {t}\n" + "=" * 70, flush=True)


def fallar(msg, ayuda=None):
    print(f"\n[ERROR] {msg}")
    if ayuda:
        print(f"        {ayuda}")
    print("        Consulta docs/06_problemas_frecuentes.md")
    sys.exit(1)


# ------------------------------------------------------------------ adb
def encontrar_adb():
    cand = [shutil.which("adb")]
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(var):
            cand.append(str(Path(os.environ[var]) / "platform-tools" / ("adb.exe" if os.name == "nt" else "adb")))
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        cand.append(str(Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk" / "platform-tools" / "adb.exe"))
    cand.append(str(Path.home() / "Android" / "Sdk" / "platform-tools" / "adb"))
    cand.append(str(Path.home() / "Library" / "Android" / "sdk" / "platform-tools" / "adb"))
    for c in cand:
        if c and Path(c).exists():
            return c
    fallar("No encuentro `adb`.", "Instala Android Platform Tools (o Android Studio) y agrega platform-tools al PATH.")


ADB = None


def adb(*args, check=True):
    r = subprocess.run([ADB, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        fallar(f"adb {' '.join(args[:3])} falló: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.replace("\r", "").strip()


def shell(cmd, check=True):
    return adb("shell", cmd, check=check)


def conectar():
    """Comprueba que hay exactamente un dispositivo autorizado y devuelve su información."""
    global ADB
    ADB = encontrar_adb()
    filas = [l.split("\t") for l in adb("devices").splitlines()[1:] if "\t" in l]
    if not filas:
        fallar("No hay ningún teléfono conectado.",
               "Conecta el teléfono por USB, activa la Depuración USB y acepta el aviso «¿Permitir depuración USB?».")
    if any(e == "unauthorized" for _, e in filas):
        fallar("El teléfono no autorizó a esta PC.", "Desbloquéalo y acepta el aviso «¿Permitir depuración USB?».")
    listos = [s for s, e in filas if e == "device"]
    if len(listos) != 1:
        fallar(f"Hay {len(listos)} dispositivos listos; conecta solo uno.")
    abi = shell("getprop ro.product.cpu.abi")
    if abi not in ("arm64-v8a", "x86_64"):
        fallar(f"El teléfono es {abi}; esta herramienta necesita arm64-v8a (casi todos los teléfonos desde 2017).")
    info = {"modelo": shell("getprop ro.product.model"), "fabricante": shell("getprop ro.product.manufacturer"),
            "android": shell("getprop ro.build.version.release"), "abi": abi, "soc": shell("getprop ro.soc.model", check=False),
            "nucleos": int(shell("nproc") or 4)}
    try:
        info["ram_mb"] = int(shell("grep MemTotal /proc/meminfo").split()[1]) // 1024
    except Exception:
        info["ram_mb"] = None
    try:
        info["libre_mb"] = int(shell("df -k /data/local/tmp").splitlines()[-1].split()[3]) // 1024
    except Exception:
        info["libre_mb"] = None
    return info


def push(src: Path, dst: str, siempre=False):
    """Copia un archivo al teléfono si no está ya ahí con el mismo tamaño y fecha (adb push conserva la fecha), o
    siempre, para tus fotos y preguntas. Así una versión nueva del paquete se copia aunque pese lo mismo."""
    st = src.stat()
    size = st.st_size
    if not siempre and shell(f"stat -c '%s %Y' {dst} 2>/dev/null", check=False) == f"{size} {int(st.st_mtime)}":
        return
    shell(f"mkdir -p {os.path.dirname(dst)}")
    if size > 50e6:
        print(f"   copiando {'/'.join(dst.split('/')[-2:])} ({size / 1e6:.0f} MB)…", flush=True)
    adb("push", str(src), dst)


def preparar(info, variantes=("q4",), vits=()):
    """Copia al teléfono el binario, los datos y los modelos que hagan falta (solo la primera vez)."""
    print("\nPreparando el teléfono (la primera vez tarda unos minutos; después es instantáneo)…", flush=True)
    b = TEL / "bin" / info["abi"]
    push(b / "tinyomni_bench", f"{D}/tinyomni_bench")
    push(b / "libonnxruntime.so", f"{D}/libonnxruntime.so")
    shell(f"chmod 755 {D}/tinyomni_bench")
    for f in sorted((TEL / "datos" / "bench_data").iterdir()):
        push(f, f"{D}/pkg/bench_data/{f.name}")
    for c in sorted((MODELO / "golden" / "inputs").iterdir()):
        for f in sorted(c.glob("*.npy")):
            push(f, f"{D}/pkg/golden/inputs/{c.name}/{f.name}")
    for v in variantes:
        for f in sorted((MODELO / "onnx" / v).iterdir()):
            push(f, f"{D}/pkg/onnx/{v}/{f.name}")
    for v in vits:
        for f in sorted((TEL / "variantes_vit" / v).iterdir()):
            push(f, f"{D}/vit/{v}/{f.name}")
    print("Listo.", flush=True)


def bench(args, vivo=False):
    """Corre el binario en el teléfono y devuelve las líneas JSON que imprime."""
    cmd = f"cd {D} && LD_LIBRARY_PATH={D} ./tinyomni_bench " + " ".join(args)
    p = subprocess.Popen([ADB, "shell", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    rows = []
    for line in p.stdout:
        line = line.replace("\r", "").strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
            if vivo:
                resumen_vivo(rows[-1])
        elif line:
            print("   ", line)
    p.wait()
    if p.returncode != 0 and not rows:
        fallar("El binario terminó con error en el teléfono (ver el mensaje de arriba).")
    return rows


def detokenizer():
    spec = importlib.util.spec_from_file_location("reference", str(MODELO / "reference.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    return ref.Detokenizer(str(MODELO / "tokenizer.json"))


def mostrar_respuesta(r, det, etiqueta):
    texto = det.decode(r["tokens"])
    print(f"\n  {etiqueta}")
    print(f"  Respuesta: «{texto}»")
    extra = f" · audio {r['t_audio_ms'] / 1000:.1f} s" if r["case_mode"] == "preguntar" else ""
    print(f"  Tiempo hasta la primera palabra: {r['ttft_ms'] / 1000:.1f} s (imagen {r['t_image_ms'] / 1000:.1f} s{extra}"
          f" · prefill {r['t_prefill_ms'] / 1000:.1f} s de {r['prefill_tokens']} tokens)")
    print(f"  Velocidad de generación: {r['decode_tok_s']:.1f} tokens/s · {len(r['tokens'])} tokens · "
          f"parada: {r['stop_reason']} · RAM pico {r['rss_peak_mb'] / 1024:.2f} GB")
    print(f"  Carga del modelo: {r['t_load_ms'] / 1000:.1f} s (la app la hace una sola vez, al abrir)")
    return texto


def comparar_con_referencia(r, caso, variante, det):
    exp = json.load(open(MODELO / "golden" / variante / caso / "expected.json", encoding="utf-8"))
    if r["tokens"] == exp["tokens"]:
        print("  ✓ Idéntica a la respuesta de referencia.")
    else:
        print(f"  Referencia (PC): «{exp['text']}»")
        print("  ≈ La frase cambia un poco y es normal: en algunos pasos el modelo duda entre dos palabras casi empatadas,")
        print("    y una CPU distinta puede elegir la otra. Lo que comprueba que todo está bien es `telefono.py paridad`.")


# ------------------------------------------------------------------ entradas propias
def foto_a_npy(ruta: Path, dst: Path):
    try:
        from PIL import Image
    except ImportError:
        fallar("Falta Pillow.", "pip install -r requirements.txt")
    import numpy as np
    img = Image.open(ruta).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((448, 448), Image.BICUBIC)
    np.save(dst, np.asarray(img, dtype=np.uint8)[None])


def wav_a_npy(ruta: Path, dst: Path, n_muestras: int):
    import numpy as np
    try:
        with wave.open(str(ruta), "rb") as w:
            sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
    except wave.Error:
        fallar(f"{ruta.name} no es un WAV PCM.", "Conviértelo: ffmpeg -i pregunta.m4a -ac 1 -ar 16000 -sample_fmt s16 pregunta.wav")
    if sw != 2:
        fallar("El WAV debe ser PCM de 16 bits.", "ffmpeg -i entrada.wav -ac 1 -ar 16000 -sample_fmt s16 pregunta.wav")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)
    if sr != 16000:
        print(f"   (aviso: el WAV está a {sr} Hz; lo remuestreo a 16 kHz. Para la mejor calidad grábalo a 16 kHz)")
        t = np.arange(int(len(x) * 16000 / sr)) * (sr / 16000)
        x = np.interp(t, np.arange(len(x)), x).astype(np.float32)
    dur = len(x) / 16000
    if dur > n_muestras / 16000:
        print(f"   (aviso: la pregunta dura {dur:.1f} s; solo se usan los primeros {n_muestras // 16000} s)")
    x = x[:n_muestras]
    np.save(dst, np.pad(x, (0, n_muestras - len(x)))[None].astype(np.float32))


# ------------------------------------------------------------------ comandos
def cmd_verificar(a):
    titulo("1 · Verificación del teléfono")
    info = conectar()
    print(f"  Teléfono: {info['fabricante']} {info['modelo']} · Android {info['android']} · {info['abi']}"
          f" · {info['nucleos']} núcleos · SoC {info['soc'] or '(no reportado)'}")
    print(f"  RAM: {info['ram_mb']} MB · espacio libre en /data/local/tmp: {info['libre_mb']} MB")
    ok = True
    if info["ram_mb"] and info["ram_mb"] < 5500:
        print("  [AVISO] Menos de 6 GB de RAM: la variante q4 debería funcionar, pero cierra otras apps.")
    if info["libre_mb"] is not None and info["libre_mb"] < 1500:
        print("  [AVISO] Menos de 1.5 GB libres: libera espacio antes de `demo` (necesita ≈ 1.1 GB).")
        ok = False
    if info["abi"] == "x86_64":
        print("  [AVISO] Es un emulador x86_64: sirve para probar el flujo, pero es muy lento (≈ 1 token/s).")
    print("\n  Todo listo. Siguiente paso:  python telefono/telefono.py demo" if ok else "")


def cmd_demo(a):
    titulo("2 · Demo: TinyOmni-ES corriendo en tu teléfono")
    info = conectar()
    print(f"  Teléfono: {info['fabricante']} {info['modelo']} ({info['abi']})")
    preparar(info, (a.variante,))
    det = detokenizer()
    casos = json.load(open(MODELO / "golden" / "cases.json", encoding="utf-8"))
    d = next((c for c in casos if c["id"] == "d2_almohada"), next(c for c in casos if c["mode"] == "describir"))
    p = next(c for c in casos if c["mode"] == "preguntar")
    G = f"{D}/pkg/golden/inputs"
    print(f"\nModo DESCRIBIR con la foto de ejemplo ejemplos/{d['id']}.png …", flush=True)
    r = bench(["run", "--models", f"{D}/pkg", "--variant", a.variante, "--threads", str(a.hilos),
               "--image", f"{G}/{d['id']}/image_u8.npy"])[0]
    mostrar_respuesta(r, det, f"Describir · ejemplos/{d['id']}.png")
    comparar_con_referencia(r, d["id"], a.variante, det)
    print(f"\nModo PREGUNTAR con la foto ejemplos/{p['id']}.png y la pregunta hablada «{p.get('question_es', '')}» …",
          flush=True)
    r = bench(["run", "--models", f"{D}/pkg", "--variant", a.variante, "--threads", str(a.hilos),
               "--image", f"{G}/{p['id']}/image_u8.npy", "--pcm", f"{G}/{p['id']}/pcm.npy"])[0]
    mostrar_respuesta(r, det, f"Preguntar · ejemplos/{p['id']}.png + ejemplos/{p['id']}.wav")
    comparar_con_referencia(r, p["id"], a.variante, det)
    print("\n  ¡Funciona! Ahora prueba con una foto tuya:")
    print("     python telefono/telefono.py foto ruta/a/tu_foto.jpg")
    print("     python telefono/telefono.py foto ruta/a/tu_foto.jpg tu_pregunta.wav")


def cmd_foto(a):
    titulo("Tu foto en el teléfono")
    foto = Path(a.foto)
    if not foto.exists():
        fallar(f"No existe {foto}")
    info = conectar()
    preparar(info, (a.variante,))
    prompts = json.load(open(MODELO / "prompts.json", encoding="utf-8"))
    tmp = Path(tempfile.mkdtemp())
    foto_a_npy(foto, tmp / "foto.npy")
    push(tmp / "foto.npy", f"{D}/tmp/foto.npy", siempre=True)
    args = ["run", "--models", f"{D}/pkg", "--variant", a.variante, "--threads", str(a.hilos), "--image", f"{D}/tmp/foto.npy"]
    if a.pregunta:
        wav_a_npy(Path(a.pregunta), tmp / "pregunta.npy", prompts["audio_samples"])
        push(tmp / "pregunta.npy", f"{D}/tmp/pregunta.npy", siempre=True)
        args += ["--pcm", f"{D}/tmp/pregunta.npy"]
    print(f"\nProcesando {foto.name}{' con la pregunta ' + Path(a.pregunta).name if a.pregunta else ''} …", flush=True)
    r = bench(args)[0]
    det = detokenizer()
    texto = mostrar_respuesta(r, det, "Preguntar" if a.pregunta else "Describir")
    RES.mkdir(exist_ok=True)
    with open(RES / "mis_pruebas.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"fecha": datetime.datetime.now().isoformat(timespec="seconds"), "foto": str(foto),
                             "pregunta": a.pregunta, "texto": texto, **{k: v for k, v in r.items() if k != "device"},
                             "telefono": f"{info['fabricante']} {info['modelo']}"}, ensure_ascii=False) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n  (guardado en resultados/mis_pruebas.jsonl)")


def cmd_paridad(a):
    titulo("3 · Prueba de paridad en tu teléfono (G0)")
    info = conectar()
    variantes = ["q4", "q8"] if a.variante == "todas" else [a.variante]
    preparar(info, variantes)
    RES.mkdir(exist_ok=True)
    out = RES / f"paridad_{info['modelo'].replace(' ', '_')}_{datetime.datetime.now():%Y%m%d_%H%M}.jsonl"
    total_ok = True
    for v in variantes:
        print(f"\nVariante {v}: corriendo los 5 casos golden con teacher forcing (≈ 1–3 min en un teléfono)…", flush=True)
        rows = bench(["pipeline", "--models", f"{D}/pkg", "--variant", v, "--threads", str(a.hilos), "--reps", "1",
                      "--warmup", "0", "--tag", f"paridad_{v}"], vivo=True)
        with open(out, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        ok = sum(r.get("forced_ok", False) for r in rows)
        for r in rows:
            estado = "OK   " if r.get("forced_ok") else "FALLA"
            nota = f" (casi empates aceptados: {r['forced_ties']})" if r.get("forced_ties") else ""
            print(f"   {estado} {r['case']:14s} pasos {r['forced_steps_ok']}/{r['forced_steps']}{nota}")
        aprobado = ok >= 4
        total_ok &= aprobado
        print(f"  RESULTADO {v}: {ok}/5 casos OK → {'APROBADO' if aprobado else 'NO APROBADO'} (se requieren 4)")
    print(f"\n  Resultados en {out.relative_to(ROOT)}")
    if not total_ok:
        print("  Envía ese archivo a Ramsés: puede ser un problema de kernels en tu teléfono.")


def resumen_vivo(r):
    m = r.get("mode")
    if m == "decoder":
        print(f"   hilos={r['threads']} contexto={r['context']} bloque={r.get('prefill_chunk') or '-'} → "
              f"prefill {r['prefill_ms']['median'] / 1000:.1f} s · decode {r['decode_tok_s']['median']:.1f} tok/s", flush=True)
    elif m == "encoder":
        print(f"   {Path(r['graph']).parent.name}/{Path(r['graph']).name}: {r['run_ms']['median']:.0f} ms", flush=True)
    elif m == "pipeline":
        print(f"   {r['case']:14s} hilos={r['threads']} → TTFT {r['ttft_ms']['median'] / 1000:.1f} s · "
              f"decode {r['decode_tok_s']['median']:.1f} tok/s · paridad {'OK' if r.get('forced_ok') else 'FALLA'}", flush=True)


def cmd_medir(a):
    titulo("4 · Ronda de medición para la tesis")
    info = conectar()
    print(f"  Teléfono: {info['fabricante']} {info['modelo']} · {info['nucleos']} núcleos · RAM {info['ram_mb']} MB")
    print("  Antes de empezar: pantalla encendida, modo avión, brillo al 50 %, batería entre 50 y 90 % y SIN cargador"
          " si es posible.\n  No uses el teléfono mientras mide. Tarda entre 30 y 60 minutos.")
    if a.prueba:
        print("  MODO PRUEBA: una pasada mínima para verificar que la ronda funciona. Sus cifras NO sirven para la tesis.")
    if not a.si:
        input("  Pulsa Enter para empezar (Ctrl+C para cancelar)… ")
    vits = [d.name for d in sorted((TEL / "variantes_vit").iterdir()) if d.is_dir()]
    preparar(info, ("q4", "q8"), vits)
    RES.mkdir(exist_ok=True)
    pref = "prueba" if a.prueba else "medicion"
    out = RES / f"{pref}_{info['modelo'].replace(' ', '_')}_{datetime.datetime.now():%Y%m%d_%H%M}.jsonl"
    freqs = []
    for c in range(info["nucleos"]):
        f = shell(f"cat /sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq 2>/dev/null", check=False)
        freqs.append((int(f) if f.isdigit() else 0, c))
    rapidos = [c for _, c in sorted(freqs, reverse=True)[:4]]
    mascara = format(sum(1 << c for c in rapidos), "x")
    tiene_taskset = shell("command -v taskset >/dev/null 2>&1 && echo si", check=False) == "si"
    with open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"mode": "telefono", **info, "nucleos_rapidos": rapidos,
                             "frecuencias_mhz": {c: f // 1000 for f, c in freqs}}, ensure_ascii=False) + "\n")
    T = ",".join(str(t) for t in (1, 2, 4, 6, 8) if t <= info["nucleos"])
    P = f"{D}/pkg"
    bloques = [
        ("Decode q4 por número de hilos", "q4_hilos", "", ["decoder", "--decoder", f"{P}/onnx/q4/decoder.onnx", "--threads", T,
                                               "--contexts", "216", "--reps", "3", "--warmup", "1"]),
        ("Decode q8 por número de hilos", "q8_hilos", "", ["decoder", "--decoder", f"{P}/onnx/q8/decoder.onnx", "--threads", T,
                                               "--contexts", "216", "--reps", "3", "--warmup", "1"]),
        ("Decode q4 fijado a los 4 núcleos más rápidos", "q4_afinidad_" + (mascara if tiene_taskset else "no_disponible"),
         mascara if tiene_taskset else "",
         ["decoder", "--decoder", f"{P}/onnx/q4/decoder.onnx", "--threads", "4", "--contexts", "216", "--reps", "3", "--warmup", "1"]),
        ("Decode q4 sin spinning", "q4_sin_spin", "", ["decoder", "--decoder", f"{P}/onnx/q4/decoder.onnx", "--threads", "4",
                                        "--contexts", "216", "--reps", "3", "--warmup", "1", "--spin", "0"]),
        ("Prefill de Preguntar (725 tokens): entero y por bloques", "prefill725_entero", "",
         ["decoder", "--decoder", f"{P}/onnx/q4/decoder.onnx", "--threads", "4", "--contexts", "725", "--reps", "2", "--warmup", "1"]),
        ("", "prefill725_b256", "", ["decoder", "--decoder", f"{P}/onnx/q4/decoder.onnx", "--threads", "4", "--contexts", "725", "--chunk", "256",
                  "--reps", "2", "--warmup", "1"]),
        ("", "prefill725_b512", "", ["decoder", "--decoder", f"{P}/onnx/q4/decoder.onnx", "--threads", "4", "--contexts", "725", "--chunk", "512",
                  "--reps", "2", "--warmup", "1"]),
        ("Encoders del paquete (ViT fp16 y audio de 10 s)", "enc_paquete", "", ["encoders", "--models", P, "--variant", "q4", "--threads", "4",
                                                                "--reps", "3", "--warmup", "1"]),
    ]
    for v in vits:
        bloques.append((f"ViT alternativo: {v}", f"enc_{v}", "", ["encoders", "--models", P, "--variant", "q4", "--image",
                                                       f"{D}/vit/{v}/image_encoder.onnx", "--threads", "4", "--reps", "3", "--warmup", "1"]))
    for t in [x for x in (2, 4, 6) if x <= info["nucleos"]]:
        bloques.append((f"Paquete q4 completo sobre los golden, {t} hilos", f"pipeline_q4_{t}h", "",
                        ["pipeline", "--models", P, "--variant", "q4", "--threads", str(t), "--reps", "2", "--warmup", "1"]))
    bloques.append(("Paquete q8 completo sobre los golden, 4 hilos", "pipeline_q8_4h", "",
                    ["pipeline", "--models", P, "--variant", "q8", "--threads", "4", "--reps", "2", "--warmup", "1"]))
    if a.prueba:  # misma secuencia de bloques, con lo mínimo en cada uno
        bloques = [(n, tg, m, _minimo(x)) for n, tg, m, x in bloques
                   if not (x[0] == "pipeline" and ("q8" in x or x[x.index("--threads") + 1] != "4"))]
    t0 = time.time()
    for i, (nombre, tag, mask, args) in enumerate(bloques):
        if nombre:
            temp = shell("dumpsys battery | grep temperature", check=False).split(":")[-1].strip()
            print(f"\n[{i + 1}/{len(bloques)}] {nombre}  (batería {int(temp) / 10 if temp.isdigit() else '?'} °C, "
                  f"{(time.time() - t0) / 60:.0f} min transcurridos)", flush=True)
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"mode": "thermal", "tag": tag, "battery_temp_c": int(temp) / 10 if temp.isdigit() else None,
                                     "time": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
            if i > 0 and not a.prueba:
                time.sleep(30)  # enfriar entre bloques
        rows = bench(args + ["--tag", tag], vivo=True) if not mask else bench_taskset(mask, args + ["--tag", tag])
        with open(out, "a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sys.path.insert(0, str(TEL))
    import summarize
    md = out.with_suffix(".md")
    md.write_text(summarize.tables([str(out)]), encoding="utf-8")
    print(f"\nListo en {(time.time() - t0) / 60:.0f} min. Resultados:\n  {out.relative_to(ROOT)}\n  {md.relative_to(ROOT)}")
    print("Envía ambos archivos a Ramsés (y súbelos a tu repositorio en una rama `mediciones`).")


def _minimo(args):
    """Versión de prueba de un bloque: 1 repetición sin calentamiento, pocos pasos y menos hilos."""
    x = list(args)
    for k, v in (("--reps", "1"), ("--warmup", "0")):
        if k in x:
            x[x.index(k) + 1] = v
    if x[0] == "decoder":
        x[x.index("--threads") + 1] = "4" if "," in x[x.index("--threads") + 1] else x[x.index("--threads") + 1]
        x += ["--steps", "4"]
    if x[0] == "pipeline":
        x += ["--max_new_tokens", "8"]
    return x


def bench_taskset(mask, args):
    cmd = f"cd {D} && LD_LIBRARY_PATH={D} taskset {mask} ./tinyomni_bench " + " ".join(args)
    r = subprocess.run([ADB, "shell", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    rows = [json.loads(l) for l in r.stdout.replace("\r", "").splitlines() if l.startswith("{")]
    for x in rows:
        resumen_vivo(x)
    return rows


def cmd_limpiar(a):
    conectar()
    shell(f"rm -rf {D}")
    print(f"Borrado {D} del teléfono.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("verificar", "demo", "paridad", "medir", "limpiar"):
        s = sub.add_parser(n)
        s.add_argument("--variante", default="todas" if n == "paridad" else "q4",
                       choices=["q4", "q8", "todas"] if n == "paridad" else ["q4", "q8"])
        s.add_argument("--hilos", type=int, default=4)
        s.add_argument("--si", action="store_true", help="no pedir confirmación (medir)")
        s.add_argument("--prueba", action="store_true", help="medir: pasada mínima para verificar el flujo (no para la tesis)")
    s = sub.add_parser("foto")
    s.add_argument("foto")
    s.add_argument("pregunta", nargs="?")
    s.add_argument("--variante", default="q4", choices=["q4", "q8"])
    s.add_argument("--hilos", type=int, default=4)
    a = ap.parse_args()
    {"verificar": cmd_verificar, "demo": cmd_demo, "foto": cmd_foto, "paridad": cmd_paridad, "medir": cmd_medir,
     "limpiar": cmd_limpiar}[a.cmd](a)


if __name__ == "__main__":
    main()
