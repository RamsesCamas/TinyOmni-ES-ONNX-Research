#!/usr/bin/env bash
# run_android.sh · Ronda de medición de TinyOmni-ES en un teléfono Android por adb (CPU, ONNX Runtime 1.32.0).
#
# Mide en una sola corrida el paquete publicado (v1.0.0, q8) y el candidato v1.1.0-rc (q4 GPTQ y q8), más las
# variantes de encoders, para decidir la variante del ViT, los hilos y confirmar la paridad en ARM (G0).
#
# Requisitos: teléfono con depuración USB activada y autorizado (`adb devices` lo muestra como "device"),
# ≥ 5 GB libres, la pantalla encendida y el teléfono desconectado del cargador si es posible (o anotarlo).
#
# Uso (desde la PC, en ~/Research/TinyOmni-ES-ONNX):
#   bash bench/run_android.sh            # ronda completa (~50–70 min)
#   QUICK=1 bash bench/run_android.sh    # prueba rápida de que todo funciona (~5 min)
#   ABI=x86_64 bash bench/run_android.sh # emulador x86_64 (solo para probar el script)
#
# Deja los resultados en bitacora/mediciones/<ronda>_<modelo>_<fecha>.jsonl y un resumen en Markdown al lado.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ABI=${ABI:-arm64-v8a}
RONDA=${RONDA:-rondaA}
V100=$ROOT/work/bench_pkg               # paquete publicado v1.0.0 (+ bench_data)
RC=$ROOT/staging/v1.1.0-rc              # candidato v1.1.0 (+ bench_data)
CAND=$ROOT/work/cand
BIN=$ROOT/work/build_android/$ABI
D=/data/local/tmp/tinyomni
QUICK=${QUICK:-0}
PY=${PY:-$ROOT/.venv/bin/python}

[ -d "$RC/onnx/q4" ] || { echo "Falta el candidato en $RC (export/80_build_rc.py)."; exit 1; }
"$PY" -P "$ROOT/bench/prep_data.py" "$V100" >/dev/null && "$PY" -P "$ROOT/bench/prep_data.py" "$RC" >/dev/null
adb get-state >/dev/null 2>&1 || { echo "No hay teléfono conectado: revisa 'adb devices'."; exit 1; }
[ "$(adb devices | grep -cw device)" -eq 1 ] || { echo "Conecta exactamente un dispositivo."; adb devices; exit 1; }
DEV_ABI=$(adb shell getprop ro.product.cpu.abi | tr -d '\r')
[ "$DEV_ABI" = "$ABI" ] || { echo "El dispositivo es $DEV_ABI y el binario es $ABI."; exit 1; }
MODEL=$(adb shell getprop ro.product.model | tr -d '\r' | tr ' /' '__')
FREE_KB=$(adb shell df -k /data/local/tmp | tail -1 | awk '{print $4}' | tr -d '\r')
NEED_KB=$((5000*1024)); [ "$QUICK" = 1 ] && NEED_KB=$((1100*1024))
[ "$FREE_KB" -ge "$NEED_KB" ] || { echo "Espacio libre insuficiente en /data/local/tmp: $((FREE_KB/1024)) MB (se necesitan $((NEED_KB/1024)))"; exit 1; }
STAMP=$(date +%Y%m%d_%H%M)
OUT=$ROOT/bitacora/mediciones/${RONDA}_${MODEL}_${STAMP}.jsonl
mkdir -p "$(dirname "$OUT")"
echo "Dispositivo: $MODEL ($DEV_ABI) · salida: $OUT"

# ---- núcleos: los N más rápidos según cpuinfo_max_freq, para fijar afinidad
NCPU=$(adb shell nproc | tr -d '\r')
FREQS=$(adb shell 'for c in /sys/devices/system/cpu/cpu[0-9]*; do f=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null || echo 0); echo "${c##*cpu} $f"; done' | tr -d '\r')
HAS_TASKSET=0; adb shell 'command -v taskset >/dev/null 2>&1' && HAS_TASKSET=1
mask_top() { echo "$FREQS" | sort -k2,2nr -k1,1nr | head -n "$1" | awk '{m+=2^$1} END {printf "%x", m}'; }
echo "CPUs: $NCPU · frecuencias máximas: $(echo "$FREQS" | awk '{printf "%s:%s ", $1, $2/1000}')MHz"

# ---- copiar archivos (se omiten los que ya están con el mismo tamaño)
push() { # origen destino_relativo
  local src=$1 dst=$D/$2 sz
  sz=$(stat -c %s "$src")
  if [ "$(adb shell "stat -c %s $dst 2>/dev/null" | tr -d '\r')" != "$sz" ]; then
    adb shell mkdir -p "$(dirname "$dst")"; adb push "$src" "$dst" >/dev/null; echo "  ↑ $2"
  fi
}
push_pkg() { # paquete prefijo variantes…
  local P=$1 pre=$2; shift 2
  for v in "$@"; do for f in "$P"/onnx/$v/*; do push "$f" "$pre/onnx/$v/$(basename "$f")"; done; done
  for f in "$P"/bench_data/*; do push "$f" "$pre/bench_data/$(basename "$f")"; done
  for c in $(ls "$P/golden/inputs"); do for f in "$P/golden/inputs/$c"/*.npy; do push "$f" "$pre/golden/inputs/$c/$(basename "$f")"; done; done
}
echo "Copiando archivos al teléfono…"
push "$BIN/tinyomni_bench" tinyomni_bench
push "$BIN/libonnxruntime.so" libonnxruntime.so
adb shell chmod 755 $D/tinyomni_bench
if [ "$QUICK" = 1 ]; then
  push_pkg "$RC" rc q4
else
  push_pkg "$RC" rc q4 q8
  push_pkg "$V100" v100 q8
  for c in vit_fp32 vit_w8 vit_w8a4 aud_w8a4; do for f in "$CAND/$c"/*.onnx*; do push "$f" "cand/$c/$(basename "$f")"; done; done
  for f in "$V100"/onnx/q4/image_encoder.onnx*; do push "$f" "cand/vit_q4oc/$(basename "$f")"; done
fi

RUN() { # etiqueta, afinidad (hex o ""), argumentos…
  local tag=$1 mask=$2; shift 2
  local temp; temp=$(adb shell dumpsys battery 2>/dev/null | awk '/temperature/ {print $2/10; exit}' | tr -d '\r')
  echo "{\"mode\":\"thermal\",\"tag\":\"$tag\",\"battery_temp_c\":${temp:-null},\"time\":\"$(date +%FT%T)\"}" >> "$OUT"
  echo "▶ $tag (batería ${temp:-?} °C)"
  local pre=""; [ -n "$mask" ] && [ "$HAS_TASKSET" = 1 ] && pre="taskset $mask"
  adb shell "cd $D && LD_LIBRARY_PATH=$D $pre ./tinyomni_bench $* --tag $tag" | tr -d '\r' | tee -a "$OUT" \
    | "$PY" -P "$ROOT/bench/summarize.py" --live
}
COOL() { [ "$QUICK" = 1 ] || { echo "  (enfriando 45 s)"; sleep 45; }; }

T="1,2,4"; [ "$NCPU" -ge 6 ] && T="1,2,4,6"; [ "$NCPU" -ge 8 ] && T="1,2,4,6,8"
if [ "$QUICK" = 1 ]; then
  RUN quick_decoder "" decoder --decoder $D/rc/onnx/q4/decoder.onnx --threads 4 --contexts 216 --reps 1 --warmup 1
  RUN quick_pipeline "" pipeline --models $D/rc --variant q4 --threads 4 --reps 1 --warmup 0
else
  # 1. tasa de decode por variante y número de hilos (contexto corto)
  RUN dec_threads_rc_q4 "" decoder --decoder $D/rc/onnx/q4/decoder.onnx --threads $T --contexts 216 --reps 3 --warmup 1; COOL
  RUN dec_threads_v100_q8 "" decoder --decoder $D/v100/onnx/q8/decoder.onnx --threads $T --contexts 216 --reps 3 --warmup 1; COOL
  RUN dec_threads_rc_q8 "" decoder --decoder $D/rc/onnx/q8/decoder.onnx --threads $T --contexts 216 --reps 3 --warmup 1; COOL
  # 2. afinidad a núcleos rápidos y spinning (rc q4, 4 hilos)
  RUN dec_pin4_rc_q4 "$(mask_top 4)" decoder --decoder $D/rc/onnx/q4/decoder.onnx --threads 4 --contexts 216 --reps 3 --warmup 1
  RUN dec_nospin_rc_q4 "" decoder --decoder $D/rc/onnx/q4/decoder.onnx --threads 4 --contexts 216 --reps 3 --warmup 1 --spin 0
  COOL
  # 3. contexto largo y prefill por bloques
  RUN dec_context_rc_q4 "" decoder --decoder $D/rc/onnx/q4/decoder.onnx --threads 4 --contexts 725,1725 --reps 2 --warmup 1; COOL
  RUN dec_context_v100_q8 "" decoder --decoder $D/v100/onnx/q8/decoder.onnx --threads 4 --contexts 1725 --reps 2 --warmup 1; COOL
  RUN dec_chunk256_rc_q4 "" decoder --decoder $D/rc/onnx/q4/decoder.onnx --threads 4 --contexts 725 --chunk 256 --reps 2 --warmup 1
  RUN dec_chunk512_rc_q4 "" decoder --decoder $D/rc/onnx/q4/decoder.onnx --threads 4 --contexts 725 --chunk 512 --reps 2 --warmup 1
  COOL
  # 4. encoders: ViT fp16 (v1.0.0 y rc), fp32, w8, w8+int8, q4 de onnx-community; audio 30 s, 30 s int8 y 10 s (rc)
  RUN enc_v100_q8 "" encoders --models $D/v100 --variant q8 --threads 4 --reps 3 --warmup 1
  RUN enc_rc_q4 "" encoders --models $D/rc --variant q4 --threads 4 --reps 3 --warmup 1
  for c in vit_fp32 vit_w8 vit_w8a4 vit_q4oc; do
    RUN "enc_$c" "" encoders --models $D/rc --variant q4 --image $D/cand/$c/image_encoder.onnx --threads 4 --reps 3 --warmup 1
  done
  RUN enc_aud_w8a4 "" encoders --models $D/v100 --variant q8 --audio $D/cand/aud_w8a4/audio_encoder.onnx --threads 4 --reps 3 --warmup 1
  COOL
  # 5. paquetes completos sobre golden: paridad (G0) + TTFT por etapa
  RUN pipeline_v100_q8 "" pipeline --models $D/v100 --variant q8 --threads 4 --reps 2 --warmup 1; COOL
  RUN pipeline_rc_q4 "" pipeline --models $D/rc --variant q4 --threads 4 --reps 2 --warmup 1; COOL
  RUN pipeline_rc_q8 "" pipeline --models $D/rc --variant q8 --threads 4 --reps 2 --warmup 1
  RUN pipeline_rc_q4_2hilos "" pipeline --models $D/rc --variant q4 --threads 2 --reps 2 --warmup 1
fi
"$PY" -P "$ROOT/bench/summarize.py" "$OUT" > "${OUT%.jsonl}.md"
echo
echo "Listo. Resultados: $OUT"
echo "Resumen:          ${OUT%.jsonl}.md"
echo "(Los archivos quedan en $D; para borrarlos: adb shell rm -rf $D)"
