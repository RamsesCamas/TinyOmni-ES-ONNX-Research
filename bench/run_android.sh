#!/usr/bin/env bash
# run_android.sh · Ronda de medición de TinyOmni-ES en un teléfono Android por adb (CPU, ONNX Runtime 1.32.0).
#
# Requisitos: teléfono con depuración USB activada y autorizado (`adb devices` lo muestra como "device"),
# ≥ 5.2 GB libres, la pantalla encendida y el teléfono desconectado del cargador si es posible (o anotarlo).
#
# Uso (desde la PC, en ~/Research/TinyOmni-ES-ONNX):
#   bash bench/run_android.sh            # ronda completa (~45 min)
#   QUICK=1 bash bench/run_android.sh    # prueba rápida de que todo funciona (~5 min)
#   ABI=x86_64 bash bench/run_android.sh # emulador x86_64 (solo para probar el script)
#
# Deja los resultados en bitacora/mediciones/<ronda>_<modelo>_<fecha>.jsonl y un resumen en Markdown al lado.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ABI=${ABI:-arm64-v8a}
RONDA=${RONDA:-rondaA}
PKG=$ROOT/work/bench_pkg
CAND=$ROOT/work/cand
BIN=$ROOT/work/build_android/$ABI
D=/data/local/tmp/tinyomni
QUICK=${QUICK:-0}
PY=${PY:-$ROOT/.venv/bin/python}

adb get-state >/dev/null 2>&1 || { echo "No hay teléfono conectado: revisa 'adb devices'."; exit 1; }
[ "$(adb devices | grep -cw device)" -eq 1 ] || { echo "Conecta exactamente un dispositivo."; adb devices; exit 1; }
DEV_ABI=$(adb shell getprop ro.product.cpu.abi | tr -d '\r')
[ "$DEV_ABI" = "$ABI" ] || { echo "El dispositivo es $DEV_ABI y el binario es $ABI."; exit 1; }
MODEL=$(adb shell getprop ro.product.model | tr -d '\r' | tr ' /' '__')
FREE_KB=$(adb shell df -k /data/local/tmp | tail -1 | awk '{print $4}' | tr -d '\r')
NEED_KB=$((5200*1024)); [ "$QUICK" = 1 ] && NEED_KB=$((1700*1024))
[ "$FREE_KB" -ge "$NEED_KB" ] || { echo "Espacio libre insuficiente en /data/local/tmp: $((FREE_KB/1024)) MB"; exit 1; }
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
echo "Copiando archivos al teléfono…"
push "$BIN/tinyomni_bench" tinyomni_bench
push "$BIN/libonnxruntime.so" libonnxruntime.so
adb shell chmod 755 $D/tinyomni_bench
VARIANTS="q8 q4"; [ "$QUICK" = 1 ] && VARIANTS="q4"
for v in $VARIANTS; do for f in "$PKG"/onnx/$v/*; do push "$f" "pkg/onnx/$v/$(basename "$f")"; done; done
for f in "$PKG"/bench_data/*; do push "$f" "pkg/bench_data/$(basename "$f")"; done
for c in $(ls "$PKG/golden/inputs"); do for f in "$PKG/golden/inputs/$c"/*.npy; do push "$f" "pkg/golden/inputs/$c/$(basename "$f")"; done; done
CANDS="q4_acc4 q4r_gptq_vp vit_fp32 vit_w8 vit_w8a4 aud_w8a4 aud10_w8"; [ "$QUICK" = 1 ] && CANDS="q4_acc4"
for c in $CANDS; do for f in "$CAND/$c"/*.onnx*; do push "$f" "cand/$c/$(basename "$f")"; done; done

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
  RUN quick_decoder "" decoder --decoder $D/cand/q4_acc4/decoder.onnx --threads 4 --contexts 216 --reps 1 --warmup 1
  RUN quick_pipeline "" pipeline --models $D/pkg --variant q4 --threads 4 --reps 1 --warmup 0
else
  # 1. tasa de decode por variante y número de hilos (contexto corto)
  for c in q4_acc4 q4r_gptq_vp q4 q8; do
    g=$D/cand/$c/decoder.onnx; [ "$c" = q4 ] && g=$D/pkg/onnx/q4/decoder.onnx; [ "$c" = q8 ] && g=$D/pkg/onnx/q8/decoder.onnx
    RUN "dec_threads_$c" "" decoder --decoder $g --threads $T --contexts 216 --reps 3 --warmup 1; COOL
  done
  # 2. afinidad a núcleos rápidos y spinning (q4_acc4, 4 hilos)
  RUN dec_pin4_q4_acc4 "$(mask_top 4)" decoder --decoder $D/cand/q4_acc4/decoder.onnx --threads 4 --contexts 216 --reps 3 --warmup 1
  RUN dec_nospin_q4_acc4 "" decoder --decoder $D/cand/q4_acc4/decoder.onnx --threads 4 --contexts 216 --reps 3 --warmup 1 --spin 0
  COOL
  # 3. efecto del contexto (prefill largo) y prefill por bloques
  for c in q4_acc4 q8; do
    g=$D/cand/$c/decoder.onnx; [ "$c" = q8 ] && g=$D/pkg/onnx/q8/decoder.onnx
    RUN "dec_context_$c" "" decoder --decoder $g --threads 4 --contexts 725,1725 --reps 2 --warmup 1; COOL
  done
  RUN dec_chunk256_q4_acc4 "" decoder --decoder $D/cand/q4_acc4/decoder.onnx --threads 4 --contexts 1725 --chunk 256 --reps 2 --warmup 1
  RUN dec_chunk512_q4_acc4 "" decoder --decoder $D/cand/q4_acc4/decoder.onnx --threads 4 --contexts 1725 --chunk 512 --reps 2 --warmup 1
  COOL
  # 4. encoders
  RUN enc_q8 "" encoders --models $D/pkg --variant q8 --threads 4 --reps 3 --warmup 1
  RUN enc_q4 "" encoders --models $D/pkg --variant q4 --threads 4 --reps 3 --warmup 1
  for c in vit_fp32 vit_w8 vit_w8a4; do
    RUN "enc_$c" "" encoders --models $D/pkg --variant q8 --image $D/cand/$c/image_encoder.onnx --threads 4 --reps 3 --warmup 1
  done
  RUN enc_aud_w8a4 "" encoders --models $D/pkg --variant q8 --audio $D/cand/aud_w8a4/audio_encoder.onnx --threads 4 --reps 3 --warmup 1
  RUN enc_aud10_w8 "" encoders --models $D/pkg --variant q8 --audio $D/cand/aud10_w8/audio_encoder.onnx --threads 4 --reps 3 --warmup 1
  COOL
  # 5. paquetes completos sobre golden (paridad + TTFT por etapa) = G0 en el teléfono
  RUN pipeline_q8 "" pipeline --models $D/pkg --variant q8 --threads 4 --reps 2 --warmup 1; COOL
  RUN pipeline_q4 "" pipeline --models $D/pkg --variant q4 --threads 4 --reps 2 --warmup 1
  RUN pipeline_q4_acc4 "" pipeline --models $D/pkg --variant q4 --decoder $D/cand/q4_acc4/decoder.onnx --threads 4 --reps 2 --warmup 1
  RUN pipeline_q8enc_gptq_vp "" pipeline --models $D/pkg --variant q8 --decoder $D/cand/q4r_gptq_vp/decoder.onnx --threads 4 --reps 2 --warmup 1
fi
"$PY" -P "$ROOT/bench/summarize.py" "$OUT" > "${OUT%.jsonl}.md"
echo
echo "Listo. Resultados: $OUT"
echo "Resumen:          ${OUT%.jsonl}.md"
echo "(Los archivos quedan en $D; para borrarlos: adb shell rm -rf $D)"
