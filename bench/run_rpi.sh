#!/usr/bin/env bash
# run_rpi.sh · la misma ronda de medición que run_android.sh, pero en una Raspberry Pi 5 (o cualquier Linux ARM64)
# con Python + onnxruntime 1.32.0 (rueda aarch64 de PyPI; mismos kernels MLAS que Android).
#
# En la PC:   bash bench/run_rpi.sh --pack            → crea work/rpi_bundle.tar (≈ 3.7 GB)
#             scp work/rpi_bundle.tar pi@<ip>:~/
# En la RPi:  tar xf rpi_bundle.tar && cd tinyomni_bench && bash bench/run_rpi.sh
#             (al final: copiar de vuelta mediciones/*.jsonl a bitacora/mediciones/ en la PC)
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)

if [ "${1:-}" = "--pack" ]; then
  T=$HERE/work/rpi_stage/tinyomni_bench; rm -rf "$HERE/work/rpi_stage"; mkdir -p "$T/bench" "$T/cand"
  cp "$HERE"/bench/{bench.py,summarize.py,run_rpi.sh} "$T/bench/"
  cp -r "$HERE/work/bench_pkg" "$T/pkg"
  for c in q4_acc4 q4r_gptq_vp vit_fp32 vit_w8 vit_w8a4 aud_w8a4 aud10_w8; do cp -r "$HERE/work/cand/$c" "$T/cand/"; done
  tar -C "$HERE/work/rpi_stage" -cf "$HERE/work/rpi_bundle.tar" tinyomni_bench
  rm -rf "$HERE/work/rpi_stage"
  ls -la "$HERE/work/rpi_bundle.tar"; exit 0
fi

PY=${PY:-$HOME/tinyomni-venv/bin/python}
if [ ! -x "$PY" ]; then
  python3 -m venv "$HOME/tinyomni-venv" && "$HOME/tinyomni-venv/bin/pip" install -q "onnxruntime==1.32.0" numpy
fi
"$PY" -c "import onnxruntime, platform; assert onnxruntime.__version__=='1.32.0', onnxruntime.__version__; print('ORT', onnxruntime.__version__, platform.machine())"
OUT=$HERE/mediciones/rondaA_rpi5_$(date +%Y%m%d_%H%M).jsonl; mkdir -p "$(dirname "$OUT")"
B="$PY $HERE/bench/bench.py"; P=$HERE/pkg; C=$HERE/cand
cool() { echo "  (enfriando 45 s)"; sleep 45; }
temp() { echo "{\"mode\":\"thermal\",\"tag\":\"$1\",\"soc_temp_c\":$(awk '{print $1/1000}' /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo null)}" >> "$OUT"; }

for c in q4_acc4 q4r_gptq_vp q4 q8; do
  g=$C/$c/decoder.onnx; [ "$c" = q4 ] && g=$P/onnx/q4/decoder.onnx; [ "$c" = q8 ] && g=$P/onnx/q8/decoder.onnx
  temp dec_threads_$c; $B decoder --graph $g --threads 1,2,4 --contexts 216 --reps 3 --warmup 1 --tag dec_threads_$c --out "$OUT"; cool
done
temp dec_nospin; $B decoder --graph $C/q4_acc4/decoder.onnx --threads 4 --contexts 216 --reps 3 --warmup 1 --spin off --tag dec_nospin_q4_acc4 --out "$OUT"
for c in q4_acc4 q8; do
  g=$C/$c/decoder.onnx; [ "$c" = q8 ] && g=$P/onnx/q8/decoder.onnx
  temp dec_context_$c; $B decoder --graph $g --threads 4 --contexts 725,1725 --reps 2 --warmup 1 --tag dec_context_$c --out "$OUT"; cool
done
for k in 256 512; do
  $B decoder --graph $C/q4_acc4/decoder.onnx --threads 4 --contexts 1725 --prefill-chunk $k --reps 2 --warmup 1 --tag dec_chunk${k}_q4_acc4 --out "$OUT"
done
cool
$B encoders --models $P --variant q8 --threads 4 --reps 3 --warmup 1 --tag enc_q8 --out "$OUT"
$B encoders --models $P --variant q4 --threads 4 --reps 3 --warmup 1 --tag enc_q4 --out "$OUT"
for c in vit_fp32 vit_w8 vit_w8a4; do
  $B encoders --models $P --variant q8 --graph $C/$c/image_encoder.onnx --threads 4 --reps 3 --warmup 1 --tag enc_$c --out "$OUT"
done
$B encoders --models $P --variant q8 --graph $C/aud_w8a4/audio_encoder.onnx --threads 4 --reps 3 --warmup 1 --tag enc_aud_w8a4 --out "$OUT"
$B encoders --models $P --variant q8 --graph $C/aud10_w8/audio_encoder.onnx --threads 4 --reps 3 --warmup 1 --tag enc_aud10_w8 --out "$OUT"
cool
temp pipeline_q8; $B pipeline --models $P --variant q8 --threads 4 --reps 2 --warmup 1 --tag pipeline_q8 --out "$OUT"; cool
temp pipeline_q4; $B pipeline --models $P --variant q4 --threads 4 --reps 2 --warmup 1 --tag pipeline_q4 --out "$OUT"
"$PY" "$HERE/bench/summarize.py" "$OUT" > "${OUT%.jsonl}.md"
echo "Listo: $OUT y ${OUT%.jsonl}.md (cópialos a bitacora/mediciones/ en la PC)"
