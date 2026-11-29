#!/usr/bin/env bash
# Time every exported model (glare and the YOLO stages) on an Android phone's CPU over ADB (proposal §6.5).
# Benchmarks every conversion/models/*.tflite and *.onnx it finds; MODELS='glob' picks a subset.
#
# Tools (this script downloads nothing); a runtime whose tool is missing is skipped:
#   litert       conversion/tools_litert_lib/{litert_bench, libLiteRt.so}: LiteRT 2.3.0, the runtime an app
#                ships. Each .tflite runs twice: default XNNPACK maths and forced FP16 maths (the app's CPU
#                option). Build: conversion/litert_bench/build_litert_bench.sh (its header lists the downloads).
#   onnxruntime  conversion/tools_ort/{ort_bench, jni/arm64-v8a/libonnxruntime.so}: ONNX Runtime 1.31.0, CPU EP.
#                Build: conversion/ort_bench/build_ort_bench.sh.
#   (profile)    conversion/tools_litert2/benchmark_model, optional: one per-operator profile per .tflite
#                https://storage.googleapis.com/litert/binaries/latest/android_arm64/benchmark_model
#
# Phone: USB debugging on, screen awake, and Developer options -> Stay awake on. A sleeping screen lets
# Android throttle the benchmark mid-run, so the script refuses to start without it and records the
# screen state after every run (summary.csv `screen` column).
#
# usage (repo root, Git Bash / Linux / macOS):
#   bash conversion/bench_glare_android.sh            # threads 4 8
#   bash conversion/bench_glare_android.sh 1 2 4 8    # custom thread counts
#   MODELS='stage1_*' bash conversion/bench_glare_android.sh   # only matching models
# env: ADB=<adb path>  SERIAL=<device serial>  MODELS=*  RUNS=50  WARMUP=5  COOLDOWN=15 (s between runs)
# output: conversion/bench_results/<device>_<time>/summary.csv + one raw log per run
set -euo pipefail
export MSYS_NO_PATHCONV=1   # stop Git Bash rewriting /data/local/tmp into a Windows path

HERE="$(cd "$(dirname "$0")" && pwd)"
THREADS=("${@:-4 8}"); THREADS=(${THREADS[*]})
RUNS="${RUNS:-50}"; WARMUP="${WARMUP:-5}"; COOLDOWN="${COOLDOWN:-15}"
REMOTE=/data/local/tmp/cnic_bench

ADB="${ADB:-$(command -v adb || true)}"
if [[ -z "$ADB" && -n "${LOCALAPPDATA:-}" ]]; then  # Android Studio's default on Windows
  ADB="$(cygpath -u "$LOCALAPPDATA" 2>/dev/null || echo "$LOCALAPPDATA")/Android/Sdk/platform-tools/adb.exe"
fi
[[ -x "$ADB" ]] || { echo "adb not found: install Android platform-tools or set ADB=/path/to/adb"; exit 1; }
adb() { "$ADB" ${SERIAL:+-s "$SERIAL"} "$@"; }
sh_() { adb shell "$@" | tr -d '\r'; }
screen() { sh_ "dumpsys power | grep -o 'mWakefulness=[A-Za-z]*'" | cut -d= -f2; }

[[ "$(adb get-state 2>/dev/null | tr -d '\r')" == "device" ]] || {
  echo "no authorised device: enable USB debugging, accept the prompt, check 'adb devices'"; exit 1; }
[[ "$(screen)" == "Awake" && "$(sh_ "dumpsys power | grep -o 'mStayOn=[a-z]*'")" == "mStayOn=true" ]] || {
  echo "turn on Developer options -> Stay awake and wake the screen: a sleeping screen throttles the benchmark"; exit 1; }

shopt -s nullglob
tflites=("$HERE"/models/${MODELS:-*}.tflite); onnxs=("$HERE"/models/${MODELS:-*}.onnx)
LRT="$HERE/tools_litert_lib"; ORT="$HERE/tools_ort"; PROF="$HERE/tools_litert2/benchmark_model"
has_lrt=0; [[ -f "$LRT/litert_bench" && -f "$LRT/libLiteRt.so" ]] && has_lrt=1
has_ort=0; [[ -f "$ORT/ort_bench" && -f "$ORT/jni/arm64-v8a/libonnxruntime.so" ]] && has_ort=1
(( has_lrt || has_ort )) || { echo "no benchmark tools built -- see the header of this script"; exit 1; }

# interleaved run order: forced/default alternate; reversed at every other thread count (see loop)
configs=()
(( has_lrt )) && for p in "${tflites[@]}"; do configs+=("$(basename "$p")|litert|forced_fp16" "$(basename "$p")|litert|default"); done
(( has_ort )) && for p in "${onnxs[@]}"; do configs+=("$(basename "$p")|onnxruntime|default"); done
(( ${#configs[@]} )) || { echo "no models for the available tools in $HERE/models -- run the export first"; exit 1; }

device="$(sh_ getprop ro.product.model | tr ' /' '__')"
out="$HERE/bench_results/${device}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$out"
thermal() { sh_ "dumpsys thermalservice | grep -o 'Thermal Status: [0-9]*'" | grep -o '[0-9]*$' || true; }
{
  for p in ro.product.manufacturer ro.product.model ro.soc.manufacturer ro.soc.model \
           ro.board.platform ro.build.version.release ro.build.version.sdk ro.product.cpu.abi; do
    echo "$p=$(sh_ getprop $p)"
  done
  echo "cpu_cores=$(sh_ 'ls -d /sys/devices/system/cpu/cpu[0-9]* | wc -l')"
  echo "ram_kb=$(sh_ "grep MemTotal /proc/meminfo" | awk '{print $2}')"
  echo "battery_level=$(sh_ "dumpsys battery | grep level" | awk '{print $2}')"
  echo "thermal_status_start=$(thermal)"
  echo "runs=$RUNS warmup=$WARMUP cooldown_s=$COOLDOWN threads=${THREADS[*]}"
} > "$out/device.txt"
cat "$out/device.txt"

echo "pushing models and tools to $REMOTE ..."
sh_ "mkdir -p $REMOTE"
winpath() { cygpath -w "$1" 2>/dev/null || echo "$1"; }  # adb.exe needs Windows paths since MSYS_NO_PATHCONV is on
push=("${tflites[@]}" "${onnxs[@]}")
(( has_lrt )) && push+=("$LRT/litert_bench" "$LRT/libLiteRt.so")
(( has_ort )) && push+=("$ORT/ort_bench" "$ORT"/jni/arm64-v8a/*.so)
[[ -f "$PROF" ]] && push+=("$PROF")
for f in "${push[@]}"; do adb push "$(winpath "$f")" "$REMOTE/" >/dev/null; done
sh_ "chmod +x $REMOTE/litert_bench $REMOTE/ort_bench $REMOTE/benchmark_model 2>/dev/null; true"

csv="$out/summary.csv"
echo "model,runtime,variant,threads,avg_ms,min_ms,max_ms,p50_ms,p95_ms,init_ms,first_ms,peak_rss_mb,xnn_flags,screen" > "$csv"
asleep=0
bench() {  # model runtime variant threads -- both tools print one "key=value ..." line
  local m=$1 rt=$2 v=$3 t=$4 cmd
  case "$rt" in
    litert) cmd="./litert_bench $m $t $RUNS $WARMUP $([[ $v == forced_fp16 ]] && echo 1 || echo 0)" ;;
    onnxruntime) cmd="./ort_bench $m $t $RUNS $WARMUP" ;;
  esac
  local log="$out/${m%.*}_${rt}_${v}_t$t.log"
  sh_ "cd $REMOTE && LD_LIBRARY_PATH=$REMOTE $cmd" > "$log" 2>&1 || true
  local line s; line=$(grep 'p50_ms=' "$log" | tail -1 || true)   # empty if the run failed; row stays blank
  get() { echo "$line" | tr ' ' '\n' | grep "^$1=" | cut -d= -f2 || true; }
  s=$(screen); [[ "$s" == "Awake" ]] || { asleep=1; echo "  WARNING: screen was $s after this run -- treat it as throttled"; }
  echo "$m,$rt,$v,$t,$(get avg_ms),$(get min_ms),$(get max_ms),$(get p50_ms),$(get p95_ms),$(get init_ms),$(get first_ms),$(get peak_rss_mb),$(get xnn_flags),$s" >> "$csv"
}

for k in "${!THREADS[@]}"; do
  t=${THREADS[$k]}; order=("${configs[@]}")
  (( k % 2 )) && for (( i=${#configs[@]}-1, j=0; i>=0; i--, j++ )); do order[$j]=${configs[$i]}; done
  for c in "${order[@]}"; do
    IFS='|' read -r m rt v <<< "$c"
    echo "$rt  $m  $v  threads=$t"; bench "$m" "$rt" "$v" "$t"; sleep "$COOLDOWN"
  done
done

# one per-operator profile per .tflite (default maths, highest thread count), to find the dominant ops
if [[ -f "$PROF" ]]; then
  t="${THREADS[${#THREADS[@]}-1]}"
  for p in "${tflites[@]}"; do
    m=$(basename "$p")
    sh_ "$REMOTE/benchmark_model --graph=$REMOTE/$m --num_threads=$t --num_runs=10 --use_profiler=true" \
      > "$out/${m%.*}_litert_profile_t$t.log" 2>&1 || true
  done
fi

echo "thermal_status_end=$(thermal)" >> "$out/device.txt"
sh_ "rm -rf $REMOTE"
echo; column -s, -t < "$csv" 2>/dev/null || cat "$csv"
echo "results: $out"
(( asleep )) && echo "WARNING: the screen slept during some runs (see the screen column); re-run those with Stay awake on."
exit 0
