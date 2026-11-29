#!/usr/bin/env bash
# Build ort_bench (ARM64 Android, API 26 = Android 8.0, the proposal's minimum platform) against
# the official ONNX Runtime Android library.
#
# needs: the Android NDK ($ANDROID_NDK_HOME, else the newest under Android Studio's default SDK dir),
#        and conversion/tools_ort/{headers/, jni/arm64-v8a/libonnxruntime.so} unzipped from
#        https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/<ver>/onnxruntime-android-<ver>.aar
# usage (repo root): bash conversion/ort_bench/build_ort_bench.sh
# output: conversion/tools_ort/ort_bench (push it with jni/arm64-v8a/*.so; run with LD_LIBRARY_PATH)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ORT="$HERE/../tools_ort"
LIB="$ORT/jni/arm64-v8a"

NDK="${ANDROID_NDK_HOME:-}"
if [[ -z "$NDK" ]]; then
  for sdk in "$(cygpath -u "${LOCALAPPDATA:-}" 2>/dev/null)/Android/Sdk" "$HOME/Android/Sdk" "$HOME/Library/Android/sdk"; do
    NDK="$(ls -d "$sdk"/ndk/*/ 2>/dev/null | sort -V | tail -1 || true)"; [[ -n "$NDK" ]] && break
  done
fi
[[ -d "$NDK" ]] || { echo "Android NDK not found: install it or set ANDROID_NDK_HOME"; exit 1; }
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) host=windows-x86_64;; Darwin) host=darwin-x86_64;; *) host=linux-x86_64;; esac
BIN="$NDK/toolchains/llvm/prebuilt/$host/bin"

"$BIN/clang" --target=aarch64-linux-android26 -O2 -std=c11 -Wall \
  -I "$ORT/headers" "$HERE/ort_bench.c" -L "$LIB" -lonnxruntime -lm -o "$ORT/ort_bench"

# libonnxruntime.so may need the NDK's shared C++ runtime on the phone; ship it alongside if so
if "$BIN/llvm-readelf" -d "$LIB/libonnxruntime.so" | grep -q 'libc++_shared.so'; then
  cp "$NDK/toolchains/llvm/prebuilt/$host/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$LIB/"
fi
echo "built $ORT/ort_bench with $(basename "$NDK"); needs: $("$BIN/llvm-readelf" -d "$ORT/ort_bench" | grep NEEDED | grep -o '\[.*\]' | tr '\n' ' ')"
