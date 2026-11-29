#!/usr/bin/env bash
# Build litert_bench (ARM64 Android, API 26 = Android 8.0, the proposal's minimum platform) against
# the official LiteRT Android library.
#
# needs: the Android NDK ($ANDROID_NDK_HOME, else the newest under Android Studio's default SDK dir);
#        conversion/tools_litert_lib/libLiteRt.so, unzipped (jni/arm64-v8a/) from
#        https://dl.google.com/android/maven2/com/google/ai/edge/litert/litert/2.3.0/litert-2.3.0.aar
#        and include/ = litert/c headers from github.com/google-ai-edge/LiteRT at tag v2.3.0 (same version!)
# usage (repo root): bash conversion/litert_bench/build_litert_bench.sh
# output: conversion/tools_litert_lib/litert_bench (push it with libLiteRt.so; run with LD_LIBRARY_PATH)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
LIB="$HERE/../tools_litert_lib"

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
  -I "$HERE/include" "$HERE/litert_bench.c" -L "$LIB" -lLiteRt -lm -o "$LIB/litert_bench"

if "$BIN/llvm-readelf" -d "$LIB/libLiteRt.so" | grep -q 'libc++_shared.so'; then
  cp "$NDK/toolchains/llvm/prebuilt/$host/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$LIB/"
fi
echo "built $LIB/litert_bench with $(basename "$NDK"); needs: $("$BIN/llvm-readelf" -d "$LIB/litert_bench" | grep NEEDED | grep -o '\[.*\]' | tr '\n' ' ')"
