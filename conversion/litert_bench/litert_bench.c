// Minimal LiteRT 2.x CPU benchmark for Android that can force XNNPACK FP16 arithmetic -- which the
// prebuilt LiteRT 2.x benchmark_model can't, while the older prebuilt can't load FP16-weight files.
// Uses the same CompiledModel C API and CPU options an app would; built by build_litert_bench.sh
// against the official LiteRT 2.3.0 AAR (libLiteRt.so) and the matching v2.3.0 headers.
//
// usage: litert_bench <model.tflite> <threads> <runs> <warmup> <fp16:0|1> [input.bin output.bin]
//   fp16=0 keeps XNNPACK's default flags; fp16=1 adds TFLITE_XNNPACK_DELEGATE_FLAG_FORCE_FP16.
//   Without input.bin the input is fixed pseudo-random data; with it, the raw float32 file is fed
//   as the (single) input. Every model output is computed; with output.bin, output 0 of the last run
//   is written raw to output.bin and output k>0 to output.bin.k.
// prints one line:  xnn_flags= fully_accelerated= init_ms= first_ms= avg_ms= min_ms= max_ms=
//                   p50_ms= p95_ms= peak_rss_mb= out_shapes=  (e.g. 1x300x38;1x32x160x160)
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"

// From tflite/delegates/xnnpack/xnnpack_delegate.h at LiteRT v2.3.0 (copied, not included, to avoid
// pulling in TFLite's header tree). Must match the library's layout exactly; only `flags` is read.
#define XNN_FLAG_FORCE_FP16 0x00000004
typedef struct {
  int32_t num_threads;
  uint32_t runtime_flags;
  uint32_t flags;
  struct TfLiteXNNPackDelegateWeightsCache *weights_cache;
  bool handle_variable_ops;
  const char *weight_cache_file_path;
  int weight_cache_file_descriptor;
  void *weight_cache_provider;
  bool weight_cache_lock_memory;
} XnnOptions;
XnnOptions TfLiteXNNPackDelegateOptionsDefault(void);  // exported by libLiteRt.so

#define CHECK(expr)                                                                  \
  do {                                                                               \
    LiteRtStatus s_ = (expr);                                                        \
    if (s_ != kLiteRtStatusOk) {                                                     \
      fprintf(stderr, "%s failed: %s\n", #expr, LiteRtGetStatusString(s_));          \
      exit(1);                                                                       \
    }                                                                                \
  } while (0)

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

#define MAX_OUTPUTS 8

static LiteRtTensorBuffer make_buffer(LiteRtEnvironment env, LiteRtCompiledModel cm, LiteRtSignature sig,
                                      bool input, LiteRtParamIndex index, LiteRtRankedTensorType *type) {
  LiteRtTensor tensor;
  LiteRtTensorBufferRequirements req;
  LiteRtTensorBuffer buf;
  if (input) {
    CHECK(LiteRtGetSignatureInputTensorByIndex(sig, index, &tensor));
    CHECK(LiteRtGetCompiledModelInputBufferRequirements(cm, 0, index, &req));
  } else {
    CHECK(LiteRtGetSignatureOutputTensorByIndex(sig, index, &tensor));
    CHECK(LiteRtGetCompiledModelOutputBufferRequirements(cm, 0, index, &req));
  }
  CHECK(LiteRtGetRankedTensorType(tensor, type));
  CHECK(LiteRtCreateManagedTensorBufferFromRequirements(env, type, req, &buf));
  return buf;
}

int main(int argc, char **argv) {
  if (argc != 6 && argc != 8) {
    fprintf(stderr, "usage: %s model.tflite threads runs warmup fp16(0|1) [input.bin output.bin]\n", argv[0]);
    return 2;
  }
  int threads = atoi(argv[2]), runs = atoi(argv[3]), warmup = atoi(argv[4]), fp16 = atoi(argv[5]);
  if (runs < 1) runs = 1;

  LiteRtEnvironment env;
  LiteRtModel model;
  LiteRtOptions opts;
  LiteRtOpaqueOptions cpu;
  LiteRtCompiledModel cm;
  CHECK(LiteRtCreateEnvironment(0, NULL, &env));
  CHECK(LiteRtCreateModelFromFile(env, argv[1], &model));
  CHECK(LiteRtCreateOptions(&opts));
  CHECK(LiteRtSetOptionsHardwareAccelerators(opts, kLiteRtHwAcceleratorCpu));

  // CPU options travel as a TOML string under the "xnnpack" identifier, exactly as
  // LrtGetOpaqueCpuOptionsData (litert/c/options/litert_cpu_options.cc) builds them.
  // Setting `flags` replaces XNNPACK's defaults, so start from the library's own defaults.
  uint32_t flags = TfLiteXNNPackDelegateOptionsDefault().flags;
  char toml[128];
  if (fp16) {
    flags |= XNN_FLAG_FORCE_FP16;
    snprintf(toml, sizeof toml, "num_threads = %d\nflags = %u\n", threads, flags);
  } else {
    snprintf(toml, sizeof toml, "num_threads = %d\n", threads);
  }
  CHECK(LiteRtCreateOpaqueOptions("xnnpack", strdup(toml), free, &cpu));
  CHECK(LiteRtAddOpaqueOptions(opts, cpu));

  double t0 = now_ms();
  CHECK(LiteRtCreateCompiledModel(env, model, opts, &cm));
  double init_ms = now_ms() - t0;
  bool fully = false;
  CHECK(LiteRtCompiledModelIsFullyAccelerated(cm, &fully));

  LiteRtSignature sig;
  LiteRtParamIndex n_out;
  LiteRtRankedTensorType in_type, out_type[MAX_OUTPUTS];
  LiteRtTensorBuffer out[MAX_OUTPUTS];
  CHECK(LiteRtGetModelSignature(model, 0, &sig));
  CHECK(LiteRtGetNumSignatureOutputs(sig, &n_out));
  if (n_out > MAX_OUTPUTS) { fprintf(stderr, "model has %zu outputs (max %d)\n", n_out, MAX_OUTPUTS); return 1; }
  LiteRtTensorBuffer in = make_buffer(env, cm, sig, true, 0, &in_type);
  for (LiteRtParamIndex k = 0; k < n_out; k++) out[k] = make_buffer(env, cm, sig, false, k, &out_type[k]);

  size_t in_size;
  float *p;
  CHECK(LiteRtGetTensorBufferSize(in, &in_size));
  size_t n = in_size / sizeof(float);
  CHECK(LiteRtLockTensorBuffer(in, (void **)&p, kLiteRtTensorBufferLockModeWrite));
  if (argc == 8) {
    FILE *f = fopen(argv[6], "rb");
    if (!f || fread(p, sizeof(float), n, f) != n) {
      fprintf(stderr, "cannot read %zu floats from %s\n", n, argv[6]);
      return 1;
    }
    fclose(f);
  } else {
    unsigned s = 12345;  // fixed LCG so every run sees the same input
    for (size_t i = 0; i < n; i++) {
      s = s * 1103515245u + 12345u;
      p[i] = ((s >> 8) & 0xFFFF) / 16384.0f - 2.0f;  // roughly ImageNet-normalised range
    }
  }
  CHECK(LiteRtUnlockTensorBuffer(in));

  t0 = now_ms();
  CHECK(LiteRtRunCompiledModel(cm, 0, 1, &in, n_out, out));
  double first_ms = now_ms() - t0;
  for (int i = 0; i < warmup; i++) CHECK(LiteRtRunCompiledModel(cm, 0, 1, &in, n_out, out));
  double *t = malloc(runs * sizeof(double)), sum = 0;
  for (int i = 0; i < runs; i++) {
    t0 = now_ms();
    CHECK(LiteRtRunCompiledModel(cm, 0, 1, &in, n_out, out));
    t[i] = now_ms() - t0;
    sum += t[i];
  }

  char shapes[256] = "";
  for (LiteRtParamIndex k = 0; k < n_out; k++) {
    for (unsigned d = 0; d < out_type[k].layout.rank; d++)
      snprintf(shapes + strlen(shapes), sizeof shapes - strlen(shapes), "%s%d", d ? "x" : (k ? ";" : ""),
               out_type[k].layout.dimensions[d]);
    if (argc != 8) continue;
    char path[512];
    if (k) snprintf(path, sizeof path, "%s.%zu", argv[7], k); else snprintf(path, sizeof path, "%s", argv[7]);
    size_t out_size;
    CHECK(LiteRtGetTensorBufferSize(out[k], &out_size));
    CHECK(LiteRtLockTensorBuffer(out[k], (void **)&p, kLiteRtTensorBufferLockModeRead));
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, out_size, f) != out_size) { fprintf(stderr, "cannot write %s\n", path); return 1; }
    fclose(f);
    CHECK(LiteRtUnlockTensorBuffer(out[k]));
  }

  qsort(t, runs, sizeof(double), cmp_double);
  int p95 = (int)ceil(0.95 * runs) - 1;
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);  // ru_maxrss is in KB on Linux/Android
  printf("xnn_flags=0x%x fully_accelerated=%d init_ms=%.2f first_ms=%.2f avg_ms=%.2f min_ms=%.2f max_ms=%.2f "
         "p50_ms=%.2f p95_ms=%.2f peak_rss_mb=%.1f out_shapes=%s\n",
         fp16 ? flags : TfLiteXNNPackDelegateOptionsDefault().flags, fully, init_ms, first_ms, sum / runs, t[0],
         t[runs - 1], t[runs / 2], t[p95 < 0 ? 0 : p95], ru.ru_maxrss / 1024.0, shapes);

  LiteRtDestroyTensorBuffer(in);
  for (LiteRtParamIndex k = 0; k < n_out; k++) LiteRtDestroyTensorBuffer(out[k]);
  LiteRtDestroyCompiledModel(cm);
  LiteRtDestroyOptions(opts);  // owns the opaque CPU options
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env);
  free(t);
  return 0;
}
