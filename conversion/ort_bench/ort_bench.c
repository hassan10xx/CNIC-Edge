// Minimal ONNX Runtime CPU benchmark for Android (onnxruntime_perf_test has no Android prebuilt).
// Built against the official onnxruntime-android AAR by build_ort_bench.sh.
//
// usage: ort_bench <model.onnx> <threads> <runs> <warmup> [input.bin output.bin]
//   Times session creation, the first run, then `runs` timed runs after `warmup` untimed ones,
//   with intra-op threads = <threads> on the CPU execution provider (graph optimisation: all).
//   Without input.bin the input is fixed pseudo-random data; with it, the raw float32 file is fed
//   as the (single) input. Every model output is requested (so no branch is skipped); with output.bin,
//   output 0 of the last run is written raw to output.bin and output k>0 to output.bin.k.
// prints one line:  init_ms= first_ms= avg_ms= min_ms= max_ms= p50_ms= p95_ms= peak_rss_mb= out_shapes=
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <time.h>

#include "onnxruntime_c_api.h"

static const OrtApi *g;

#define CHECK(expr)                                                        \
  do {                                                                     \
    OrtStatus *s_ = (expr);                                                \
    if (s_) {                                                              \
      fprintf(stderr, "ORT error: %s\n", g->GetErrorMessage(s_));          \
      exit(1);                                                             \
    }                                                                      \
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

int main(int argc, char **argv) {
  if (argc != 5 && argc != 7) {
    fprintf(stderr, "usage: %s model.onnx threads runs warmup [input.bin output.bin]\n", argv[0]);
    return 2;
  }
  const char *model = argv[1];
  int threads = atoi(argv[2]), runs = atoi(argv[3]), warmup = atoi(argv[4]);
  if (runs < 1) runs = 1;
  g = OrtGetApiBase()->GetApi(ORT_API_VERSION);

  OrtEnv *env;
  OrtSessionOptions *so;
  OrtSession *sess;
  OrtAllocator *alloc;
  CHECK(g->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "ort_bench", &env));
  CHECK(g->CreateSessionOptions(&so));
  CHECK(g->SetIntraOpNumThreads(so, threads));
  CHECK(g->SetInterOpNumThreads(so, 1));
  CHECK(g->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
  double t0 = now_ms();
  CHECK(g->CreateSession(env, model, so, &sess));
  double init_ms = now_ms() - t0;
  CHECK(g->GetAllocatorWithDefaultOptions(&alloc));

  enum { MAX_OUTPUTS = 8 };
  char *in_name, *out_name[MAX_OUTPUTS];
  size_t n_out;
  CHECK(g->SessionGetInputName(sess, 0, alloc, &in_name));
  CHECK(g->SessionGetOutputCount(sess, &n_out));
  if (n_out > MAX_OUTPUTS) { fprintf(stderr, "model has %zu outputs (max %d)\n", n_out, MAX_OUTPUTS); return 1; }
  for (size_t k = 0; k < n_out; k++) CHECK(g->SessionGetOutputName(sess, k, alloc, &out_name[k]));
  OrtTypeInfo *ti;
  const OrtTensorTypeAndShapeInfo *tsi;
  size_t ndim, n = 1;
  int64_t shape[8];
  CHECK(g->SessionGetInputTypeInfo(sess, 0, &ti));
  CHECK(g->CastTypeInfoToTensorInfo(ti, &tsi));
  CHECK(g->GetDimensionsCount(tsi, &ndim));
  if (ndim > 8) { fprintf(stderr, "input has %zu dims\n", ndim); return 1; }
  CHECK(g->GetDimensions(tsi, shape, ndim));
  for (size_t i = 0; i < ndim; i++) {
    if (shape[i] <= 0) shape[i] = 1;  // dynamic dims: run with 1
    n *= (size_t)shape[i];
  }
  g->ReleaseTypeInfo(ti);

  float *data = malloc(n * sizeof(float));
  if (argc == 7) {
    FILE *f = fopen(argv[5], "rb");
    if (!f || fread(data, sizeof(float), n, f) != n) {
      fprintf(stderr, "cannot read %zu floats from %s\n", n, argv[5]);
      return 1;
    }
    fclose(f);
  } else {
    unsigned s = 12345;  // fixed LCG so every run sees the same input
    for (size_t i = 0; i < n; i++) {
      s = s * 1103515245u + 12345u;
      data[i] = ((s >> 8) & 0xFFFF) / 16384.0f - 2.0f;  // roughly ImageNet-normalised range
    }
  }
  OrtMemoryInfo *mi;
  OrtValue *input;
  CHECK(g->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &mi));
  CHECK(g->CreateTensorWithDataAsOrtValue(mi, data, n * sizeof(float), shape, ndim,
                                          ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &input));

  const char *in_names[] = {in_name};
  OrtValue *out[MAX_OUTPUTS] = {NULL};
#define RUN_ALL()                                                                                     \
  do {                                                                                               \
    for (size_t k = 0; k < n_out; k++) { g->ReleaseValue(out[k]); out[k] = NULL; }                    \
    CHECK(g->Run(sess, NULL, in_names, (const OrtValue *const *)&input, 1, (const char *const *)out_name, \
                 n_out, out));                                                                       \
  } while (0)
  t0 = now_ms();
  RUN_ALL();
  double first_ms = now_ms() - t0;
  for (int i = 0; i < warmup; i++) RUN_ALL();
  double *t = malloc(runs * sizeof(double)), sum = 0;
  for (int i = 0; i < runs; i++) {
    t0 = now_ms();
    RUN_ALL();
    t[i] = now_ms() - t0;
    sum += t[i];
  }

  char shapes[256] = "";
  for (size_t k = 0; k < n_out; k++) {
    float *o;
    OrtTensorTypeAndShapeInfo *oi;
    size_t on, od;
    int64_t dims[8];
    CHECK(g->GetTensorMutableData(out[k], (void **)&o));
    CHECK(g->GetTensorTypeAndShape(out[k], &oi));
    CHECK(g->GetTensorShapeElementCount(oi, &on));
    CHECK(g->GetDimensionsCount(oi, &od));
    CHECK(g->GetDimensions(oi, dims, od > 8 ? 8 : od));
    g->ReleaseTensorTypeAndShapeInfo(oi);
    for (size_t d = 0; d < od && d < 8; d++)
      snprintf(shapes + strlen(shapes), sizeof shapes - strlen(shapes), "%s%lld", d ? "x" : (k ? ";" : ""),
               (long long)dims[d]);
    if (argc != 7) continue;
    char path[512];
    if (k) snprintf(path, sizeof path, "%s.%zu", argv[6], k); else snprintf(path, sizeof path, "%s", argv[6]);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(o, sizeof(float), on, f) != on) { fprintf(stderr, "cannot write %s\n", path); return 1; }
    fclose(f);
  }

  qsort(t, runs, sizeof(double), cmp_double);
  int p95 = (int)ceil(0.95 * runs) - 1;
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);  // ru_maxrss is in KB on Linux/Android
  printf("init_ms=%.2f first_ms=%.2f avg_ms=%.2f min_ms=%.2f max_ms=%.2f p50_ms=%.2f p95_ms=%.2f peak_rss_mb=%.1f "
         "out_shapes=%s\n",
         init_ms, first_ms, sum / runs, t[0], t[runs - 1], t[runs / 2], t[p95 < 0 ? 0 : p95], ru.ru_maxrss / 1024.0,
         shapes);

  for (size_t k = 0; k < n_out; k++) {
    g->ReleaseValue(out[k]);
    CHECK(g->AllocatorFree(alloc, out_name[k]));
  }
  g->ReleaseValue(input);
  g->ReleaseMemoryInfo(mi);
  CHECK(g->AllocatorFree(alloc, in_name));
  g->ReleaseSession(sess);
  g->ReleaseSessionOptions(so);
  g->ReleaseEnv(env);
  free(t);
  free(data);
  return 0;
}
