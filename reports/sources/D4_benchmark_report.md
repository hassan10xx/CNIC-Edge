# D4 — On-device benchmark report (CNIC-Edge)

CPU only, LiteRT 2.3.0 (XNNPACK), app defaults: 8 threads, forced FP16 maths, no preview throttling, 1600×1200
camera frames. Build: `CNIC-Edge-App` release APK (debug-signed, not debuggable), FFT gate after glare (DQ3).
Raw data: `conversion/bench_results/`, `conversion/dq3_report.json`, `conversion/d4_report.json`,
`conversion/parity_report_*_<phone>.json`.

| Phone | SoC | CPU | RAM | Android | Tier | Status |
|---|---|---|---|---|---|---|
| Infinix X6853 | MediaTek MT6789 (Helio G99) | 2× A76 2.2 GHz + 6× A55 2.0 GHz | 8 GB | 16 | mid-range | **reference phone, all measurements, 2026-11-28 (final build)** |
| Infinix NOTE 11 (X663) | Helio G88 | 2× A75 + 6× A55 | 4 GB | 12 | mid-range | supplementary: per-model timing + model parity only (Oct 2026, same model files) |

**Deviation from the proposal:** D4 planned three to four handsets across low-end, mid-range and high-end tiers. The
final build was measured on one mid-range reference phone (decision 2026-11-28: both available phones are mid-tier,
so a second full run adds little). Cross-tier behaviour is therefore not measured; the NOTE 11 column in §2 is the
only second data point.

## 1. Size (NFR2)

| | Size | Target |
|---|---|---|
| FP16 model bundle (4 `.tflite`, shipped) | 22.5 MB | ≤ 23 MB ✓ |
| FP32 model bundle (reference) | 43.3 MB | ≤ 45 MB ✓ |
| Release APK | 60.5 MiB (63.4 MB) with the redesigned Compose UI, 64-bit only (58.2 MiB with the test UI the timings below were measured on; OpenCV native lib ~23.5 MB + models). The released v1.0 APK adds the 32-bit ARM libraries: 84.0 MB | — |

## 2. Per-model latency, CPU (DQ1) — Infinix X6853

p50 ms over 50 runs after 5 warm-up runs (p95 in brackets); FP16 files; screen awake for every run.

| Stage | LiteRT forced FP16, 8 thr | LiteRT forced FP16, 4 thr | LiteRT default FP32 maths, 8 thr | ONNX Runtime, best config | NOTE 11 LiteRT forced FP16, 8 thr |
|---|---|---|---|---|---|
| Glare (SegFormer-B0, 512) | **213** (228) | 254 (260) | 477 | 534 (FP32, 4 thr) | 291 (324) |
| Stage 0 (YOLO26n-seg, 640) | **79** (93) | 98 (104) | 136 | 225 (FP32, 8 thr) | 102 |
| Stage 1 (YOLO11n, 640) | **59** (65) | 74 (90) | 102 | 160 (FP32, 8 thr) | 77 |
| Orientation (YOLO11n-cls, 224) | **4.2** (5.9) | 5.5 (5.5) | 5.8 | 14.3 (FP32, 4 thr) | 5.6 |

DQ1: LiteRT with forced FP16 is fastest for every stage on both phones (2.5–3.5× ONNX Runtime). ONNX Runtime at
8 threads is again unstable (glare FP16 max 1.88 s). FP16 and FP32 files run at the same speed under forced FP16,
so the smaller FP16 files ship. Cold start: first inference 1.3–2.4× the steady p50 (glare 286 ms, Stage 0 118 ms).

## 3. App, live guidance phase (NFR1 guidance) — Infinix X6853

| Run | Frames | Evaluated fps | CPU cores busy | Live loop p50 / p95 | Stage 0 in app p50 / p95 |
|---|---|---|---|---|---|
| No card, fixed scene, 60 s | 447 | 7.3 | 5.8 | 134 / 147 ms | 111 / 123 ms |
| No card, 10 min, unplugged | 3862 | 6.5 | — | 148 / 179 ms | 122 / 152 ms |
| Card hand-held, 90 s | 212 | 2.4* | 2.5 | 218 / 432 ms | 180 / 275 ms |

\* includes time on the capture result screens (evaluation pauses there).

Card run: rejections NO_CARD 51 %, TOO_FAR 24 %, CUT_OFF 18 %, PASS 2.4 %, BACK_FACE 1.9 %, BLUR 1.9 %, GLARE 0.5 %;
glare model reached on 2.8 % of frames → **1.03 model calls per frame** (DQ3). Live-loop cost on glare frames:
glare inference p50 492 ms. Stage 0 inside the app is ~40 % slower than standalone (111 vs 79 ms): the camera
pipeline competes for the CPU.

## 4. App, capture phase (NFR1 final verification ≤ 500 ms) — Infinix X6853

5 captures (1 PASS, 4 NON_CNIC): p50 **251 ms**, values 166 / 184 / 251 / 563 / 591 ms. The 591 ms one is the
first capture after start (first use of the orientation and Stage 1 models, cold start); 563 ms followed an
829 ms glare frame. 3 of 5 within 500 ms; steady-state captures 166–251 ms. Orientation 25 ms, Stage 1 165 ms (p50).

**Fix added after these runs: model warm-up at app start.** One throwaway pass of all four models and the gate /
capture image steps on a grey image, before the first live frame. It costs **~1.0 s at start-up** (3 launches:
960–1024 ms; 2.0 s on the first launch after install), while the camera preview is already showing. Check in photo
mode (10 test photos): the first capture-phase run is now at steady speed — orientation 22 ms, finalize 34 ms,
Stage 1 62 ms — vs finalize 276–357 ms and Stage 1 214–360 ms on the first live captures without warm-up; parity
still 9/10. Not re-measured live with a card; the contention case (the 563 ms capture) is not addressed by it.

## 5. NFR1 restated (decision 2026-11-28)

The 100 ms live target is not reachable with the current Stage 0 on these CPUs (Stage 0 alone is 79 ms standalone,
111–122 ms in the app). The target is restated as measured on the final build: **Stage 0 p95 ≤ n ms** and **whole
live loop p95 ≤ n + k ms**, with n = the highest Stage 0 p95 measured on the final build on the reference phone
(Infinix X6853):

**NFR1 (restated): Stage 0 p95 ≤ 275 ms; live guidance loop p95 ≤ 432 ms (n = 275, k = 157); final verification
≤ 500 ms unchanged.** The first two are met by construction (they are the worst run). Final verification is only
partly met: p50 251 ms, but 2 of 5 captures exceeded 500 ms (591 ms cold first capture, 563 ms after a slow glare
frame; §4). The warm-up added since removes the cold-start case (§4); the contention case remains.

| | Sustained preview (10 min) | Worst run (card, hand-held, glare frames) — sets n, k |
|---|---|---|
| Stage 0 p95 | 152 ms | **275 ms** |
| Live loop p95 | 179 ms (k = 27) | **432 ms** (k = 157) |

## 6. Memory (NFR3 ≤ 400 MB during sustained preview)

| Run | Peak RSS | PSS |
|---|---|---|
| No card, 60 s | 397 MB | 179 MB |
| No card, 10 min | 394 MB ✓ | — |
| Card with 5 captures | 494 MB | 339 MB |

In these runs the glare, orientation and field models took their working memory only on first use, so a no-card
preview stayed under 400 MB and the first capture pushed it past. RSS counts shared libraries and memory-mapped model
files; PSS is the app's own share.

**Correction after the warm-up and the UI redesign (2026-11-29).** The warm-up loads all four models' working memory
at start, so every session now sits where the card run ended:

| Run (final build, redesigned UI) | RSS | Peak RSS | PSS |
|---|---|---|---|
| Home screen, camera closed | 475 MB | — | 350 MB |
| No card, 60 s | 489 MB | 586 MB | 360 MB |

283 MB of it is native heap = the four models under XNNPACK (standalone: glare 141 + Stage 0 74 + Stage 1 61 +
orientation 22 MB); graphics are 7 MB and the Compose UI adds about 10-17 MB. **NFR3 (peak resident memory <= 400 MB)
is not met**: steady ~480 MB RSS, 586 MB peak during model load. The 394 MB above understated a real session. Live
latency is unchanged by the new UI (60 s no card: live 133 / 153 ms, Stage 0 110 / 120 ms, 7.3 fps).

## 7. Sustained operation and energy (NFR5) — X6853, 10 min, unplugged

| Minute | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|
| fps | 6.77 | 6.57 | 6.48 | 6.53 | 6.48 | 6.43 | 6.52 | 6.58 | 6.55 |
| battery °C | 29.2 | 29.8 | 30.3 | 30.9 | 31.5 | 32.2 | 32.5 | 32.8 | 33.3 |

- **NFR5: last / first minute frame rate = 0.97** (target ≥ 0.70 ✓). Big cores held 2.0–2.1 GHz: no thermal throttling.
- Power (battery current × voltage, 1 Hz): idle home screen 1.09 W, app 4.13 W → **net 3.04 W, 465 mJ per evaluated
  frame** (632 mJ including idle). Battery 88 → 84 % in 10 min (~24 % per hour).
- Limits: coarse battery-gauge sampling; screen brightness on auto; the idle baseline keeps the screen on with an
  injected key every ~10 s.

## 8. Accuracy on the device (NFR4) — X6853

- App vs Python reference (10 test photos, whole pipeline): **9/10 same gate verdict, final status and missing
  fields**; corners within 2.3–7.0 px. The one difference is the photocopy `copy0` (glare 0.0855 vs 0.0781 at the
  0.08 threshold; FAIL either way). Same result as the NOTE 11.
- Per model vs PyTorch / FP32 (forced FP16): glare 0 verdict flips (real-photo coverage shift ≤ 0.0019, mask IoU
  ≥ 0.976); Stage 0 and orientation 0 flips; Stage 1 one threshold-edge flip on a photocopy (`CNIC-HHMI`
  0.3991 → 0.4075 at 0.40). Static INT8 glare flips 2 real photos, dynamic INT8 only the synthetic black frame —
  identical to the NOTE 11, confirming the FP16 decision.
