# D5 Test report — CNIC-Edge

Date: 2026-11-29. App: release build (debug-signed, not minified), Jetpack Compose UI, LiteRT 2.3.0 FP16 models.
Reference phone: Infinix X6853 (Helio G99, Android 16), the D4 reference handset.
Thresholds: the notebook's (`Config.kt`) unless a row says "gallery photo check" (size gate 0.12 instead of 0.35).

## 0. Scope

| Item (proposal D5 / §4.2) | Status |
|---|---|
| Unit tests for the gates, synthetic inputs | **Done**, on the phone: 19/20 pass (§1) |
| Integration tests on the test splits: FR1, FR2 | **Done**, the app on the phone, 103 photos (§2) |
| Integration tests on the test splits: FR3, FR6 | **Done**, the app on the phone (§2); also with the notebook reference pipeline on the PC as a cross-check |
| FR4 curated failure case per gate | **Done**: 19 synthetic + 7 real photos, through the app on the phone (§3) |
| FR5 one message per failure code, verified on device | **Skipped** (user decision) |
| FR7 offline | **Done**: manifest + an aeroplane-mode run with Wi-Fi off, camera and gallery (§4) |
| Volunteer study | **Skipped** (user decision) |

## 1. Gate unit tests

`CNIC-Edge-App/app/src/androidTest/java/edu/fast/cnicedge/GatesTest.kt`: 20 instrumented tests. They run the app's own Kotlin
gates with OpenCV on the phone (`gradlew connectedReleaseAndroidTest`; OpenCV's library exists only for Android).
Every input is synthetic and has a known answer: drawn quads and masks, uniform greys, seeded noise, and band-limited
noise built in the frequency domain.

| Gate / function | What the test checks | Result |
|---|---|---|
| `orderCorners` | any input order → tl, tr, br, bl | pass |
| `fitQuadCorners` | an 8°-rotated card mask → corners within 2 px; empty mask → bbox fallback / none | pass (2 tests) |
| `sanityGate` | plausible card (also sideways) accepted; null, bow-tie, 2 % area, 7.5:1 strip, non-parallel top/bottom and left/right each rejected with its reason | pass (2 tests) |
| `checkCutOff` (CUT_OFF) | inside the 1.5 % margin → cut off; 20 px in → fine; past the top edge → cut off | pass |
| `tiltDeg` (TILTED) | 0°, 10° exact; 20° > 13°; a sideways card (85°) reads 5°, not 85° | pass |
| `perspectiveRatioBad` (TILTED) | 14 % shorter edge allowed, 43 % rejected | pass |
| `fillRatioGuide` (TOO_FAR / TOO_CLOSE) | the mask share of the frame (±0.5 %); a card on the guide frame lies between the live limits | pass |
| `notCenteredGuide` (NOT_CENTERED) | 15 % off-centre allowed, 25 % rejected | pass |
| `rectifyCardNative` | warped-out size ±2 px of the native card; a marker lands at its expected spot | pass |
| `checkLighting` (DARK / BRIGHT) | luma 30 / 59 → DARK, 60 / 128 / 235 → none, 236 → BRIGHT | pass |
| `checkOcclusion` (OCCLUDED) | full mask 0 %; 8 % hole allowed; 20 % hole rejected (±1 %) | pass |
| `checkBlurNative` (BLUR) | sharp noise passes, Gaussian σ 4 rejected | pass |
| `checkResolution` (LOW_RES) | 319 px rejected, 320 px passes | pass |
| `checkEffectiveResolution` (UPSCALED) | measures a known bandwidth: 0.8 → 0.79, 0.3 → 0.30 (flagged) | pass |
| `checkEffectiveResolution` (UPSCALED) | a 3× bicubic enlargement is flagged | **FAIL**: scores 0.794, same as the original (finding F4) |
| `rotateToUpright` | undoes a 90 / 180 / 270° clockwise turn pixel-exactly; 0° returns the same image | pass |
| `enhanceRectifiedClahe` | same size and type, contrast raised > 1.5× | pass |
| Pipeline smoke test | all 4 models load and warm up; empty black / grey / white frames → NO_CARD, no corners | pass |

JVM unit tests (`gradlew testReleaseUnitTest`): `CompletenessTest` (FR6 gate: 13 smart / 9 legacy fields, a missing
field → NON_CNIC and named, legacy fields are not enough for a smart card, back face → SKIPPED) and `CaptureLogicTest`
(hold-steady rule, guide-frame geometry vs the gates). All 6 pass.

## 2. Integration tests on the test splits

`conversion/d5_testsplit.py`. Both Roboflow exports are 640 × 640 *stretched* (their pre-processing). Classification and
corner results are meaningful. Gate verdicts after Stage 0 are not comparable with camera frames.

### FR1 — card type and face (app, phone; data3_doc_segm test split, 103 photos)

| | Result |
|---|---|
| Card found by Stage 0 | 103 / 103 |
| Type + face correct (4 classes) | **103 / 103 (100 %)**: front_smart 24, legacy_front 29, back_smart 28, legacy_back 22 |
| Back faces → BACK_FACE ("turn the card over") | **50 / 50** |

### FR2 — corner accuracy (app, phone; same 103 photos)

The worst of the four corners per card, compared with the corners of the ground-truth mask polygon (640 px images):

| median | p90 | max | within 2 % of card diagonal | within 5 % |
|---|---|---|---|---|
| 13.5 px (2.0 %) | 23.3 px (3.2 %) | 187 px (23 %) | 52 / 103 | **100 / 103** |

The ground-truth corners are fitted to the hand-drawn polygon (convex hull → 4-point approximation), so part of the
median error lies in the reference itself.

End to end (fronts, 53): 6 verify. The rest stop at CUT_OFF 25, TOO_FAR 8, LOW_RES 8, BLUR 3, GLARE 2 and
completeness 1. The dataset photos are framed tightly and downscaled to 640 px, so this does not estimate the
camera false-reject rate.

### FR3 — orientation (app, phone)

The derived set of proposal §5.1: each ground-truth card crop at 0 / 90 / 180 / 270°. 71 of the 103 photos show the
card upright. The 32 sideways ones are left out, because their true "up" is unknown. That gives 284 crops.

| true \ predicted | 0 | 90 | 180 | 270 |
|---|---|---|---|---|
| 0 | **70** | 0 | 1 | 0 |
| 90 | 0 | **71** | 0 | 0 |
| 180 | 1 | 0 | **70** | 0 |
| 270 | 0 | 0 | 0 | **71** |

**Top-1 = 99.3 %** (282 / 284). Both errors are 0° ↔ 180°, the failure mode the proposal predicted (Table 8).
The notebook reference pipeline on the PC picks the same angle on all 284 crops.

### FR6 — completeness gate, PASS / NON_CNIC

The app runs these through its capture phase on the phone (`--es eval_mode capture`). The first row is Stage 1 on the
raw test images, the way it was trained and validated. The app never sees such an input, so that row comes from the
notebook pipeline on the PC.

| Input | Run | Agreement with the labels | False reject | False accept |
|---|---|---|---|---|
| cnic-labeling test split (45), Stage 1 on the image as trained | notebook `.pt`, PC | **35 / 45** | 8 / 43 (18.6 %) | 2 / 2 * |
| same 45, through the capture path (orientation → 900 × 570 → CLAHE → Stage 1) | **app, phone** | 21 / 45 | 23 / 43 (53.5 %) | 1 / 2 * |
| same 45, through the capture path | notebook, PC | 23 / 45 | 20 / 43 (46.5 %) | 2 / 2 * |
| upright Stage 0 test fronts, ground-truth crop → capture path (all genuine) | **app, phone** | 26 / 39 PASS | 13 / 39 (33 %) | — |
| same 39 | notebook, PC | 26 / 39 PASS | 13 / 39 (33 %) | — |

\* The labels mark only 2 images as incomplete: one legacy front without nadra_logo, and one labelled with CNIC-HHMI only.
Every required field was found on them (on both by the notebook, on one by the app), so these are most likely missing
labels, not missing fields.

App vs notebook on the same capture-path inputs: the same field verdict on 148 / 156 front crops and 39 / 45 field-split
images. The rest differ at the confidence edge. This is the known square (app) vs rectangular (ultralytics) Stage 1
letterbox difference (NEXT_SESSION_PROMPT "Findings").

Per-field recall at confidence 0.40 (raw images) is 93–100 % (lowest: fname 41/44, name 42/44, nadra_logo 41/43). The gate
requires *all* 13 (or 9) at once, so small per-field misses add up to about 1 rejected genuine card in 5 (finding F7).
The capture path does worse on these inputs because they are whole photos, not rectified cards. Resizing a 1:1 photo
to 900 × 570 distorts it, and the ground-truth crops are 300–600 px cards enlarged to 900 px.

## 3. FR4 — curated failure cases

`conversion/d5_cases.py`. Synthetic cases composite the card from `Testing_samples/copy1.jpeg` (the one sample that
passes Stage 0 cleanly) onto a plain background, to trip one gate each. They use the notebook thresholds. Real cases are
the user's photos of their own card (12 MP, Infinix camera), run like a gallery photo. All images stay local
(`failure_cases/`).

| Case | Expected | App | As designed | Key metric |
|---|---|---|---|---|
| control: card at 70 % width | PASS | PASS | yes | glare 4.1 %, blur 1452, FFT 0.82 |
| empty desk | NO_CARD | NO_CARD | yes | |
| card past the right edge | CUT_OFF | CUT_OFF | yes | |
| card at 35 % width | TOO_FAR | TOO_FAR | yes | fill 0.10 |
| card at 96 % of a card-shaped frame | TOO_CLOSE | PASS | no | fill 0.917 (limit 0.92); at 96.2 % → CUT_OFF (F6) |
| keystone, one edge 34.5 % shorter | TILTED | TILTED | yes | |
| rotated 16° / 20° / 25° | TILTED | NO_CARD | no | Stage 0 finds no card (F2) |
| left of a 2:1 frame | NOT_CENTERED | NOT_CENTERED | yes | fill 0.38 |
| exposure 30 % | DARK | DARK | yes | luma 50 |
| washed out | BRIGHT | BRIGHT | yes | luma 244 |
| thumb over the bottom edge, 20 % | OCCLUDED | PASS | no | occlusion 2 % (F5) |
| fingertip inside, 15 % | OCCLUDED | PASS | no | occlusion 0 % (F5) |
| Gaussian σ 4 | BLUR | BLUR | yes | blur 6.8 |
| card 306 px wide | LOW_RES | LOW_RES | yes | |
| 4× bicubic enlargement | UPSCALED | BLUR | no | blur 30 catches it first (F4) |
| 2× bicubic + sharpening | UPSCALED | PASS | no | FFT 0.816, same as the original (F4) |
| specular hot spot | GLARE | GLARE | yes | glare 15.4 % |
| **real**: back of the card | BACK_FACE | BACK_FACE | yes | |
| **real**: dark room | DARK | BACK_FACE | no | classified back_smart 0.97 (notebook: same) (F8) |
| **real**: lamp glare | GLARE | BLUR | no | blur 18 at 2608 px native (F3) |
| **real**: fingers on the card | OCCLUDED | BLUR | no | blur 32 at 2462 px native (F3) |
| **real**: clean, well-lit front | PASS | GLARE | no | glare 9.3 % > 8 % (F1) |
| **real**: card turned ~20° | TILTED | NO_CARD | no | card found (0.90), quad fit failed sanity (F2) |
| **real**: card sideways | PASS | NO_CARD | no | card found (0.96), quad fit failed sanity (F2) |

**12 / 26 as designed.** The notebook pipeline gives the same verdict on all 7 real photos, so these are pipeline and model
behaviour, not porting errors. By FR4 requirement:

| FR4 condition | Rejected as intended? |
|---|---|
| glare | yes (synthetic, 15 %); the real glare photo was rejected earlier by BLUR; a clean genuine photo was also rejected (F1) |
| blur | yes (synthetic); on 12 MP photos BLUR also rejects sharp cards (F3) |
| poor lighting | yes (DARK and BRIGHT, synthetic); the real dark photo was read as a back face (F8) |
| occlusion | **no**: synthetic occluders become part of the card mask; the real fingers photo stopped at BLUR first (F5) |
| insufficient resolution | LOW_RES yes; UPSCALED **no** (F4) |

## 4. FR7 — no network access

- `aapt2 dump permissions app-release.apk`: the only permissions are `android.permission.CAMERA` and AndroidX's
  app-private `edu.fast.cnicedge.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION` (signature-level, not network). There is **no
  INTERNET or ACCESS_NETWORK_STATE permission**, so Android refuses every socket the app might open. Play AI-pack
  delivery (which adds network permissions) is excluded in `build.gradle.kts`.
- **Aeroplane-mode run (2026-11-29, X6853):** aeroplane mode on, Wi-Fi switched off over adb. Checked before and
  after: `dumpsys connectivity` → "Active default network: none", and an IP and a DNS ping both fail. The app was
  started cold (models loaded in 384 ms, warm-up 759 ms). The user scanned their card with the camera: 18 live frames
  (NO_CARD 10, BLUR 5, GLARE 1, PASS 2), hold-steady capture on the second PASS, **final PASS (card verified), capture
  phase 264 ms**. They then picked a gallery photo: checked offline, result BLUR (the 12 MP blur effect, F3). Wi-Fi
  was then restored to how it was. Both user flows run to a result with no network.

## 5. Findings

| # | Finding | Evidence | Possible fix |
|---|---|---|---|
| F1 | The glare model reads 6–16 % on the user's genuine card under indoor light. At the 8 % limit, a clean, well-lit photo fails (9.3 %) | live sessions; real clean front | glare model domain gap (proposal §5.3): fine-tune on CNIC captures; or keep 8 % and accept the false rejects |
| F2 | Rotated cards end as NO_CARD. Synthetic: Stage 0 confidence 0.96 at 0°, 0.71 at 10°, no detection 12–80°, 0.55 at 90°. Real 20° and sideways: card found, but the corner fit fails the sanity gate. TILTED (13°) is never shown, and sideways capture fails before the orientation classifier (FR3) | §3, rotation probe | rotation augmentation in Stage 0 training; check the mask / quad fit on rotated cards |
| F3 | The BLUR gate depends on resolution. The same real card crops score 18 / 32 / 111 at native 2.5k px but 194 / 110 / 657 at 1100 px (the live camera's card size) | real photos | measure the Laplacian at a fixed card width (e.g. 900 px) |
| F4 | The UPSCALED gate does not detect enlargement. The radial-spectrum cut-off is measured against the Nyquist tail, which interpolation suppresses, so enlarged images score as high as originals. BLUR catches ≥ 4× | unit test, synthetic cases | redesign the metric, or drop the gate and rely on BLUR |
| F5 | The OCCLUDED gate does not fire. Stage 0's mask covers an occluder lying on the card (0–2 %) | synthetic cases | a foreign-object check inside the quad; covered fields still fail the completeness gate |
| F6 | TOO_CLOSE exists only for fill 0.92–0.94 (CUT_OFF fires first, with the same advice). Perspective-TILTED only for an edge ratio of ~0.30–0.33; a stronger keystone fails the 12° parallel check → "place your CNIC in the frame" | synthetic cases | evaluate perspective before the parallel check |
| F7 | The completeness gate needs every field. Per-field recall 93–100 % adds up to 18.6 % false rejects on the Stage 1 test split (as trained). Through the capture path, on whole photos instead of rectified cards, 46–54 % | §2 FR6 | allow one missing non-key field, or a lower Stage 1 confidence for the AND |
| F8 | A real dark-room photo was classified as a back face (one photo) | §3 | more low-light training data |
| F9 | Only 6 / 53 test fronts verify end to end: tight dataset framing (CUT_OFF 25) | §2 | not a camera estimate; measure with a capture study |

## 6. Reproduce

```
cd CNIC-Edge-App
gradlew.bat --offline :app:testReleaseUnitTest                    # JVM tests
gradlew.bat :app:connectedReleaseAndroidTest -x lintVitalRelease   # gate tests on a phone (uninstalls the app)
cd ..
python conversion/d5_cases.py base Testing_samples/copy1.jpeg      # phone: corners of the base card
python conversion/d5_cases.py make                                 # WSL: synthetic cases
python conversion/d5_cases.py run                                  # phone -> conversion/d5_cases_report.json
python conversion/d5_testsplit.py prep                             # WSL: ground truth + crops -> tmp/d5
python conversion/d5_testsplit.py run                              # phone: FR1/FR2/FR3/FR6 on the app
python conversion/d5_testsplit.py reference                        # WSL, no phone: FR3/FR6 with the notebook
python conversion/d5_testsplit.py run --saved                      # score -> conversion/d5_testsplit_report.json
```
The phone must be unlocked during eval runs (Android freezes the app behind the lock screen; `parity_app.py` checks this).
New eval switches: `--es eval_mode capture` (image = flat card crop), `--es eval_fill photo` (gallery size gate).

Data handling: CNIC images stay on this PC (`failure_cases/`, `datasets/`). The derived crops in `tmp/d5` were deleted
after scoring; only result JSONs remain. On the phone, the 7 test photos were deleted and the eval folders removed
after each run.
