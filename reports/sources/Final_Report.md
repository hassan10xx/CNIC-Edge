# CNIC-Edge: An Offline Android App for On-Device CNIC Capture Guidance and Layout Verification

@author Hassan Raza | i232024 | i232024@nu.edu.pk
@author Wasay Sabih | i230141 | i230141@nu.edu.pk
@author Shamir Shehzad | i230052 | i230052@nu.edu.pk
@affiliation FAST School of Computing | National University of Computer and Emerging Sciences | Islamabad, Pakistan
@repo {{REPO_URL}}

**Abstract—** Apps for banking and SIM registration in Pakistan start by asking the user to photograph their Computerised National Identity Card (CNIC). Most of them send every photo to a server to check it. This sends rejected photos of an identity card over the network, is too slow to guide the user while they hold the card, and fails without a connection. We built CNIC-Edge, an Android app that does the whole photo check on the phone with no network access. Four small neural models run in two phases. While the camera is live, one model finds the card and its type and another looks for glare, with simple image checks between them. After a good frame is captured, a third model fixes the rotation and a fourth checks that every printed field is present. The four models take 22.5 MB after conversion to 16-bit floats. On a mid-range phone the live loop takes about 134 ms per frame with no card in view, and the final check takes about 250 ms, on the CPU alone. LiteRT with 16-bit arithmetic was 2.5 to 3.5 times faster than ONNX Runtime, and the 16-bit models lose about one point of accuracy or less. We report unit, integration, failure-case and offline tests, and we list the limits we found: the 100 ms live target and the 400 MB memory target were not met, and some quality checks do not work as designed.

**Keywords—** edge computing, on-device inference, mobile deep learning, identity document capture, model compression, early exit, Android, LiteRT

## Introduction

The CNIC is the main identity document in Pakistan. A person needs it to open a bank account, register a SIM or use a mobile wallet. These services now run on phones, so the first step is almost always the same: the user takes a photo of the card. This is also the step where many attempts fail. The photo may be blurred, tilted, cut off, too dark, covered by a finger or washed out by a reflection.

The usual fix is to upload each photo to a server, check it there and send back a verdict. This design has three costs. First, privacy: every rejected photo of an identity card still leaves the phone. Second, speed: advice such as "hold the card straighter" is only useful while the user is still holding the card, and a network round trip is too slow for that. Third, availability: uploading full photos is costly on mobile data and fails where the connection is poor.

CNIC-Edge moves this photo-handling step onto the phone. The app finds the card in the camera view, tells which type and side it is, checks the photo quality, fixes the rotation, and checks that the printed fields are all there. A frame that fails any check is dropped on the phone and the user sees a short message that says what to fix. Only one clean image of the card is kept.

The app does not check who the card belongs to. It does not read the text, match the face, or ask the national database. Those checks, such as NADRA's Verisys service [10], need a central database and must stay in the cloud. Our project covers the part that can run at the edge.

The hard part is compute, not storage. The four models are small files, but they were trained on cloud GPUs and must run on a phone CPU many times per second. The glare model alone works on a 512 × 512 image and costs as much as two detectors together.

This report makes four contributions:

- A working offline Android app that runs a four-model cascade on the CPU and guides the user in real time.
- A conversion toolchain that turns the trained models into mobile files and checks that the phone gives the same answers as the original models.
- Measured results on a real phone: speed, memory, size, energy and accuracy.
- A test suite and an honest list of what works, what does not, and why.

Section II reviews related work. Section III gives the system design. Section IV describes the implementation. Section V reports the tests and results. Section VI lists limits and changes from the proposal, and Section VII concludes.

## Related Work

**Where to compute.** Kang et al. [11] showed that splitting a network between phone and cloud can beat a cloud-only design in both delay and energy. Zhou et al. [12] describe levels of "edge intelligence", from cloud-only to fully on-device. Our app sits at the fully on-device end, because the input is an identity card and should not leave the phone.

**Early exit.** BranchyNet [13] stops a network early when it is already confident. SPINN [14] and the survey by Matsubara et al. [15] extend the idea across device and cloud. We apply the same idea across a chain of separate models: cheap checks run first, and a frame that fails leaves the chain at once.

**Measuring speed on phones.** Zhang et al. [16] found that the best inference library can be about twice as fast as the next best on the same phone. nn-Meter [17] and Wu et al. [18] show that file size and operation counts predict phone speed poorly. This is why we measured every model on a real phone and compared two runtimes.

**Identity document capture.** MIDV-500 [9], MIDV-2020 [20] and MIDV-UP [19] are public datasets of mock identity documents. They report accuracy only, not speed or memory on a phone.

**Small models and compression.** MobileNetV2 [6] and MCUNet [8] show how to design networks for small devices. SegFormer [7] and TopFormer [21] are light segmentation models. Jacob et al. [4] and Nagel et al. [22] describe 8-bit quantisation, and Hinton et al. [5] describe distillation. Rodin et al. [3] study glare detection on document photos and released the dataset we use.

**Gap.** To our knowledge there is no open, offline app that does CNIC capture guidance on an ordinary Android phone, and no published numbers for what such a cascade costs on a phone CPU.

## System Design and Architecture

### Requirements

The proposal set eight functional requirements. The app must find the card and its type (FR1), locate its four corners and flatten it (FR2), fix a rotation of 90, 180 or 270 degrees (FR3), reject photos with glare, blur, poor light, a covered card or too little detail (FR4), show a clear message for each failure (FR5), check that all printed fields are present (FR6), work with no network (FR7), and output the card image only after every check passes (FR8).

It also set six non-functional requirements: live guidance within 100 ms per frame and a final check within 500 ms (NFR1), models of at most 23 MB after conversion (NFR2), at most 400 MB of memory (NFR3), a measured change in accuracy after compression (NFR4), a steady frame rate over ten minutes (NFR5), and support for Android 8.0 with no special hardware (NFR6). Table X in Section V gives the final status of each.

### Edge and cloud split

Everything in this project runs on the phone. The cloud part of a full system, a database check of the card number, is future work. In such a system only the one clean card image would cross the network. Every failed frame stays on the phone and is thrown away.

### Two-phase cascade

Fig. 1 shows the design. The work is split into two phases so that the expensive models run rarely.

![Fig. 1. System architecture as built. Top row: live guidance on every camera frame, with early exits. Second row: the final check, run once on the captured frame. Bottom: the build-time steps that prepare the models.](docs/figures/architecture.png){wide}

**Live guidance** runs on every camera frame. The frame is resized so its long side is 960 pixels. The card detector (Stage 0) finds the card, draws its outline and tells its class: smart or legacy, front or back. A back face stops here with the message "turn the card over". Next come the geometry gates and the quality gates. These are plain image maths with no neural model, so they are cheap. The glare model runs last in this phase, because it is the most expensive step. When two frames in a row pass every check, the app captures the frame. We call this rule "hold steady".

**The final check** runs once, on the captured frame. A small classifier finds the rotation and the app turns the card upright. The card is flattened to a 900 × 570 image and its contrast is improved. The field detector (Stage 1) then finds up to 13 printed fields. The completeness gate compares the fields found with the fields required for that card type: 13 for a smart card front and 9 for a legacy card front. If one is missing the result is "not verified" and the missing fields are named. If all are present the card is verified and the clean image is saved inside the app.

### Gates and early exit

Table I lists the checks in the order they run. Each has a code and a message for the user. The order follows one rule: the cheapest check that can reject a frame runs first. In a live test with a hand-held card, only 2.8 % of frames reached the glare model. The app therefore ran 1.03 model calls per frame on average, not two.

Table: TABLE I. Checks in the order they run
| Code | What is checked | Limit |
|---|---|---|
| NO_CARD | card found by the detector | confidence ≥ 0.55 |
| BACK_FACE | card class is a front | — |
| CUT_OFF | card touches the frame edge | 1.5 % margin |
| TILTED | rotation and perspective | 13°, edge ratio 0.30 |
| TOO_FAR / TOO_CLOSE | share of the frame the card fills | 0.20 to 0.92 |
| NOT_CENTERED | card centre against frame centre | 20 % |
| DARK / BRIGHT | mean brightness of the card | 60 to 235 |
| OCCLUDED | part of the card covered | 12 % |
| BLUR | sharpness (Laplacian variance) | ≥ 60 |
| LOW_RES | card width in pixels | ≥ 320 px |
| GLARE | share of the card under glare | 8 % (4 % with torch) |
| NON_CNIC | required fields all present | 13 or 9 fields |

### Layers of the app

The app has five layers, listed in Table II with the source files that hold them. Each layer talks only to the one below it, so the checks can be tested without the camera and the models can be swapped without touching the screens. Nothing is downloaded when the app runs.

Table: TABLE II. Layers of the app
| Layer | Source files | Job |
|---|---|---|
| UI | MainActivity, ui/ | camera view, guide frame, result screens |
| Orchestration | ScanViewModel, Pipeline, CaptureLogic | order of checks, early exit, capture rule, messages |
| Inference | Inference, Yolo | load and run models, decode boxes and masks |
| Image processing | Gates | corners, flattening, light, blur, contrast |
| Assets | four .tflite files | the models, inside the package |

### Build-time pipeline

The bottom band of Fig. 1 shows the steps that happen once, on a PC, before the app ships. Each model is trained in PyTorch, exported to a mobile format, converted from 32-bit to 16-bit floats (FP16), and checked for parity: the converted model must give the same decisions as the original on the same inputs, first on the PC and then on the phone. Only then is the file copied into the app.

### Design decisions

The proposal left four design questions open. Our answers are:

- **Runtime.** We compared LiteRT and ONNX Runtime on the phone for every model. LiteRT with 16-bit arithmetic was the fastest in every case, so the app uses LiteRT only.
- **Glare model.** We chose SegFormer-B0, a small transformer. It converts to LiteRT correctly with the litert-torch tool. A second converter, onnx2tf, gave wrong outputs at 512 × 512, which the parity check caught.
- **Gate order.** Cheap gates run first and glare runs last. We did not add frame skipping, because the detector itself sets the frame time.
- **8-bit quantisation.** We tried it on the glare model, the slowest one. Static 8-bit lowered the glare score from 0.628 to 0.594, changed the verdict on 12 of 138 test images, and was slower on the phone, because some operations fell back to slow code. We kept FP16.

## Implementation and Functionality

### Models and training data

All four models were trained on Kaggle with an NVIDIA T4 GPU, using public datasets only (Table III). No card photo was collected by us for training. The card detector uses data3_doc_segm [1], with labelled card outlines in four classes. The field detector uses cnic-labeling [2], with 13 field classes. The glare model uses the document glare dataset of Rodin et al. [3], which shows general documents, not identity cards. The rotation classifier needs no new labels: each card crop is turned by 0, 90, 180 and 270 degrees, and the turn is the label.

Table: TABLE III. Training and test data
| Dataset | Used for | Photos (train / val / test) |
|---|---|---|
| data3_doc_segm [1] | card detector | 1,030 (721 / 206 / 103) |
| made from [1] | rotation | 4 turns of each card |
| glare dataset [3] | glare check | 138 in the test part |
| cnic-labeling [2] | field detector | 1,064 (923 / 96 / 45) |

Table IV lists the models. Each one is the smallest member of its family, chosen so that the phone CPU can run it.

Table: TABLE IV. The four models in the app
| Stage | Model | Input | Output | Size (MB) |
|---|---|---|---|---|
| Card detector | YOLO26n-seg | 640 | outline, 4 classes | 5.8 |
| Glare check | SegFormer-B0 | 512 | glare mask | 8.0 |
| Rotation | YOLO11n-cls | 224 | 4 angles | 3.2 |
| Field detector | YOLO11n | 640 | 13 field boxes | 5.5 |
| **Total (FP16)** | | | | **22.5** |

### Conversion

The three YOLO models are exported with the Ultralytics tools [23] and the glare model with litert-torch. Each model is saved in four forms: LiteRT and ONNX, each in 32-bit and 16-bit. The ONNX files exist only for the runtime comparison. The 16-bit files are half the size, 22.5 MB against 43.3 MB, and run at the same speed, so the app ships them.

Our development PC has an old CPU without the AVX instructions that the conversion tools need. The conversions therefore run in Kaggle notebooks, and the PC only checks the results. Parity scripts compare every converted model with the PyTorch original, and then compare the phone with the PC.

### Android app

The app is written in Kotlin, about 2,400 lines. It uses CameraX for the camera, LiteRT 2.3.0 [24] for the models and OpenCV 4.12 for the image maths. The screens are built with Jetpack Compose and Material 3. The models run on the CPU through the XNNPACK back end with 16-bit arithmetic and eight threads. If a phone's CPU does not support 16-bit arithmetic, the app falls back to 32-bit arithmetic.

The reference pipeline was first written in Python. The Kotlin code repeats it step by step: the same image resizing, the same box and mask decoding, the same gates with the same limits. Class names are read from data stored inside each model file, not typed by hand, so the app cannot disagree with the model about what a class means.

All four models are loaded and run once on a blank image when the app starts. This warm-up takes about one second while the camera view is already showing, and removes a slow first capture.

### Problems solved while porting

Moving the pipeline from Python to the phone exposed problems that accuracy numbers alone would not show. The parity checks found each of them.

- **A wrong converter.** One conversion tool produced a glare model that ran without error but gave wrong masks, because it mixed up the axes of a layer whose channel count, height and width were all 64. We switched tools and kept the check.
- **A squeezed mask.** The Python reference resized the card outline without removing the padding the detector adds. On photos that were not 4:3, the outline was squeezed by 1 to 6.5 %. Fixing it changed the verdict on two test photos.
- **Different box units.** The mobile detector files return boxes on a 0 to 1 scale, not in pixels. The app scales them back.
- **Wasted copies.** The app first copied each camera frame before converting it. Wrapping the camera buffer directly cut this step from 16.7 ms to 2.9 ms per frame on the first test phone.

After these fixes the app and the Python reference give the same verdict, the same final status and the same missing fields on 9 of 10 test photos, with corners 2 to 7 pixels apart. The one difference is a photocopy that sits exactly on the glare limit and fails either way.

### What the user sees

Fig. 2 shows the main screens. The home screen offers two ways in: scan with the camera, or check a photo from the gallery. The camera screen shows a guide frame and one short message at a time, such as "move closer" or "tilt the card to remove glare". A torch button helps in dark rooms. The app captures by itself when the card is clear; there is no shutter button. A result screen then shows either "Card verified" with the card image and the list of fields found, or the reason it failed with the fields that are missing.

![Fig. 2. App screens: (a) home, (b) camera with guide frame, (c) a verified smart card, (d) a driving licence, correctly rejected because CNIC fields are missing. Personal details on the documents are blurred.](docs/figures/screens.png){wide}

Every failure code has its own message, so the user always knows what to change (Table V). Gallery photos use a second set of messages written for a photo, such as "The photo is blurry".

Table: TABLE V. Messages on the camera screen
| Code | Message shown |
|---|---|
| NO_CARD | Place your CNIC in the frame |
| BACK_FACE | Turn the card over to the front |
| CUT_OFF | Move back so the whole card fits |
| TOO_FAR | Move closer |
| TOO_CLOSE | Move back a little |
| TILTED | Hold the card straight and flat |
| NOT_CENTERED | Center the card in the frame |
| DARK | Find better light |
| BRIGHT | Too bright. Move out of direct light |
| OCCLUDED | Keep fingers off the card |
| BLUR | Hold still. The image is blurry |
| LOW_RES | Move closer so the text is readable |
| GLARE | Tilt the card to remove glare |

The app has English and Urdu text and a dark mode. Fig. 2(d) shows a useful case: the card detector accepts a driving licence as a card, but the completeness gate finds that the CNIC fields are missing and rejects it.

### Privacy and offline use

The app asks for one permission only: the camera. It has no internet permission, so Android itself blocks any network use. Gallery photos come through the system photo picker, so the app needs no access to the user's storage. Failed frames are never saved. The one verified card image is kept in the app's private folder.

### Packaging

The release package is one APK of 84 MB for Android 8.0 and newer. It holds the app, the four models and the native libraries for both 64-bit and 32-bit ARM phones. The OpenCV library is the largest part. All measurements in Section V were taken on the 64-bit build.

## Testing, Performance and Evaluation

### Test setup

The reference phone is an Infinix X6853: a mid-range phone with a MediaTek Helio G99 processor (two Cortex-A76 and six Cortex-A55 cores), 8 GB of memory and Android 16. A second mid-range phone, an Infinix NOTE 11 (Helio G88), was used for per-model timing and gave the same ranking. All runs use the CPU only. Accuracy is measured on the held-out test parts of the datasets: 103 card photos, 45 field photos and 138 glare photos.

### Model accuracy and the cost of FP16

Table VI compares each original 32-bit model with the 16-bit file the app ships. The card detector is almost perfect and does not change. The field detector loses about one point. The rotation classifier is right on 282 of 284 test crops in both forms; both mistakes confuse 0 and 180 degrees on the same card. The glare score is the same to four decimal places.

Table: TABLE VI. Accuracy on the test sets, 32-bit and 16-bit
| Metric | FP32 | FP16 |
|---|---|---|
| Card detector F1 | 0.991 | 0.990 |
| Card detector mAP@0.5:0.95 | 0.986 | 0.987 |
| Field detector F1 | 0.954 | 0.944 |
| Field detector mAP@0.5 | 0.965 | 0.962 |
| Field detector mAP@0.5:0.95 | 0.765 | 0.758 |
| Rotation accuracy | 99.3 % | 99.3 % |
| Glare IoU | 0.628 | 0.628 |
| Glare Dice | 0.771 | 0.771 |
| Corner error, median | 13.5 px | 13.5 px |

The corner error is the distance between a corner found by the app and the labelled corner, on 640-pixel photos. The median, 13.5 pixels, is 2 % of the card's diagonal, and 100 of 103 cards are within 5 %.

### Speed of each model

Fig. 3 shows the time for one run of each model on the reference phone. LiteRT with 16-bit arithmetic is the fastest for all four. It is 1.4 to 2.2 times faster than LiteRT with 32-bit arithmetic and 2.5 to 3.5 times faster than the best ONNX Runtime setting. The glare model is the slowest at 213 ms, which is why it runs last and only on frames that passed everything else.

Table VII adds the 95th percentile, a run with four threads, and the second phone. Eight threads beat four on every model, and the ranking is the same on both phones. The first run after a model is loaded is 1.3 to 2.4 times slower than the steady value, which is what the warm-up at app start removes.

Table: TABLE VII. Time per run with LiteRT, 16-bit arithmetic (ms)
| Model | Reference phone, 8 threads: median (95th) | Reference phone, 4 threads | Second phone, 8 threads |
|---|---|---|---|
| Glare check | 213 (228) | 254 | 291 |
| Card detector | 79 (93) | 98 | 102 |
| Field detector | 59 (65) | 74 | 77 |
| Rotation | 4.2 (5.9) | 5.5 | 5.6 |

![Fig. 3. Median time for one run of each model on the reference phone, CPU only.](docs/figures/latency.png)

### Speed, memory and energy of the app

Table VIII gives the measurements of the whole app. With no card in view, one frame takes 134 ms, so the app checks about seven frames per second. The card detector takes longer inside the app (111 ms) than alone (79 ms), because the camera uses the CPU at the same time. With a card held by hand the loop is slower, because some frames now reach the glare model.

Table: TABLE VIII. App measurements on the reference phone
| Measure | Result |
|---|---|
| Live loop, no card, median / 95th percentile | 134 / 147 ms |
| Live loop, 10 minutes, median / 95th | 148 / 179 ms |
| Live loop, card in hand, median / 95th | 218 / 432 ms |
| Model calls per frame, card in hand | 1.03 |
| Final check, median of 5 captures | 251 ms |
| Final check, range | 166 to 591 ms |
| Warm-up at app start | about 1.0 s |
| Memory in use, steady | about 480 MB |
| Memory in use, peak | 586 MB |
| Frame rate after 10 min / at start | 0.97 |
| Power above idle | 3.04 W |
| Energy per frame checked | 465 mJ |
| Model files | 22.5 MB |

The final check took 251 ms in the middle case. Two of five captures were over 500 ms: the first one after the app started (591 ms) and one that followed a slow glare frame (563 ms). The warm-up step was added after this run to remove the slow first capture. In a later offline run the final check took 264 ms.

Over ten minutes on battery the frame rate fell by only 3 % and the phone warmed from 29 to 33 °C, so heat did not slow the app. The battery dropped from 88 % to 84 %.

Memory is the weak point. The four models together hold about 283 MB while loaded. Measured alone, the glare model needs 141 MB, the card detector 74 MB, the field detector 61 MB and the rotation classifier 22 MB. The app uses about 480 MB in total, which is above the 400 MB target.

### Functional tests

**Unit tests.** Twenty tests run the gates on the phone with made-up inputs that have a known answer: drawn shapes, flat grey images and noise. Nineteen pass. The one that fails shows that the check for enlarged images does not work (Section VI). Six more tests on the PC cover the completeness gate and the hold-steady rule; all pass.

**Integration tests.** We ran the app on the test photos. It found the card and its class on 103 of 103 photos, and sent all 50 back faces to "turn the card over". For the completeness gate, the field detector agreed with the labels on 35 of 45 test photos and rejected 8 of 43 complete cards (18.6 %). Each field is found 93 to 100 % of the time, but the gate needs every field at once, so the small misses add up.

**Failure cases.** We built 26 cases, each meant to trip one check: 19 made by placing a card image on a plain background, and 7 real photos of a card. Twelve gave the planned result. Table IX groups them by check. The Python reference gives the same verdict as the app on all 7 real photos, so the misses come from the models and the gate design, not from the port. Section VI explains them.

Table: TABLE IX. Failure cases by check
| Check | Made-up case | Real photo |
|---|---|---|
| No card, back face | as planned | as planned |
| Cut off, too far | as planned | — |
| Off-centre | as planned | — |
| Tilted, perspective | as planned | — |
| Tilted, turned 16–25° | no card found | no card found |
| Too close | passed | — |
| Dark, bright | as planned | read as a back face |
| Blur, low resolution | as planned | — |
| Glare | as planned | called blurred |
| Covered card | passed | called blurred |
| Enlarged photo | not detected | — |
| Clean card (control) | passed | failed on glare |

**Offline test.** A scan of the package shows the camera permission and no network permission. We also ran the app in aeroplane mode with Wi-Fi off: it started, scanned a real card with the camera and verified it, and checked a gallery photo, all with no network.

### Status of the requirements

Table X gives the final status of every requirement.

Table: TABLE X. Final status of the requirements
| ID | Requirement | Result |
|---|---|---|
| FR1 | Find the card and its type | Met: 103 / 103 |
| FR2 | Corners and flattening | Met: median error 2 % |
| FR3 | Fix rotation | Met on the test set: 99.3 % |
| FR4 | Reject poor photos | Partly: covered and enlarged photos missed |
| FR5 | One message per failure | Built; not checked code by code |
| FR6 | All fields present | Partly: 18.6 % false rejects |
| FR7 | No network | Met |
| FR8 | Output only after all checks | Met |
| NFR1 | Live ≤ 100 ms, final ≤ 500 ms | Not met live (147 ms); final partly |
| NFR2 | Models ≤ 23 MB | Met: 22.5 MB |
| NFR3 | Memory ≤ 400 MB | Not met: about 480 MB |
| NFR4 | Report change after FP16 | Met: Table VI |
| NFR5 | Frame rate holds ≥ 70 % | Met: 97 % |
| NFR6 | Android 8.0, no special chip | Built for it; tested on Android 12 and 16 |

## Limitations and Changes from the Proposal

**The live speed target was not reached.** The card detector alone needs 79 ms, and 111 ms inside the app. A 100 ms loop is not possible with this model on these phones. We restated the target from the measurements: the detector within 275 ms and the whole live loop within 432 ms at the 95th percentile, on the reference phone in its worst run. A smaller detector input or a lighter model is the way to go lower.

**Memory is above target.** The warm-up loads all four models at the start, so the app holds about 480 MB from the first second. Loading the two capture-phase models only when needed would lower this, at the cost of a slower first capture.

**The glare model reads too high on real cards.** It was trained on general documents, not identity cards. On a clean, well-lit real card indoors it reported 6 to 16 % glare, and at the 8 % limit a clean photo can fail. It needs training data from real CNIC photos.

**Turned cards are not found.** The card detector loses the card when it is turned by more than about 10 degrees, and a sideways card fails the corner fit. So the "tilted" message is rarely shown, and the rotation step only helps for cards the detector has already found. The detector needs rotated training photos.

**Three checks do not work as designed.** The blur check depends on photo size, so a sharp 12-megapixel gallery photo can be called blurred. The check for enlarged images does not detect enlargement. The check for a covered card does not fire, because the detector treats a finger on the card as part of the card. A covered field is still caught later by the completeness gate.

**The completeness gate is strict.** It rejects about one complete card in five on the test photos, because it needs all 13 or 9 fields at once.

**One phone.** The proposal planned three or four phones from low-end to high-end. All final measurements come from one mid-range phone, with a second mid-range phone for per-model timing. We have no numbers for low-end or high-end phones.

**Work not done.** We did not check each message on the phone one by one, and we did not run the planned study with volunteers. The Urdu text is a draft. The package is signed with a development key.

**Test photos are not camera frames.** The dataset photos are tightly framed and only 640 pixels wide. Only 6 of 53 front photos pass the whole chain, mostly because the card touches the image edge. This number does not describe how often a real camera scan succeeds.

## Conclusion

CNIC-Edge shows that the photo-handling step of CNIC onboarding can run on an ordinary Android phone with no network. Four models of 22.5 MB guide the user at about seven frames per second and verify a captured card in about a quarter of a second, on the CPU alone. Converting the models to 16-bit floats halved their size, made them up to 2.2 times faster under LiteRT, and cost about one point of accuracy or less. Running cheap checks first kept the average at 1.03 model calls per frame.

The project also shows where the limits are. The card detector, not the glare model, sets the live frame time. Keeping four models loaded costs more memory than planned. And models trained on public data behave differently on real cards: the glare model reads too high, and turned cards are missed.

Future work follows from these limits: retrain the glare model and the card detector on real captures with rotation, shrink the detector to reach 100 ms, load the capture-phase models on demand, relax the completeness rule, and measure the app on low-end phones and with real users. The source code, the conversion and test scripts and the detailed reports are in the project repository: {{REPO_URL}}.

## Acknowledgment

We thank our course instructor, Mateen Yaqub, for his guidance during this project.

## References

[1] ioptime, "data3_doc_segm, version 1," Roboflow Universe, CC BY 4.0. [Online]. Available: https://universe.roboflow.com/ioptime/data3_doc_segm/dataset/1
[2] A. Iftikhar, "cnic-labeling, version 3," Roboflow Universe, CC BY 4.0. [Online]. Available: https://universe.roboflow.com/awais-iftikhar/cnic-labeling-4p2pm/dataset/3
[3] D. Rodin, A. Zharkov, and I. Zagaynov, "Faster glare detection on document images," in *Document Analysis Systems (DAS)*, LNCS. Cham, Switzerland: Springer, 2020, pp. 161–167.
[4] B. Jacob *et al.*, "Quantization and training of neural networks for efficient integer-arithmetic-only inference," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 2704–2713.
[5] G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," in *NIPS Deep Learning and Representation Learning Workshop*, 2015. [Online]. Available: https://arxiv.org/abs/1503.02531
[6] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 4510–4520.
[7] E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, and P. Luo, "SegFormer: Simple and efficient design for semantic segmentation with transformers," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 34, 2021, pp. 12077–12090.
[8] J. Lin, W.-M. Chen, Y. Lin, J. Cohn, C. Gan, and S. Han, "MCUNet: Tiny deep learning on IoT devices," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, pp. 11711–11722.
[9] V. V. Arlazarov, K. Bulatov, T. Chernov, and V. L. Arlazarov, "MIDV-500: A dataset for identity document analysis and recognition on mobile devices in video stream," *Computer Optics*, vol. 43, no. 5, pp. 818–824, 2019.
[10] National Database and Registration Authority, "Verification services." [Online]. Available: https://www.nadra.gov.pk/verification
[11] Y. Kang *et al.*, "Neurosurgeon: Collaborative intelligence between the cloud and mobile edge," in *Proc. 22nd Int. Conf. Archit. Support Program. Lang. Oper. Syst. (ASPLOS)*, 2017, pp. 615–629.
[12] Z. Zhou, X. Chen, E. Li, L. Zeng, K. Luo, and J. Zhang, "Edge intelligence: Paving the last mile of artificial intelligence with edge computing," *Proc. IEEE*, vol. 107, no. 8, pp. 1738–1762, 2019.
[13] S. Teerapittayanon, B. McDanel, and H. T. Kung, "BranchyNet: Fast inference via early exiting from deep neural networks," in *Proc. 23rd Int. Conf. Pattern Recognit. (ICPR)*, 2016, pp. 2464–2469.
[14] S. Laskaridis, S. I. Venieris, M. Almeida, I. Leontiadis, and N. D. Lane, "SPINN: Synergistic progressive inference of neural networks over device and cloud," in *Proc. 26th Annu. Int. Conf. Mobile Comput. Netw. (MobiCom)*, 2020, pp. 1–15.
[15] Y. Matsubara, M. Levorato, and F. Restuccia, "Split computing and early exiting for deep learning applications: Survey and research challenges," *ACM Comput. Surv.*, vol. 55, no. 5, Art. 90, 2022.
[16] Q. Zhang *et al.*, "A comprehensive benchmark of deep learning libraries on mobile devices," in *Proc. ACM Web Conf. (WWW)*, 2022.
[17] L. L. Zhang *et al.*, "nn-Meter: Towards accurate latency prediction of deep-learning model inference on diverse edge devices," in *Proc. 19th Annu. Int. Conf. Mobile Syst., Appl., Services (MobiSys)*, 2021, pp. 81–93.
[18] C.-J. Wu *et al.*, "Machine learning at Facebook: Understanding inference at the edge," in *Proc. IEEE Int. Symp. High Perform. Comput. Archit. (HPCA)*, 2019, pp. 331–344.
[19] Y. S. Chernyshova, D. A. Ilyukhin, and V. V. Arlazarov, "MIDV-UP: A dataset of Pakistani and Iranian ID documents," in *Document Analysis and Recognition – ICDAR 2025*, LNCS, vol. 16026. Cham, Switzerland: Springer, 2025, pp. 605–619.
[20] K. B. Bulatov *et al.*, "MIDV-2020: A comprehensive benchmark dataset for identity document analysis," *Computer Optics*, vol. 46, no. 2, pp. 252–270, 2022.
[21] W. Zhang *et al.*, "TopFormer: Token pyramid transformer for mobile semantic segmentation," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2022, pp. 12083–12093.
[22] M. Nagel, M. van Baalen, T. Blankevoort, and M. Welling, "Data-free quantization through weight equalization and bias correction," in *Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)*, 2019, pp. 1325–1334.
[23] G. Jocher, J. Qiu, and A. Chaurasia, "Ultralytics YOLO," software, 2023–2026. [Online]. Available: https://github.com/ultralytics/ultralytics
[24] Google AI Edge, "LiteRT: On-device runtime for machine learning," software, version 2.3.0, 2026. [Online]. Available: https://ai.google.dev/edge/litert
