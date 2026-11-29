# CNIC-Edge

An offline Android app that guides a user while they photograph a Pakistani identity card (CNIC) and checks the photo
on the phone. Nothing is uploaded: the app has no internet permission.

Course project, Edge Computing (Development track), FAST-NUCES Islamabad, Fall 2026.
Hassan Raza (i232024), Wasay Sabih (i230141), Shamir Shehzad (i230052). Instructor: Mateen Yaqub.

![Architecture](docs/figures/architecture.png)

## What it does

1. **Live guidance**, on every camera frame: a card detector finds the card and its type, simple image checks look at
   position, tilt, light and sharpness, and a glare model runs last. A frame that fails gets one short message
   ("move closer", "tilt the card to remove glare") and is dropped on the phone.
2. **Final check**, once, on the captured frame: the rotation is fixed, the card is flattened, a field detector finds
   the printed fields, and the app checks that all of them are present (13 for a smart card, 9 for a legacy card).

It does not read the text, match the face or check the card against any database.

![Screens](docs/figures/screens.png)

Personal details on the documents in the screenshots are blurred.

## Results on the reference phone (Infinix X6853, Helio G99, CPU only)

| | Result |
|---|---|
| Four models, 16-bit (FP16) | 22.5 MB |
| Live loop, no card in view | 134 ms per frame (about 7 frames per second) |
| Final check after capture | about 250 ms |
| LiteRT (FP16 maths) against ONNX Runtime | 2.5 to 3.5 times faster |
| Accuracy change from FP16 | about 1 point or less |
| Card type on 103 test photos | 103 / 103 |
| Rotation on 284 test crops | 99.3 % |

Known limits (memory above the 400 MB target, the 100 ms live target not reached, some checks that do not work as
designed) are listed in the final report, section VI.

## What is in this repository

| Path | What |
|---|---|
| `CNIC-Edge-App/` | The Android app: Kotlin sources, the four FP16 models, tests, Gradle wrapper. See its README to build. |
| `conversion/` | Scripts and Kaggle notebooks that export the models, check them against the originals, time them on a phone and run the tests. The `.json` files are their results. |
| `reference_pipeline/` | The Python reference pipeline the app was ported from (notebook, outputs removed). |
| `reports/` | Final report (IEEE format), final presentation, project proposal and its slides, benchmark report (D4), test report (D5), quality metrics report. `sources/` holds the Markdown they are built from. |
| `docs/` | Figures and app screenshots, and the script that draws the figures. |

## Build and install

Needs JDK 17 and the Android SDK (platform 35).

```
cd CNIC-Edge-App
gradlew.bat :app:assembleRelease -x lintVitalRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

The app runs on Android 8.0 and newer, on 64-bit and 32-bit ARM phones.

## Data and privacy

- The models were trained on public datasets only:
  [data3_doc_segm](https://universe.roboflow.com/ioptime/data3_doc_segm/dataset/1) (card detector, CC BY 4.0),
  [cnic-labeling](https://universe.roboflow.com/awais-iftikhar/cnic-labeling-4p2pm/dataset/3) (field detector, CC BY 4.0)
  and the document glare dataset of Rodin et al. (glare model, Apache 2.0).
- No card photo is stored in this repository. The datasets, our test photos and the measurement inputs made from them
  are kept out on purpose, so some scripts need you to download the datasets first.
- The original PyTorch weights are not published here. The converted models needed to build the app are in
  `CNIC-Edge-App/app/src/main/assets/`.
