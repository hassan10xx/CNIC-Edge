# CNIC-Edge Android app

Self-contained Gradle project: Kotlin sources, the four FP16 LiteRT models (`app/src/main/assets/`) and the Gradle wrapper.

Needs JDK 17 and the Android SDK (platform 35, build-tools 35.0.0). Point Gradle at the SDK with `local.properties`
(`sdk.dir=C:/path/to/Android/Sdk`) or `ANDROID_HOME`.

```
gradlew.bat :app:assembleRelease -x lintVitalRelease     # JAVA_HOME = a JDK 17; release build, debug-signed
gradlew.bat :app:testReleaseUnitTest                      # JVM unit tests (capture rule, guide frame, completeness gate)
gradlew.bat :app:connectedReleaseAndroidTest              # gate unit tests on a connected phone (OpenCV needs Android);
                                                          # Gradle uninstalls the app afterwards, so reinstall it
adb install -r app/build/outputs/apk/release/app-release.apk
```

Dependencies (Jetpack Compose + Material 3 via BOM 2025.06.01, CameraX 1.5.3, LiteRT 2.3.0, OpenCV 4.12.0, AGP 8.13.2,
Kotlin 2.4.21) come from Google Maven and Maven Central on first build.

## Layout

| Path | What |
|---|---|
| `Pipeline.kt`, `Gates.kt`, `Yolo.kt`, `Inference.kt`, `Config.kt` | the verification cascade (models, gates, thresholds) |
| `ScanViewModel.kt` | app state, model loading and warm-up, live analysis, capture, gallery photo check |
| `CaptureLogic.kt` | hold-steady capture rule and guide-frame geometry |
| `MainActivity.kt`, `ui/` | Compose screens: home, camera, processing, result; theme and icons |
| `res/values`, `res/values-ur` | English and Urdu text |

The app asks for the CAMERA permission only; gallery photos come through the system photo picker.
