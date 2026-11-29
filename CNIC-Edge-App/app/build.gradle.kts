plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "edu.fast.cnicedge"
    compileSdk = 35

    defaultConfig {
        applicationId = "edu.fast.cnicedge"
        minSdk = 26 // NFR6: Android 8.0
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") } // 64-bit (all measured phones) + 32-bit ARM phones
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    testBuildType = "release" // on-phone gate tests run against the APK we ship (debug-signed, not minified)
    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug") // shortcut: debug key; real release key for the D6 signed APK
        }
    }
    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    // src/main/assets holds the FP16 LiteRT files validated in ../conversion (copies of conversion/models/*_fp16.tflite)
    androidResources { noCompress += "tflite" } // LiteRT maps models straight out of the APK
}

kotlin { compilerOptions { jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17) } }

dependencies {
    val camerax = "1.5.3"
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
    // UI: Compose + Material 3. BOM 2025.06.01 = Compose 1.8 / Material3 1.3, the newest line that builds with
    // compileSdk 35 (newer ones need Android platform 36).
    implementation(platform("androidx.compose:compose-bom:2025.06.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.1")
    testImplementation("junit:junit:4.13.2")
    // Gate tests need OpenCV's native library, so they run on the phone: gradlew connectedReleaseAndroidTest
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("junit:junit:4.13.2")
    implementation("com.google.ai.edge.litert:litert:2.3.0") {
        // Play AI-pack delivery (NPU model download) is unused and drags in WorkManager + network permissions (FR7)
        exclude(group = "com.google.android.play")
    }
    implementation("org.opencv:opencv:4.12.0")
}
