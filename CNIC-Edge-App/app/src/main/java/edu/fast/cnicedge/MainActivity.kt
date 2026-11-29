package edu.fast.cnicedge

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import edu.fast.cnicedge.ui.CameraScreen
import edu.fast.cnicedge.ui.CnicEdgeTheme
import edu.fast.cnicedge.ui.HomeScreen
import edu.fast.cnicedge.ui.ProcessingScreen
import edu.fast.cnicedge.ui.ResultScreen
import org.opencv.android.OpenCVLoader

/**
 * UI layer: one activity, four Compose screens (home, camera, processing, result) switched by ScanViewModel.screen.
 * `adb shell am start -n edu.fast.cnicedge/.MainActivity --ez eval true` instead runs the whole pipeline on every
 * image in <external files>/eval and writes results.json there (conversion/parity_app.py drives this); the other
 * measurement options are listed on ScanViewModel.
 */
class MainActivity : ComponentActivity() {
    private val vm: ScanViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        check(OpenCVLoader.initLocal()) { "OpenCV native library failed to load" }
        vm.start(intent)
        // --es theme light|dark: fixed colour scheme for screenshots and tests; otherwise it follows the phone
        val forced = intent.getStringExtra("theme")
        setContent {
            if (forced == null) CnicEdgeTheme { App(vm) } else CnicEdgeTheme(dark = forced == "dark") { App(vm) }
        }
    }
}

@Composable
private fun App(vm: ScanViewModel) {
    val screen by vm.screen.collectAsState()
    val loadFailed by vm.loadFailed.collectAsState()
    // System photo picker: images only, no storage permission needed
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri -> if (uri != null) vm.checkPhoto(uri) }
    val openGallery = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }

    val haptics = LocalHapticFeedback.current
    var previous by remember { mutableStateOf(screen) }
    LaunchedEffect(screen) {  // a tick when the camera captures by itself
        if (screen is Screen.Processing && previous is Screen.Camera) haptics.performHapticFeedback(HapticFeedbackType.LongPress)
        previous = screen
    }
    BackHandler(enabled = screen !is Screen.Home && screen !is Screen.Eval) {
        if (screen !is Screen.Processing) vm.goHome()
    }

    AnimatedContent(
        screen, transitionSpec = { fadeIn(tween(220)) togetherWith fadeOut(tween(150)) },
        contentKey = { it::class }, label = "screen",
    ) { current ->
        when (current) {
            Screen.Home -> HomeScreen(loadFailed, onCamera = vm::openCamera, onGallery = openGallery)
            Screen.Camera -> CameraScreen(vm, onClose = vm::goHome)
            Screen.Processing -> ProcessingScreen()
            is Screen.Result -> {
                val o = current.outcome
                when {
                    o.verified -> ResultScreen(o, onPrimary = vm::goHome, onSecondary = vm::openCamera)
                    o.fromGallery -> ResultScreen(o, onPrimary = openGallery, onSecondary = vm::openCamera)
                    else -> ResultScreen(o, onPrimary = vm::openCamera, onSecondary = vm::goHome)
                }
            }
            is Screen.Eval -> Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                Box(Modifier.fillMaxSize().safeDrawingPadding(), contentAlignment = Alignment.Center) { Text(current.status) }
            }
        }
    }
}
