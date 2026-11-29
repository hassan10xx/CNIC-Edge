package edu.fast.cnicedge.ui

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
import androidx.activity.compose.LocalActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.geometry.RoundRect
import androidx.compose.ui.graphics.ClipOp
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathMeasure
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.clipPath
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.lifecycle.compose.LifecycleResumeEffect
import androidx.lifecycle.compose.LocalLifecycleOwner
import edu.fast.cnicedge.R
import edu.fast.cnicedge.ScanViewModel
import edu.fast.cnicedge.guideRect

private val CameraBackground = Color(0xFF0B0F0D)

/** The ring traces the guide frame while the app waits for the second passing frame (~0.9 s: one more full check). */
private const val HOLD_RING_MS = 900

private fun hasCameraPermission(context: Context) =
    ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

@Composable
fun CameraScreen(vm: ScanViewModel, onClose: () -> Unit) {
    val context = LocalContext.current
    var granted by remember { mutableStateOf(hasCameraPermission(context)) }
    var denied by rememberSaveable { mutableStateOf(false) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { ok -> granted = ok; denied = !ok }
    LaunchedEffect(Unit) { if (!granted) ask.launch(Manifest.permission.CAMERA) }
    LifecycleResumeEffect(Unit) {  // coming back from the system settings page
        granted = hasCameraPermission(context)
        onPauseOrDispose { }
    }

    // This screen is always dark: keep the display on while scanning and make the system bar icons light.
    val view = LocalView.current
    val window = LocalActivity.current?.window
    DisposableEffect(Unit) {
        view.keepScreenOn = true
        val bars = window?.let { WindowCompat.getInsetsController(it, view) }
        val wasLight = bars?.isAppearanceLightStatusBars ?: false
        bars?.isAppearanceLightStatusBars = false
        bars?.isAppearanceLightNavigationBars = false
        onDispose {
            view.keepScreenOn = false
            bars?.isAppearanceLightStatusBars = wasLight
            bars?.isAppearanceLightNavigationBars = wasLight
        }
    }

    var hasFlash by remember { mutableStateOf(false) }
    var torchOn by remember { mutableStateOf(false) }
    val guidance by vm.guidance.collectAsState()
    val holding = guidance?.holding == true

    CnicEdgeTheme(dark = true) {
        Surface(Modifier.fillMaxSize(), color = CameraBackground, contentColor = Color.White) {
            Column(Modifier.fillMaxSize().safeDrawingPadding(), horizontalAlignment = Alignment.CenterHorizontally) {
                Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp, vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                    IconButton(onClose) { Icon(AppIcons.Close, contentDescription = stringResource(R.string.close)) }
                    Text(stringResource(R.string.camera_title), Modifier.weight(1f), textAlign = TextAlign.Center,
                        style = MaterialTheme.typography.titleMedium)
                    if (granted && hasFlash) {
                        IconButton({ torchOn = !torchOn }, Modifier.background(if (torchOn) Color.White.copy(alpha = 0.2f) else Color.Transparent, CircleShape)) {
                            Icon(AppIcons.Bolt, contentDescription = stringResource(if (torchOn) R.string.torch_off else R.string.torch_on),
                                tint = if (torchOn) PassGreen else Color.White)
                        }
                    } else Spacer(Modifier.size(48.dp))
                }
                if (!granted) PermissionPanel(denied, onAllow = { ask.launch(Manifest.permission.CAMERA) })
                else Scanner(vm, torchOn, holding, onFlashKnown = { hasFlash = it })
            }
        }
    }
}

/** Camera view with the guide frame, the instruction chip under it, and the helper line. */
@Composable
private fun ColumnScope.Scanner(vm: ScanViewModel, torchOn: Boolean, holding: Boolean, onFlashKnown: (Boolean) -> Unit) {
    val ready by vm.ready.collectAsState()
    val guidance by vm.guidance.collectAsState()
    // Exactly the 4:3 analysis frame, in portrait: what the user sees is what the checks see.
    Box(Modifier.padding(horizontal = 12.dp).weight(1f, fill = false).aspectRatio(3f / 4f).clip(RoundedCornerShape(24.dp))) {
        CameraPreview(vm, torchOn, onFlashKnown)
        GuideOverlay(holding)
        guidance?.hud?.let {
            Text(it, Modifier.background(Color.Black.copy(alpha = 0.6f)).padding(8.dp), fontSize = 11.sp,
                lineHeight = 14.sp, fontFamily = FontFamily.Monospace, color = Color.White)
        }
    }
    Spacer(Modifier.height(16.dp))
    val message = stringResource(when {
        !ready -> R.string.getting_ready
        guidance == null -> R.string.live_no_card
        else -> liveMessage(guidance!!.code)
    })
    val chipColor by animateColorAsState(if (holding) PassGreen else Color.White, label = "chip")
    Surface(
        Modifier.padding(horizontal = 24.dp).semantics { liveRegion = LiveRegionMode.Polite },  // TalkBack reads changes
        shape = CircleShape, color = chipColor, contentColor = if (holding) OnPassGreen else Color(0xFF0F172A),
    ) {
        AnimatedContent(message, transitionSpec = { fadeIn(tween(150)) togetherWith fadeOut(tween(100)) }, label = "guidance") {
            Text(it, Modifier.padding(horizontal = 20.dp, vertical = 10.dp), textAlign = TextAlign.Center,
                style = MaterialTheme.typography.titleMedium)
        }
    }
    Spacer(Modifier.height(12.dp))
    Text(stringResource(if (torchOn) R.string.camera_helper_torch else R.string.camera_helper), Modifier.padding(horizontal = 24.dp), textAlign = TextAlign.Center,
        style = MaterialTheme.typography.bodyMedium, color = Color.White.copy(alpha = 0.7f))
    Spacer(Modifier.height(16.dp))
}

/** CameraX preview + analysis, bound while this is on screen. The analysis frames go to the view-model's worker. */
@Composable
private fun CameraPreview(vm: ScanViewModel, torchOn: Boolean, onFlashKnown: (Boolean) -> Unit) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    // COMPATIBLE (TextureView): a SurfaceView would ignore the rounded clip and sit above the overlay
    val previewView = remember {
        PreviewView(context).apply { scaleType = PreviewView.ScaleType.FILL_CENTER; implementationMode = PreviewView.ImplementationMode.COMPATIBLE }
    }
    var camera by remember { mutableStateOf<Camera?>(null) }
    DisposableEffect(owner) {
        var disposed = false
        var provider: ProcessCameraProvider? = null
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (disposed) return@addListener
            val p = future.get().also { provider = it }
            val selector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .setResolutionStrategy(ResolutionStrategy(vm.analysisSize, ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER))
                .build()
            val preview = Preview.Builder().setResolutionSelector(selector).build()
                .also { it.surfaceProvider = previewView.surfaceProvider }
            // KEEP_ONLY_LATEST: frames that arrive while the pipeline is busy are dropped (preview throttling).
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(selector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(vm.analysisExecutor, vm::analyze)
            p.unbindAll()
            camera = p.bindToLifecycle(owner, CameraSelector.DEFAULT_BACK_CAMERA, preview, analysis)
                .also { onFlashKnown(it.cameraInfo.hasFlashUnit()) }
        }, ContextCompat.getMainExecutor(context))
        onDispose {
            disposed = true
            provider?.unbindAll()
        }
    }
    LaunchedEffect(camera, torchOn) {
        camera?.cameraControl?.enableTorch(torchOn)
        vm.torchOn = torchOn  // the glare gate is stricter under the torch
    }
    DisposableEffect(Unit) { onDispose { vm.torchOn = false } }
    AndroidView({ previewView }, Modifier.fillMaxSize())
}

/** Dimmed surround, card-shaped window, corner brackets; while holding, a green line traces the frame. */
@Composable
private fun GuideOverlay(holding: Boolean) {
    val bracketColor by animateColorAsState(if (holding) PassGreen else Color.White, label = "brackets")
    val ring = remember { Animatable(0f) }
    LaunchedEffect(holding) {
        if (holding) ring.animateTo(1f, tween(HOLD_RING_MS, easing = LinearEasing)) else ring.snapTo(0f)
    }
    Canvas(Modifier.fillMaxSize()) {
        val (l, t, r, b) = guideRect(size.width, size.height)
        val rad = 14.dp.toPx()
        val frame = Path().apply { addRoundRect(RoundRect(l, t, r, b, CornerRadius(rad))) }
        clipPath(frame, clipOp = ClipOp.Difference) { drawRect(Color.Black.copy(alpha = 0.55f)) }

        val len = 28.dp.toPx()
        val d = rad * 2
        val brackets = Path().apply {
            moveTo(l, t + len); lineTo(l, t + rad); arcTo(Rect(l, t, l + d, t + d), 180f, 90f, false); lineTo(l + len, t)
            moveTo(r - len, t); lineTo(r - rad, t); arcTo(Rect(r - d, t, r, t + d), 270f, 90f, false); lineTo(r, t + len)
            moveTo(r, b - len); lineTo(r, b - rad); arcTo(Rect(r - d, b - d, r, b), 0f, 90f, false); lineTo(r - len, b)
            moveTo(l + len, b); lineTo(l + rad, b); arcTo(Rect(l, b - d, l + d, b), 90f, 90f, false); lineTo(l, b - len)
        }
        val stroke = Stroke(4.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        drawPath(brackets, bracketColor, style = stroke)

        if (ring.value > 0f) {
            val measure = PathMeasure().apply { setPath(frame, false) }
            val traced = Path()
            measure.getSegment(0f, measure.length * ring.value, traced, true)
            drawPath(traced, PassGreen, style = stroke)
        }
    }
}

@Composable
private fun PermissionPanel(denied: Boolean, onAllow: () -> Unit) {
    val context = LocalContext.current
    Column(Modifier.fillMaxSize().padding(32.dp), verticalArrangement = Arrangement.Center, horizontalAlignment = Alignment.CenterHorizontally) {
        Box(Modifier.size(72.dp).background(Color.White.copy(alpha = 0.1f), CircleShape), contentAlignment = Alignment.Center) {
            Icon(AppIcons.Camera, contentDescription = null, modifier = Modifier.size(34.dp))
        }
        Spacer(Modifier.height(20.dp))
        Text(stringResource(R.string.perm_title), style = MaterialTheme.typography.titleLarge, textAlign = TextAlign.Center)
        Spacer(Modifier.height(8.dp))
        Text(stringResource(R.string.perm_body), style = MaterialTheme.typography.bodyLarge, textAlign = TextAlign.Center,
            color = Color.White.copy(alpha = 0.75f))
        Spacer(Modifier.height(28.dp))
        Button(onAllow, Modifier.fillMaxWidth().heightIn(min = 56.dp), shape = ButtonShape) {
            Text(stringResource(R.string.perm_allow), style = MaterialTheme.typography.titleMedium)
        }
        if (denied) {  // Android stops showing its dialog after repeated denials; the settings page always works
            TextButton({
                context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.fromParts("package", context.packageName, null)))
            }, Modifier.heightIn(min = 48.dp)) { Text(stringResource(R.string.perm_settings)) }
        }
    }
}
