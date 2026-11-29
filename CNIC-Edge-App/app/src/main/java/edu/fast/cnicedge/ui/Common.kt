package edu.fast.cnicedge.ui

import android.provider.Settings
import androidx.annotation.StringRes
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import edu.fast.cnicedge.CARD_ASPECT
import edu.fast.cnicedge.R

/** Guidance on the camera screen for a live gate code (FR5: one message per code). */
@StringRes
fun liveMessage(code: String): Int = when (code) {
    "BACK_FACE" -> R.string.live_back_face
    "CUT_OFF" -> R.string.live_cut_off
    "TOO_FAR" -> R.string.live_too_far
    "TOO_CLOSE" -> R.string.live_too_close
    "TILTED" -> R.string.live_tilted
    "NOT_CENTERED" -> R.string.live_not_centered
    "GLARE" -> R.string.live_glare
    "DARK" -> R.string.live_dark
    "BRIGHT" -> R.string.live_bright
    "OCCLUDED" -> R.string.live_occluded
    "BLUR" -> R.string.live_blur
    "LOW_RES" -> R.string.live_low_res
    "UPSCALED", "RESAMPLED" -> R.string.live_upscaled
    "PASS" -> R.string.hold_steady
    else -> R.string.live_no_card  // NO_CARD
}

/** The same codes worded for a photo chosen from the gallery; 0 = no message of its own. */
@StringRes
fun photoMessage(code: String): Int = when (code) {
    "NO_CARD" -> R.string.photo_no_card
    "BACK_FACE" -> R.string.photo_back_face
    "CUT_OFF" -> R.string.photo_cut_off
    "TOO_FAR" -> R.string.photo_too_far
    "TOO_CLOSE" -> R.string.photo_too_close
    "TILTED" -> R.string.photo_tilted
    "NOT_CENTERED" -> R.string.photo_not_centered
    "GLARE" -> R.string.photo_glare
    "DARK" -> R.string.photo_dark
    "BRIGHT" -> R.string.photo_bright
    "OCCLUDED" -> R.string.photo_occluded
    "BLUR" -> R.string.photo_blur
    "LOW_RES" -> R.string.photo_low_res
    "UPSCALED", "RESAMPLED" -> R.string.photo_upscaled
    "UNREADABLE" -> R.string.photo_unreadable
    "LOAD_FAILED" -> R.string.load_failed
    else -> 0  // NON_CNIC: the result screen lists the missing fields instead
}

/** Display name of a Stage 1 class (the names embedded in the model file). */
@StringRes
fun fieldLabel(name: String): Int = when (name) {
    "name" -> R.string.field_name
    "fname" -> R.string.field_fname
    "gender" -> R.string.field_gender
    "country" -> R.string.field_country
    "id" -> R.string.field_id
    "bdate" -> R.string.field_bdate
    "idate" -> R.string.field_idate
    "edate" -> R.string.field_edate
    "picture" -> R.string.field_picture
    "signature" -> R.string.field_signature
    "nadra_logo" -> R.string.field_nadra_logo
    "pak_logo" -> R.string.field_pak_logo
    else -> R.string.field_header  // CNIC-HHMI
}

/** True when the user turned animations off in Android's accessibility / developer settings. */
@Composable
fun reducedMotion(): Boolean {
    val context = LocalContext.current
    return remember { Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f) == 0f }
}

/** The home screen's picture: a stylised ID card with a scan line moving over it. Drawn, so it needs no image file. */
@Composable
fun IdCardIllustration(modifier: Modifier = Modifier) {
    val scheme = MaterialTheme.colorScheme
    val scanAt = if (reducedMotion()) 0.5f else {
        val transition = rememberInfiniteTransition(label = "scan")
        transition.animateFloat(
            0.1f, 0.9f, infiniteRepeatable(tween(2200, easing = FastOutSlowInEasing), RepeatMode.Reverse), label = "scanLine",
        ).value
    }
    Canvas(modifier.aspectRatio(CARD_ASPECT)) {
        val w = size.width
        val h = size.height
        val radius = CornerRadius(h * 0.08f)
        val ink = scheme.primary.copy(alpha = 0.28f)
        drawRoundRect(scheme.primaryContainer, cornerRadius = radius)
        drawRoundRect(scheme.outlineVariant, cornerRadius = radius, style = Stroke(1.5f * density))
        // header band, photo, text lines, signature stroke
        drawRoundRect(ink, Offset(w * 0.07f, h * 0.11f), Size(w * 0.5f, h * 0.07f), CornerRadius(h * 0.035f))
        drawCircle(ink, h * 0.06f, Offset(w * 0.88f, h * 0.145f))
        drawRoundRect(ink, Offset(w * 0.07f, h * 0.30f), Size(w * 0.24f, h * 0.48f), CornerRadius(h * 0.04f))
        for ((i, len) in listOf(0.46f, 0.34f, 0.40f, 0.26f).withIndex()) {
            drawRoundRect(ink, Offset(w * 0.38f, h * (0.32f + i * 0.13f)), Size(w * len, h * 0.055f), CornerRadius(h * 0.03f))
        }
        drawLine(ink, Offset(w * 0.62f, h * 0.86f), Offset(w * 0.9f, h * 0.86f), 2f * density, StrokeCap.Round)
        // scan line with a soft trail above it
        val y = h * scanAt
        val trailTop = (y - h * 0.16f).coerceAtLeast(h * 0.08f)  // stays below the rounded top corners
        drawRect(
            Brush.verticalGradient(listOf(Color.Transparent, scheme.primary.copy(alpha = 0.18f)), trailTop, y),
            Offset(0f, trailTop), Size(w, y - trailTop),
        )
        drawLine(scheme.primary, Offset(w * 0.02f, y), Offset(w * 0.98f, y), 2.5f * density, StrokeCap.Round)
    }
}
