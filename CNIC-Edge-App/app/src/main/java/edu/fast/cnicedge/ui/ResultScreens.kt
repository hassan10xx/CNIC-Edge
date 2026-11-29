package edu.fast.cnicedge.ui

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import edu.fast.cnicedge.Config
import edu.fast.cnicedge.Outcome
import edu.fast.cnicedge.R
import kotlinx.coroutines.delay

/** Shown while the capture phase runs (and for at least ScanViewModel's MIN_PROCESSING_MS). */
@Composable
fun ProcessingScreen() {
    val scheme = MaterialTheme.colorScheme
    val steps = listOf(R.string.step_straighten, R.string.step_layout, R.string.step_fields)
    var done by remember { mutableIntStateOf(0) }  // steps ticked so far; the last one stays "in progress"
    LaunchedEffect(Unit) {
        repeat(steps.size - 1) { delay(380); done++ }
    }
    Surface(Modifier.fillMaxSize(), color = scheme.background) {
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(32.dp), verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally) {
            Box(Modifier.size(104.dp), contentAlignment = Alignment.Center) {
                CircularProgressIndicator(Modifier.fillMaxSize(), strokeWidth = 5.dp, trackColor = scheme.primaryContainer)
                Icon(AppIcons.IdCard, contentDescription = null, tint = scheme.primary, modifier = Modifier.size(44.dp))
            }
            Spacer(Modifier.height(28.dp))
            Text(stringResource(R.string.processing_title), style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(20.dp))
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                steps.forEachIndexed { i, text ->
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        if (i < done) Icon(AppIcons.Check, contentDescription = null, tint = scheme.primary, modifier = Modifier.size(20.dp))
                        else Box(Modifier.size(20.dp), contentAlignment = Alignment.Center) {
                            Box(Modifier.size(8.dp).background(if (i == done) scheme.primary else scheme.outlineVariant, CircleShape))
                        }
                        Spacer(Modifier.width(12.dp))
                        Text(stringResource(text), style = MaterialTheme.typography.bodyLarge,
                            color = if (i <= done) scheme.onBackground else scheme.onSurfaceVariant)
                    }
                }
            }
        }
    }
}

/**
 * Verdict after a capture or a gallery photo. [primary] is the main button's action (done / try again / choose
 * another photo); [secondary] the quieter one under it.
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ResultScreen(outcome: Outcome, onPrimary: () -> Unit, onSecondary: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    val ok = outcome.verified
    // Fields missing while the glare model saw glare on the card: the glare is the likely reason, so say that.
    val glareSuspect = !ok && outcome.missing.isNotEmpty() && (outcome.glare ?: 0.0) >= Config.GLARE_SUSPECT_FLOOR
    Surface(Modifier.fillMaxSize(), color = scheme.background) {
        Column(Modifier.fillMaxSize().safeDrawingPadding()) {
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 24.dp),
                horizontalAlignment = Alignment.CenterHorizontally) {
                Spacer(Modifier.height(24.dp))
                StatusBadge(if (ok) AppIcons.Check else AppIcons.Alert, if (ok) scheme.primary else scheme.errorContainer,
                    if (ok) scheme.onPrimary else scheme.onErrorContainer)
                Spacer(Modifier.height(16.dp))
                Text(
                    stringResource(when {
                        ok -> R.string.result_verified
                        glareSuspect -> R.string.result_glare_title
                        outcome.fromGallery && outcome.code != "NON_CNIC" -> R.string.photo_failed_title
                        else -> R.string.result_failed_title
                    }),
                    style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, textAlign = TextAlign.Center,
                )
                Spacer(Modifier.height(6.dp))
                if (ok) {
                    Text(stringResource(if (outcome.cardType == "smart") R.string.card_smart else R.string.card_legacy),
                        style = MaterialTheme.typography.bodyLarge, color = scheme.onSurfaceVariant, textAlign = TextAlign.Center)
                } else {
                    val missing = outcome.missing.map { stringResource(fieldLabel(it)) }
                    val reason = when {
                        missing.isNotEmpty() -> stringResource(R.string.missing_fields, missing.joinToString(", ")) + " " +
                            stringResource(if (glareSuspect) R.string.glare_hint else R.string.missing_hint)
                        photoMessage(outcome.code) != 0 -> stringResource(photoMessage(outcome.code))
                        else -> stringResource(R.string.missing_hint)
                    }
                    Text(reason, style = MaterialTheme.typography.bodyLarge, color = scheme.onSurfaceVariant, textAlign = TextAlign.Center)
                }
                outcome.image?.let { bitmap ->
                    Spacer(Modifier.height(20.dp))
                    Image(
                        bitmap.asImageBitmap(), contentDescription = stringResource(R.string.card_image), contentScale = ContentScale.Fit,
                        modifier = Modifier.widthIn(max = 240.dp).fillMaxWidth().aspectRatio(bitmap.width.toFloat() / bitmap.height)
                            .clip(RoundedCornerShape(16.dp)).border(1.dp, scheme.outlineVariant, RoundedCornerShape(16.dp)),
                    )
                }
                if (ok && outcome.present.isNotEmpty()) {
                    Spacer(Modifier.height(20.dp))
                    Text(stringResource(R.string.found_title), Modifier.fillMaxWidth(), style = MaterialTheme.typography.titleSmall,
                        color = scheme.onSurfaceVariant)
                    Spacer(Modifier.height(8.dp))
                    FlowRow(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        outcome.present.forEach { field ->
                            Row(Modifier.background(scheme.primaryContainer, CircleShape).padding(horizontal = 10.dp, vertical = 5.dp),
                                verticalAlignment = Alignment.CenterVertically) {
                                Icon(AppIcons.Check, contentDescription = null, tint = scheme.onPrimaryContainer, modifier = Modifier.size(12.dp))
                                Spacer(Modifier.width(5.dp))
                                Text(stringResource(fieldLabel(field)), style = MaterialTheme.typography.labelMedium, color = scheme.onPrimaryContainer)
                            }
                        }
                    }
                }
                Spacer(Modifier.height(16.dp))
            }
            Column(Modifier.padding(horizontal = 24.dp, vertical = 16.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                Button(onPrimary, Modifier.fillMaxWidth().heightIn(min = 56.dp), shape = ButtonShape) {
                    Text(stringResource(when {
                        ok -> R.string.done
                        outcome.fromGallery -> R.string.choose_another
                        else -> R.string.try_again
                    }), style = MaterialTheme.typography.titleMedium)
                }
                TextButton(onSecondary, Modifier.heightIn(min = 48.dp)) {
                    Text(stringResource(when {
                        ok -> R.string.scan_another
                        outcome.fromGallery -> R.string.use_camera
                        else -> R.string.back_home
                    }), style = MaterialTheme.typography.titleSmall)
                }
            }
        }
    }
}

/** The round check / alert mark; it springs in once. */
@Composable
private fun StatusBadge(icon: ImageVector, background: Color, tint: Color) {
    val still = reducedMotion()
    val scale = remember { Animatable(if (still) 1f else 0.6f) }
    LaunchedEffect(Unit) { scale.animateTo(1f, spring(dampingRatio = Spring.DampingRatioMediumBouncy, stiffness = Spring.StiffnessMediumLow)) }
    Box(Modifier.size(60.dp).scale(scale.value).background(background, CircleShape), contentAlignment = Alignment.Center) {
        Icon(icon, contentDescription = null, tint = tint, modifier = Modifier.size(32.dp))
    }
}
