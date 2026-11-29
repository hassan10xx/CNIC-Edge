package edu.fast.cnicedge.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

// Design tokens (APP_REDESIGN_PLAN.md): Pakistan green on white, with a dark scheme that follows the phone.
// Screens read MaterialTheme.colorScheme only; no colours are hard-coded in them except on the camera view.

/** "All checks pass" green on the always-dark camera screen. */
val PassGreen = Color(0xFF4ADE80)
val OnPassGreen = Color(0xFF052E16)

private val LightColors = lightColorScheme(
    primary = Color(0xFF0B6B3A), onPrimary = Color.White,
    primaryContainer = Color(0xFFE3F1E9), onPrimaryContainer = Color(0xFF0B4F2C),
    secondary = Color(0xFF475569), onSecondary = Color.White,
    background = Color(0xFFF7FAF8), onBackground = Color(0xFF0F172A),
    surface = Color.White, onSurface = Color(0xFF0F172A),
    surfaceVariant = Color(0xFFEEF3F0), onSurfaceVariant = Color(0xFF475569),
    outline = Color(0xFF94A3B8), outlineVariant = Color(0xFFD5DED9),
    error = Color(0xFFDC2626), onError = Color.White,
    errorContainer = Color(0xFFFEE2E2), onErrorContainer = Color(0xFF7F1D1D),
)

private val DarkColors = darkColorScheme(
    primary = PassGreen, onPrimary = OnPassGreen,
    primaryContainer = Color(0xFF14432A), onPrimaryContainer = Color(0xFFBBF7D0),
    secondary = Color(0xFFA7B5AD), onSecondary = Color(0xFF0F1512),
    background = Color(0xFF0F1512), onBackground = Color(0xFFF1F5F3),
    surface = Color(0xFF17201B), onSurface = Color(0xFFF1F5F3),
    surfaceVariant = Color(0xFF1F2B24), onSurfaceVariant = Color(0xFFA7B5AD),
    outline = Color(0xFF6B7C72), outlineVariant = Color(0xFF2A362F),
    error = Color(0xFFF87171), onError = Color(0xFF450A0A),
    errorContainer = Color(0xFF7F1D1D), onErrorContainer = Color(0xFFFECACA),
)

@Composable
fun CnicEdgeTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (dark) DarkColors else LightColors, content = content)
}
