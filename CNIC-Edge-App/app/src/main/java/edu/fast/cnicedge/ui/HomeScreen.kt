package edu.fast.cnicedge.ui

import androidx.annotation.StringRes
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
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
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import edu.fast.cnicedge.R

val ButtonShape = RoundedCornerShape(16.dp)

@Composable
fun HomeScreen(loadFailed: Boolean, onCamera: () -> Unit, onGallery: () -> Unit) {
    val scheme = MaterialTheme.colorScheme
    Surface(Modifier.fillMaxSize(), color = scheme.background) {
        Column(Modifier.fillMaxSize().safeDrawingPadding()) {
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 24.dp)) {
                Spacer(Modifier.height(12.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(AppIcons.Shield, contentDescription = null, tint = scheme.primary, modifier = Modifier.size(26.dp))
                    Spacer(Modifier.width(8.dp))
                    Text(stringResource(R.string.app_name), style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold, color = scheme.primary)
                }
                Spacer(Modifier.height(24.dp))
                Text(stringResource(R.string.home_title), style = MaterialTheme.typography.headlineLarge, fontWeight = FontWeight.Bold)
                Spacer(Modifier.height(8.dp))
                Text(stringResource(R.string.home_sub), style = MaterialTheme.typography.bodyLarge, color = scheme.onSurfaceVariant)
                Spacer(Modifier.height(20.dp))
                IdCardIllustration(Modifier.widthIn(max = 250.dp).fillMaxWidth().align(Alignment.CenterHorizontally))
                Spacer(Modifier.height(20.dp))
                Text(stringResource(R.string.tips_title), style = MaterialTheme.typography.titleSmall, color = scheme.onSurfaceVariant)
                Spacer(Modifier.height(4.dp))
                Tip(AppIcons.Sun, R.string.tip_light)
                Tip(AppIcons.IdCard, R.string.tip_flat)
                Tip(AppIcons.Frame, R.string.tip_fill)
                Spacer(Modifier.height(16.dp))
            }
            Column(Modifier.padding(horizontal = 24.dp, vertical = 16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                if (loadFailed) Text(stringResource(R.string.load_failed), color = scheme.error, style = MaterialTheme.typography.bodyMedium)
                Button(onCamera, Modifier.fillMaxWidth().heightIn(min = 56.dp), enabled = !loadFailed, shape = ButtonShape) {
                    Icon(AppIcons.Camera, contentDescription = null, modifier = Modifier.size(22.dp))
                    Spacer(Modifier.width(10.dp))
                    Text(stringResource(R.string.scan_camera), style = MaterialTheme.typography.titleMedium)
                }
                OutlinedButton(onGallery, Modifier.fillMaxWidth().heightIn(min = 56.dp), enabled = !loadFailed, shape = ButtonShape) {
                    Icon(AppIcons.Photo, contentDescription = null, modifier = Modifier.size(22.dp))
                    Spacer(Modifier.width(10.dp))
                    Text(stringResource(R.string.choose_gallery), style = MaterialTheme.typography.titleMedium)
                }
            }
        }
    }
}

@Composable
private fun Tip(icon: ImageVector, @StringRes text: Int) {
    val scheme = MaterialTheme.colorScheme
    Row(Modifier.padding(vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(40.dp).background(scheme.primaryContainer, CircleShape), contentAlignment = Alignment.Center) {
            Icon(icon, contentDescription = null, tint = scheme.onPrimaryContainer, modifier = Modifier.size(22.dp))
        }
        Spacer(Modifier.width(14.dp))
        Text(stringResource(text), style = MaterialTheme.typography.bodyLarge)
    }
}
