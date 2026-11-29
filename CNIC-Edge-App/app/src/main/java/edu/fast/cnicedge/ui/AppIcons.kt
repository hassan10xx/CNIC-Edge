package edu.fast.cnicedge.ui

import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.PathBuilder
import androidx.compose.ui.graphics.vector.path
import androidx.compose.ui.unit.dp

/** The app's own outline icons (24 dp grid, 2 dp round strokes), so no icon library has to be bundled. */
object AppIcons {
    private fun icon(name: String, block: ImageVector.Builder.() -> Unit) =
        ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f).apply(block).build()

    private fun ImageVector.Builder.stroke(d: PathBuilder.() -> Unit) = path(
        stroke = SolidColor(Color.Black), strokeLineWidth = 2f,
        strokeLineCap = StrokeCap.Round, strokeLineJoin = StrokeJoin.Round, pathBuilder = d,
    )

    private fun PathBuilder.circle(cx: Float, cy: Float, r: Float) {
        moveTo(cx + r, cy)
        arcToRelative(r, r, 0f, true, true, -2 * r, 0f)
        arcToRelative(r, r, 0f, true, true, 2 * r, 0f)
        close()
    }

    private fun PathBuilder.roundRect(l: Float, t: Float, r: Float, b: Float, rad: Float) {
        moveTo(l + rad, t)
        horizontalLineTo(r - rad); arcToRelative(rad, rad, 0f, false, true, rad, rad)
        verticalLineTo(b - rad); arcToRelative(rad, rad, 0f, false, true, -rad, rad)
        horizontalLineTo(l + rad); arcToRelative(rad, rad, 0f, false, true, -rad, -rad)
        verticalLineTo(t + rad); arcToRelative(rad, rad, 0f, false, true, rad, -rad)
        close()
    }

    val Close = icon("close") { stroke { moveTo(6f, 6f); lineTo(18f, 18f); moveTo(18f, 6f); lineTo(6f, 18f) } }

    val Check = icon("check") { stroke { moveTo(5f, 12.5f); lineTo(10f, 17.5f); lineTo(19f, 7.5f) } }

    val Alert = icon("alert") {
        stroke { circle(12f, 12f, 9f); moveTo(12f, 7.5f); verticalLineTo(13f); moveTo(12f, 16.5f); verticalLineTo(16.6f) }
    }

    val Camera = icon("camera") {
        stroke {
            moveTo(5f, 8f); horizontalLineTo(8f); lineTo(9.5f, 6f); horizontalLineTo(14.5f); lineTo(16f, 8f); horizontalLineTo(19f)
            arcToRelative(1f, 1f, 0f, false, true, 1f, 1f); verticalLineTo(18f)
            arcToRelative(1f, 1f, 0f, false, true, -1f, 1f); horizontalLineTo(5f)
            arcToRelative(1f, 1f, 0f, false, true, -1f, -1f); verticalLineTo(9f)
            arcToRelative(1f, 1f, 0f, false, true, 1f, -1f); close()
            circle(12f, 13.5f, 3f)
        }
    }

    val Photo = icon("photo") {
        stroke {
            roundRect(4f, 5f, 20f, 19f, 2f)
            circle(9f, 10f, 1.5f)
            moveTo(4.5f, 17f); lineTo(9.5f, 12.5f); lineTo(13f, 15.5f); lineTo(15.5f, 13.5f); lineTo(19.5f, 17f)
        }
    }

    val Bolt = icon("bolt") {
        stroke { moveTo(13f, 3f); lineTo(6f, 13.5f); horizontalLineTo(11.5f); lineTo(10.5f, 21f); lineTo(18f, 10.5f); horizontalLineTo(12.5f); close() }
    }

    val Shield = icon("shield") {
        stroke {
            moveTo(12f, 3f); lineTo(19f, 5.5f); verticalLineTo(11f)
            curveTo(19f, 15.5f, 16f, 19f, 12f, 21f); curveTo(8f, 19f, 5f, 15.5f, 5f, 11f); verticalLineTo(5.5f); close()
            moveTo(9f, 11.8f); lineTo(11.2f, 14f); lineTo(15.2f, 9.8f)
        }
    }

    val Sun = icon("sun") {
        stroke {
            circle(12f, 12f, 3.5f)
            moveTo(12f, 3f); verticalLineTo(5f); moveTo(12f, 19f); verticalLineTo(21f)
            moveTo(3f, 12f); horizontalLineTo(5f); moveTo(19f, 12f); horizontalLineTo(21f)
            moveTo(5.6f, 5.6f); lineTo(7f, 7f); moveTo(17f, 17f); lineTo(18.4f, 18.4f)
            moveTo(18.4f, 5.6f); lineTo(17f, 7f); moveTo(7f, 17f); lineTo(5.6f, 18.4f)
        }
    }

    /** An ID card: outline, photo, two text lines. */
    val IdCard = icon("id card") {
        stroke {
            roundRect(3f, 6f, 21f, 18f, 2f)
            roundRect(6f, 9f, 10f, 14f, 0.5f)
            moveTo(13f, 10f); horizontalLineTo(18f); moveTo(13f, 13.5f); horizontalLineTo(16.5f)
        }
    }

    /** Four corner brackets: "fill the frame". */
    val Frame = icon("frame") {
        stroke {
            moveTo(4f, 9f); verticalLineTo(5f); horizontalLineTo(8f)
            moveTo(16f, 5f); horizontalLineTo(20f); verticalLineTo(9f)
            moveTo(20f, 15f); verticalLineTo(19f); horizontalLineTo(16f)
            moveTo(8f, 19f); horizontalLineTo(4f); verticalLineTo(15f)
        }
    }
}
