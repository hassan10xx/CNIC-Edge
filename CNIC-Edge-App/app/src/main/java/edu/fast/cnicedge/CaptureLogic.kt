package edu.fast.cnicedge

/** ID-1 card, width / height. */
const val CARD_ASPECT = 1.586f

/** Width of the on-screen guide frame as a fraction of the camera view. The live size gate accepts a card from 65 %
 *  of the view width (Config.LIVE_FILL_MIN) up to the cut-off margin at 97 % (EDGE_MARGIN_PCT), so the frame sits in
 *  the middle: a card may be about a fifth smaller or larger than the frame and still pass. */
const val GUIDE_WIDTH_FRAC = 0.80f

/** Guide frame inside a camera view of viewW x viewH px: (left, top, right, bottom), centred like the centring gate. */
fun guideRect(viewW: Float, viewH: Float): FloatArray {
    val w = viewW * GUIDE_WIDTH_FRAC
    val h = w / CARD_ASPECT
    val left = (viewW - w) / 2
    val top = (viewH - h) / 2
    return floatArrayOf(left, top, left + w, top + h)
}

/** Auto-capture rule ("hold steady"): capture the [needed]-th consecutive frame that passes every live gate, so one
 *  lucky frame is not enough. The captured frame has itself passed all gates. */
class HoldSteady(private val needed: Int = 2) {
    var streak = 0
        private set

    /** Feed one evaluated frame; true = capture this frame. */
    fun onFrame(pass: Boolean): Boolean {
        streak = if (pass) streak + 1 else 0
        return streak >= needed
    }

    fun reset() {
        streak = 0
    }
}
