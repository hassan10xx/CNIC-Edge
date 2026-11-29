package edu.fast.cnicedge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptureLogicTest {
    @Test
    fun holdSteadyNeedsTwoPassingFramesInARow() {
        val hold = HoldSteady()
        assertFalse(hold.onFrame(true))   // first pass: hold steady
        assertFalse(hold.onFrame(false))  // lost it: start again
        assertFalse(hold.onFrame(true))
        assertTrue(hold.onFrame(true))    // second pass in a row: capture
        hold.reset()
        assertEquals(0, hold.streak)
    }

    @Test
    fun guideFrameSitsWhereTheGatesAcceptACard() {
        val w = 1200f
        val h = 1600f  // the 4:3 analysis frame, shown in portrait
        val (l, t, r, b) = guideRect(w, h)
        assertEquals(CARD_ASPECT, (r - l) / (b - t), 1e-3f)
        val fill = (r - l) * (b - t) / (w * h)  // a card exactly on the guide frame
        assertTrue(fill > Config.LIVE_FILL_MIN && fill < Config.GUIDE_BOX_TARGET_FILL_MAX)
        assertTrue(fill * 0.85f * 0.85f > Config.LIVE_FILL_MIN)  // a card 15 % smaller than the frame still passes
        assertTrue(l / w > Config.EDGE_MARGIN_PCT && t / h > Config.EDGE_MARGIN_PCT)  // not CUT_OFF
        assertEquals(w / 2, (l + r) / 2, 0.5f)  // centred, like the centring gate
        assertEquals(h / 2, (t + b) / 2, 0.5f)
    }
}
