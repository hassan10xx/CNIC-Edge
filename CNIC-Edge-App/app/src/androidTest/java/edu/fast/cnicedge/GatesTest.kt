package edu.fast.cnicedge

import androidx.test.platform.app.InstrumentationRegistry
import com.google.ai.edge.litert.Environment
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Test
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.cos
import kotlin.math.min
import kotlin.math.sin

// D5 gate unit tests: every non-neural gate in Gates.kt on synthetic inputs with a known answer. They run on the phone
// (gradlew connectedReleaseAndroidTest) because OpenCV's native library ships for Android only.

private const val W = 960  // the work frame the gates see: a 1600 x 1200 camera frame scaled to WORKING_MAX_DIM
private const val H = 720

/** A card of w x h px centred at (cx, cy), turned deg degrees clockwise on screen; corners tl, tr, br, bl. */
private fun card(w: Double = 600.0, h: Double = w / CARD_ASPECT, cx: Double = W / 2.0, cy: Double = H / 2.0, deg: Double = 0.0): Quad {
    val c = cos(Math.toRadians(deg))
    val s = sin(Math.toRadians(deg))
    return listOf(-w / 2 to -h / 2, w / 2 to -h / 2, w / 2 to h / 2, -w / 2 to h / 2)
        .map { (x, y) -> Point(cx + x * c - y * s, cy + x * s + y * c) }.toTypedArray()
}

/** The 0/1 segmentation mask Stage 0 would return for quad q. */
private fun maskOf(q: Quad, w: Int = W, h: Int = H): Mat = Mat.zeros(h, w, CvType.CV_8UC1).also {
    Imgproc.fillConvexPoly(it, MatOfPoint(*q.map { p -> Point(Math.round(p.x).toDouble(), Math.round(p.y).toDouble()) }.toTypedArray()), Scalar(1.0))
}

/** Gray noise containing only spatial frequencies up to band x the gate's largest ring radius (built in the
 *  frequency domain), so its true effective resolution is known: the FFT gate should measure ~band. */
private fun bandLimitedGray(rows: Int, cols: Int, band: Double): Mat {
    val noise = Mat(rows, cols, CvType.CV_32F)
    Core.setRNGSeed(7)
    Core.randn(noise, 0.0, 1.0)
    val spec = Mat()
    Core.dft(noise, spec, Core.DFT_COMPLEX_OUTPUT)
    val v = FloatArray(rows * cols * 2).also { spec.get(0, 0, it) }
    val keep = band * min(rows / 2, cols / 2)
    for (u in 0 until rows) for (x in 0 until cols) {
        val du = min(u, rows - u).toDouble()
        val dx = min(x, cols - x).toDouble()
        if (du * du + dx * dx > keep * keep) { v[2 * (u * cols + x)] = 0f; v[2 * (u * cols + x) + 1] = 0f }
    }
    spec.put(0, 0, v)
    val img = Mat()
    Core.idft(spec, img, Core.DFT_REAL_OUTPUT or Core.DFT_SCALE)
    val out = Mat()
    Core.normalize(img, out, 0.0, 255.0, Core.NORM_MINMAX, CvType.CV_8U)
    return out
}

private fun std(gray: Mat): Double {
    val mean = MatOfDouble()
    val sd = MatOfDouble()
    Core.meanStdDev(gray, mean, sd)
    return sd.get(0, 0)[0]
}

private fun assertPoint(expected: Point, actual: Point, tol: Double) {
    assertEquals("x of $actual vs $expected", expected.x, actual.x, tol)
    assertEquals("y of $actual vs $expected", expected.y, actual.y, tol)
}

class GatesTest {
    companion object {
        @BeforeClass @JvmStatic
        fun loadOpenCv() = assertTrue("OpenCV native library", OpenCVLoader.initLocal())
    }

    // ---------------- geometry: corners and the quad sanity gate ----------------

    @Test fun orderCornersSortsAnyInputOrder() {
        val q = card(deg = 7.0)
        val got = orderCorners(listOf(q[2], q[0], q[3], q[1]))
        for (i in 0..3) assertPoint(q[i], got[i], 1e-3)
    }

    @Test fun fitQuadCornersRecoversARotatedCardFromItsMask() {
        val q = card(deg = 8.0)
        val (got, source) = fitQuadCorners(maskOf(q), null)
        assertEquals("line_intersect", source)
        for (i in 0..3) assertPoint(q[i], got!![i], 2.0)
    }

    @Test fun fitQuadCornersFallsBackToTheBoxWhenTheMaskIsEmpty() {
        val empty = Mat.zeros(H, W, CvType.CV_8UC1)
        val (q, source) = fitQuadCorners(empty, doubleArrayOf(100.0, 50.0, 700.0, 430.0))
        assertEquals("bbox_fallback", source)
        assertPoint(Point(100.0, 50.0), q!![0], 0.0)
        assertPoint(Point(700.0, 430.0), q[2], 0.0)
        assertEquals(null to "none", fitQuadCorners(empty, null))
    }

    @Test fun sanityGateAcceptsAPlausibleCard() {
        assertNull(sanityGate(card(), W, H))
        assertNull(sanityGate(orderCorners(card(deg = 85.0).toList()), W, H))  // held sideways is still a card
    }

    @Test fun sanityGateRejectsImplausibleQuads() {
        val q = card()
        assertEquals("no corners / not 4 points", sanityGate(null, W, H))
        assertEquals("not convex", sanityGate(arrayOf(q[0], q[1], q[3], q[2]), W, H))  // bow-tie
        assertTrue(sanityGate(card(w = 150.0), W, H)!!.startsWith("area too small"))  // 2 % of the frame < 3 %
        assertTrue(sanityGate(card(w = 600.0, h = 80.0), W, H)!!.startsWith("aspect"))  // 7.5 : 1 strip
        val topBottom = arrayOf(Point(100.0, 100.0), Point(700.0, 0.0), Point(700.0, 600.0), Point(100.0, 500.0))
        assertEquals("top/bottom not parallel", sanityGate(topBottom, W, H))  // edges 19 deg apart > 12
        val leftRight = arrayOf(Point(100.0, 100.0), Point(500.0, 100.0), Point(600.0, 700.0), Point(0.0, 700.0))
        assertEquals("left/right not parallel", sanityGate(leftRight, W, H))
    }

    // ---------------- geometry: CUT_OFF, TILTED, TOO_FAR / TOO_CLOSE, NOT_CENTERED ----------------

    @Test fun cutOffFlagsACardInsideTheEdgeMargin() {
        assertFalse(checkCutOff(card(), W, H))
        assertTrue(checkCutOff(card(cx = 300.0 + 10.0), W, H))   // left edge at x = 10 < 1.5 % of 960 = 14.4
        assertFalse(checkCutOff(card(cx = 300.0 + 20.0), W, H))  // x = 20: inside the frame
        assertTrue(checkCutOff(card(cy = 189.0 - 30.0), W, H))   // top edge above the frame
    }

    @Test fun tiltIsTheCardAngleFromTheNearestRightAngle() {
        assertEquals(0.0, tiltDeg(card()), 1e-6)
        assertEquals(10.0, tiltDeg(card(deg = 10.0)), 1e-6)  // below MAX_TILT_DEG 13: passes
        assertTrue(tiltDeg(card(deg = 20.0)) > Config.MAX_TILT_DEG)  // TILTED
        assertEquals(5.0, tiltDeg(orderCorners(card(deg = 85.0).toList())), 1e-3)  // sideways card: 5 deg off, not 85
    }

    @Test fun perspectiveFlagsAStronglyKeystonedCard() {
        fun trapezoid(top: Double, bottom: Double) =
            arrayOf(Point(480 - top / 2, 200.0), Point(480 + top / 2, 200.0), Point(480 + bottom / 2, 520.0), Point(480 - bottom / 2, 520.0))
        assertFalse(perspectiveRatioBad(card()))
        assertFalse(perspectiveRatioBad(trapezoid(600.0, 700.0)))  // top edge 14 % shorter: allowed
        assertTrue(perspectiveRatioBad(trapezoid(400.0, 700.0)))   // 43 % > PERSPECTIVE_RATIO_TOL 30 %
    }

    @Test fun fillRatioIsTheMaskShareOfTheFrame() {
        val w = W * GUIDE_WIDTH_FRAC.toDouble()  // a card exactly on the on-screen guide frame
        val fill = fillRatioGuide(maskOf(card(w = w)), W, H)
        assertEquals(w * (w / CARD_ASPECT) / (W * H), fill, 0.005)
        assertTrue(fill > Config.LIVE_FILL_MIN && fill < Config.GUIDE_BOX_TARGET_FILL_MAX)
        assertTrue(fillRatioGuide(maskOf(card(w = 300.0)), W, H) < Config.LIVE_FILL_MIN)  // TOO_FAR
        assertTrue(fillRatioGuide(Mat(H, W, CvType.CV_8UC1, Scalar(1.0)), W, H) > Config.GUIDE_BOX_TARGET_FILL_MAX)  // TOO_CLOSE
    }

    @Test fun notCenteredAllowsAFifthOfTheFrame() {
        assertFalse(notCenteredGuide(card(), W, H))
        assertFalse(notCenteredGuide(card(cx = W / 2.0 + 0.15 * W), W, H))
        assertTrue(notCenteredGuide(card(w = 300.0, cy = H / 2.0 + 0.25 * H), W, H))
    }

    // ---------------- rectification and the photometric gates ----------------

    @Test fun rectifyWarpsTheCardOutAtItsNativeSize() {
        val scale = 1600.0 / W
        val q = card(deg = 9.0)
        val big = q.map { Point(it.x * scale, it.y * scale) }
        val orig = Mat(1200, 1600, CvType.CV_8UC3, Scalar(0.0, 0.0, 0.0))
        Imgproc.fillConvexPoly(orig, MatOfPoint(*big.toTypedArray()), Scalar(255.0, 255.0, 255.0))
        val (tl, tr, _, bl) = big  // a red dot 15 % in from the top-left corner along both card edges
        val dot = Point(tl.x + 0.15 * (tr.x - tl.x) + 0.15 * (bl.x - tl.x), tl.y + 0.15 * (tr.y - tl.y) + 0.15 * (bl.y - tl.y))
        Imgproc.circle(orig, dot, 20, Scalar(0.0, 0.0, 255.0), -1)
        val out = rectifyCardNative(orig, q, scale)
        assertEquals(600 * scale, out.cols().toDouble(), 2.0)
        assertEquals(600 / CARD_ASPECT * scale, out.rows().toDouble(), 2.0)
        assertArrayEquals(doubleArrayOf(0.0, 0.0, 255.0), out.get((0.15 * out.rows()).toInt(), (0.15 * out.cols()).toInt()), 40.0)
        assertArrayEquals(doubleArrayOf(255.0, 255.0, 255.0), out.get(out.rows() / 2, out.cols() / 2), 1.0)
    }

    @Test fun lightingGateUsesMeanLuma() {
        fun grey(v: Double) = Mat(570, 900, CvType.CV_8UC3, Scalar(v, v, v))
        assertEquals(30.0 to "DARK", checkLighting(grey(30.0)))
        assertEquals("DARK", checkLighting(grey(59.0)).second)
        assertNull(checkLighting(grey(60.0)).second)
        assertNull(checkLighting(grey(128.0)).second)
        assertNull(checkLighting(grey(235.0)).second)
        assertEquals("BRIGHT", checkLighting(grey(236.0)).second)
    }

    @Test fun occlusionIsTheMaskHoleInsideTheCard() {
        val q = card()  // x 180..780
        val full = maskOf(q)
        checkOcclusion(full, q).let { (occ, bad) -> assertTrue("occ $occ", occ < 0.01); assertFalse(bad) }
        fun covered(toX: Double) = full.clone().also { Imgproc.rectangle(it, Point(0.0, 0.0), Point(toX, H.toDouble()), Scalar(0.0), -1) }
        checkOcclusion(covered(227.0), q).let { (occ, bad) -> assertEquals(0.08, occ, 0.01); assertFalse(bad) }  // 8 % covered
        checkOcclusion(covered(299.0), q).let { (occ, bad) -> assertEquals(0.20, occ, 0.01); assertTrue(bad) }   // 20 % > 12 %
    }

    @Test fun blurGateSeparatesSharpFromBlurred() {
        val sharp = Mat(570, 900, CvType.CV_8UC3).also { Core.setRNGSeed(42); Core.randu(it, 0.0, 256.0) }
        val soft = Mat().also { Imgproc.GaussianBlur(sharp, it, Size(0.0, 0.0), 4.0) }
        val (vSharp, badSharp, g1) = checkBlurNative(sharp)
        val (vSoft, badSoft, g2) = checkBlurNative(soft)
        g1.release(); g2.release()
        assertFalse("blur_var $vSharp", badSharp)
        assertTrue("blur_var $vSoft", badSoft)
    }

    @Test fun resolutionFloorIs320px() {
        assertTrue(checkResolution(319, 570))
        assertTrue(checkResolution(900, 319))
        assertFalse(checkResolution(320, 320))
    }

    @Test fun fftGateMeasuresTheTrueResolution() {
        val sharp = bandLimitedGray(360, 600, 0.8)  // 2/3/5-smooth sizes: the gate uses them uncropped
        val (frac, upsampled) = checkEffectiveResolution(sharp)
        assertEquals(0.8, frac, 0.05)
        assertFalse(upsampled)
        val (fracLow, upLow) = checkEffectiveResolution(bandLimitedGray(360, 600, 0.3))
        assertEquals(0.3, fracLow, 0.05)
        assertTrue(upLow)  // < MIN_EFFECTIVE_RES_FRAC 0.55: UPSCALED
    }

    @Test fun fftGateCatchesAnEnlargedPhoto() {
        val sharp = bandLimitedGray(360, 600, 0.8)
        val small = Mat().also { Imgproc.resize(sharp, it, Size(200.0, 120.0), 0.0, 0.0, Imgproc.INTER_AREA) }
        val enlarged = Mat().also { Imgproc.resize(small, it, Size(600.0, 360.0), 0.0, 0.0, Imgproc.INTER_CUBIC) }
        val (frac, upsampled) = checkEffectiveResolution(enlarged)
        assertTrue("effective_res_frac $frac after a 3x enlargement", upsampled)
    }

    // ---------------- capture phase: orientation fix and CLAHE ----------------

    @Test fun rotateToUprightUndoesAClockwiseTurnByTheClassifiedAngle() {
        val upright = Mat(2, 3, CvType.CV_8UC1).also { it.put(0, 0, byteArrayOf(1, 2, 3, 4, 5, 6)) }
        assertSame(upright, rotateToUpright(upright, 0))
        val turns = mapOf(90 to Core.ROTATE_90_CLOCKWISE, 180 to Core.ROTATE_180, 270 to Core.ROTATE_90_COUNTERCLOCKWISE)
        for ((angle, code) in turns) {
            val turned = Mat().also { Core.rotate(upright, it, code) }
            val back = rotateToUpright(turned, angle)
            assertEquals("rows after $angle", 2, back.rows())
            assertArrayEquals("pixels after $angle", byteArrayOf(1, 2, 3, 4, 5, 6), ByteArray(6).also { back.get(0, 0, it) })
        }
    }

    @Test fun claheRaisesLocalContrastAndKeepsTheSize() {
        val flat = Mat(570, 900, CvType.CV_8UC3).also { Core.setRNGSeed(3); Core.randu(it, 110.0, 140.0) }
        Imgproc.GaussianBlur(flat, flat, Size(0.0, 0.0), 2.0)
        val out = enhanceRectifiedClahe(flat)
        assertEquals(flat.size(), out.size())
        assertEquals(CvType.CV_8UC3, out.type())
        fun gray(m: Mat) = Mat().also { Imgproc.cvtColor(m, it, Imgproc.COLOR_BGR2GRAY) }
        assertTrue(std(gray(out)) > 1.5 * std(gray(flat)))
    }

    // ---------------- the real models on synthetic frames (smoke test) ----------------

    @Test fun pipelineFindsNoCardInAnEmptyFrame() {
        val assets = InstrumentationRegistry.getInstrumentation().targetContext.assets
        Environment.create().use { env ->
            fun load(file: String) = LiteRtModel(assets, file, env, 4, true)
            Pipeline(load(Config.STAGE0_MODEL), load(Config.GLARE_MODEL), load(Config.ORI_MODEL), load(Config.STAGE1_MODEL)).use { p ->
                p.warmUp()  // all four models and the capture-phase ops run without error
                for (v in doubleArrayOf(0.0, 128.0, 255.0)) {
                    val frame = Frame(Mat(1200, 1600, CvType.CV_8UC3, Scalar(v, v, v)))
                    val r = p.runPipeline(frame)
                    assertEquals("grey level $v", "NO_CARD", r.stage0.code)
                    assertNull(r.stage0.corners)
                    assertEquals("FAIL", r.finalStatus)
                }
            }
        }
    }
}
