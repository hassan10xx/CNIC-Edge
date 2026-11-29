package edu.fast.cnicedge

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.MatOfDouble
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.CLAHE
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// Image-processing layer: the non-neural parts of current_work_done.ipynb cell 0, function for function,
// on OpenCV Mats (BGR, like cv2). Corners are tl, tr, br, bl; numpy keeps them as float32, so they are
// rounded to float precision wherever the notebook stores them.

typealias Quad = Array<Point>

/** Python's x % m for floats (result takes the sign of m). */
private fun pyMod(x: Double, m: Double) = ((x % m) + m) % m

/** Python's round(): half to even, unlike Math.round. */
fun pyRound(x: Double) = Math.rint(x)

private fun f32(x: Double) = x.toFloat().toDouble()
private fun dist(a: Point, b: Point) = hypot(b.x - a.x, b.y - a.y)
private fun quadOf(pts: List<Point>): Quad = pts.map { Point(f32(it.x), f32(it.y)) }.toTypedArray()

/** _order_corners_tl_tr_br_bl */
fun orderCorners(pts: List<Point>): Quad {
    val p = quadOf(pts)
    val s = p.map { it.x + it.y }
    val d = p.map { it.y - it.x }
    return arrayOf(p[s.indexOf(s.min())], p[d.indexOf(d.min())], p[s.indexOf(s.max())], p[d.indexOf(d.max())])
}

/** _intersect_lines: lines are cv2.fitLine output (vx, vy, x0, y0). */
private fun intersectLines(a: FloatArray, b: FloatArray): Point? {
    val (vx1, vy1, x1, y1) = a.map { it.toDouble() }
    val (vx2, vy2, x2, y2) = b.map { it.toDouble() }
    val det = vx1 * -vy2 - (-vx2) * vy1
    if (abs(det) < 1e-8) return null
    val t1 = ((x2 - x1) * -vy2 - (-vx2) * (y2 - y1)) / det  // Cramer's rule for t1
    return Point(x1 + t1 * vx1, y1 + t1 * vy1)
}

/** _fit_edges_and_intersect */
private fun fitEdgesAndIntersect(hull: List<Point>, approx4: List<Point>): List<Point>? {
    val idxs = approx4.map { c -> hull.indices.minBy { dist(hull[it], c) } }.sorted()
    val lines = (0 until 4).map { k ->
        val i0 = idxs[k]
        val i1 = idxs[(k + 1) % 4]
        val seg = if (i0 <= i1) hull.subList(i0, i1 + 1) else hull.subList(i0, hull.size) + hull.subList(0, i1 + 1)
        if (seg.size < 2) return null
        val line = Mat()
        Imgproc.fitLine(MatOfPoint2f(*seg.toTypedArray()), line, Imgproc.DIST_L2, 0.0, 0.01, 0.01)
        FloatArray(4).also { line.get(0, 0, it); line.release() }
    }
    return (0 until 4).map { k -> intersectLines(lines[(k + 3) % 4], lines[k]) ?: return null }
}

/** fit_quad_corners. bbox is x1, y1, x2, y2 in mask coordinates. Returns corners (or null) and their source. */
fun fitQuadCorners(mask: Mat, bbox: DoubleArray?): Pair<Quad?, String> {
    fun bboxFallback(): Pair<Quad?, String> {
        if (bbox == null) return null to "none"
        val (x1, y1, x2, y2) = bbox.toList()
        return quadOf(listOf(Point(x1, y1), Point(x2, y1), Point(x2, y2), Point(x1, y2))) to "bbox_fallback"
    }
    val contours = ArrayList<MatOfPoint>()  // findContours treats any non-zero as foreground, so 0/1 == 0/255
    val hierarchy = Mat()
    Imgproc.findContours(mask, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_NONE)
    hierarchy.release()
    if (contours.isEmpty()) return bboxFallback()
    val contour = contours.maxBy { Imgproc.contourArea(it) }  // first of equal maxima, like Python's max()
    val hullIdx = MatOfInt()
    Imgproc.convexHull(contour, hullIdx)
    val cpts = contour.toArray()
    val hull = hullIdx.toArray().map { cpts[it] }
    val hull2f = MatOfPoint2f(*hull.toTypedArray())
    val peri = Imgproc.arcLength(hull2f, true)
    if (peri <= 0) return bboxFallback()
    var approx4: List<Point>? = null
    for (k in 0..6) {  // np.arange(0.02, 0.051, 0.005)
        val cand = MatOfPoint2f()
        Imgproc.approxPolyDP(hull2f, cand, (0.02 + k * 0.005) * peri, true)
        if (cand.rows() == 4) {
            approx4 = cand.toList(); break
        }
    }
    if (approx4 != null) {
        val corners = fitEdgesAndIntersect(hull, approx4)
        if (corners != null) return orderCorners(corners) to "line_intersect"
    }
    val box = Mat()
    Imgproc.boxPoints(Imgproc.minAreaRect(MatOfPoint2f(*cpts)), box)
    if (box.rows() == 4) {
        val b = FloatArray(8).also { box.get(0, 0, it) }
        return orderCorners((0 until 4).map { Point(b[2 * it].toDouble(), b[2 * it + 1].toDouble()) }) to "minAreaRect"
    }
    return bboxFallback()
}

fun angleDiff(a: Double, b: Double): Double {
    val d = abs(a - b) % 180
    return min(d, 180 - d)
}

private fun angle(p0: Point, p1: Point) = pyMod(Math.toDegrees(atan2(p1.y - p0.y, p1.x - p0.x)), 180.0)

fun tiltDeg(c: Quad): Double {
    val (tl, tr, br, bl) = c
    val angTop = Math.toDegrees(atan2(tr.y - tl.y, tr.x - tl.x))
    val angBottom = Math.toDegrees(atan2(br.y - bl.y, br.x - bl.x))
    val avg = (angTop + angBottom) / 2.0
    return abs(avg - pyRound(avg / 90.0) * 90.0)
}

private fun sides(c: Quad): DoubleArray {
    val (tl, tr, br, bl) = c
    return doubleArrayOf(dist(tl, tr), dist(bl, br), dist(tl, bl), dist(tr, br))  // top, bottom, left, right
}

private fun quadArea(c: Quad) = Imgproc.contourArea(MatOfPoint2f(*c))

/** sanity_gate_debug (sanity_gate is the same checks); returns null when the quad is plausible, else why not. */
fun sanityGate(c: Quad?, frameW: Int, frameH: Int): String? {
    if (c == null || c.size != 4) return "no corners / not 4 points"
    // corners.astype(np.int32): truncation toward zero
    if (!Imgproc.isContourConvex(MatOfPoint(*c.map { Point(it.x.toInt().toDouble(), it.y.toInt().toDouble()) }.toTypedArray())))
        return "not convex"
    val areaFrac = quadArea(c) / (frameW.toDouble() * frameH)
    if (areaFrac < Config.MIN_QUAD_AREA_FRAC) return "area too small (${"%.3f".format(areaFrac)})"
    val (top, bottom, left, right) = sides(c).toList()
    if (minOf(top, bottom, left, right) < 1e-3) return "degenerate side length"
    val horiz = max(top, bottom)
    val vert = max(left, right)
    val aspect = if (min(horiz, vert) > 0) max(horiz, vert) / min(horiz, vert) else 0.0
    if (aspect !in Config.ASPECT_MIN..Config.ASPECT_MAX) return "aspect ${"%.3f".format(aspect)} out of range"
    val (tl, tr, br, bl) = c
    if (angleDiff(angle(tl, tr), angle(bl, br)) > Config.PARALLEL_TOL_DEG) return "top/bottom not parallel"
    if (angleDiff(angle(tl, bl), angle(tr, br)) > Config.PARALLEL_TOL_DEG) return "left/right not parallel"
    return null
}

fun checkCutOff(c: Quad, frameW: Int, frameH: Int): Boolean {
    val mx = Config.EDGE_MARGIN_PCT * frameW
    val my = Config.EDGE_MARGIN_PCT * frameH
    val xs = c.map { it.x }
    val ys = c.map { it.y }
    return xs.min() < mx || xs.max() > frameW - mx || ys.min() < my || ys.max() > frameH - my
}

fun perspectiveRatioBad(c: Quad): Boolean {
    val (top, bottom, left, right) = sides(c).toList()
    val r1 = abs(top - bottom) / max(top, bottom)
    val r2 = abs(left - right) / max(left, right)
    return max(r1, r2) > Config.PERSPECTIVE_RATIO_TOL
}

/** fill_ratio_guide with get_guide_box = the whole frame. */
fun fillRatioGuide(mask: Mat, frameW: Int, frameH: Int) =
    Core.countNonZero(mask).toDouble() / max(1.0, frameW.toDouble() * frameH)

fun notCenteredGuide(c: Quad, frameW: Int, frameH: Int): Boolean {
    val cx = c.sumOf { it.x } / 4
    val cy = c.sumOf { it.y } / 4
    return max(abs(cx - frameW / 2.0) / frameW, abs(cy - frameH / 2.0) / frameH) > Config.GUIDE_BOX_CENTER_TOL_FRAC
}

/** rectify_card_native: warp the card out of the full-resolution frame at its native aspect ratio. */
fun rectifyCardNative(origBgr: Mat, cornersWork: Quad, scale: Double): Mat {
    val c = quadOf(cornersWork.map { Point(it.x * scale, it.y * scale) })  // float32 * python float -> float32
    val (tl, tr, br, bl) = c
    val w = max(max(dist(tl, tr), dist(bl, br)).toInt(), 10)
    val h = max(max(dist(tl, bl), dist(tr, br)).toInt(), 10)
    val dst = MatOfPoint2f(Point(0.0, 0.0), Point(w.toDouble(), 0.0), Point(w.toDouble(), h.toDouble()), Point(0.0, h.toDouble()))
    val m = Imgproc.getPerspectiveTransform(MatOfPoint2f(*c), dst)
    val out = Mat()
    Imgproc.warpPerspective(origBgr, out, m, Size(w.toDouble(), h.toDouble()))
    m.release()
    return out
}

/** check_lighting: (luma, "DARK" / "BRIGHT" / null) */
fun checkLighting(bgr: Mat): Pair<Double, String?> {
    val gray = Mat()
    Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
    val luma = Core.mean(gray).`val`[0]
    gray.release()
    return luma to when {
        luma < Config.DARK_LUMA -> "DARK"
        luma > Config.BRIGHT_LUMA -> "BRIGHT"
        else -> null
    }
}

/** check_occlusion: (occluded fraction, bad) */
fun checkOcclusion(mask: Mat, c: Quad): Pair<Double, Boolean> {
    val quadArea = quadArea(c)
    if (quadArea <= 0) return 1.0 to true
    val occ = max(0.0, 1.0 - Core.countNonZero(mask) / quadArea)
    return occ to (occ > Config.OCCLUSION_MAX_PCT)
}

/** check_blur_native: (Laplacian variance, bad, gray native crop). The caller owns the gray Mat. */
fun checkBlurNative(native: Mat): Triple<Double, Boolean, Mat> {
    val gray = Mat()
    Imgproc.cvtColor(native, gray, Imgproc.COLOR_BGR2GRAY)
    val lap = Mat()
    Imgproc.Laplacian(gray, lap, CvType.CV_64F)
    val mean = MatOfDouble()
    val std = MatOfDouble()
    Core.meanStdDev(lap, mean, std)  // population std, like numpy .var()
    lap.release()
    val v = std.get(0, 0)[0].let { it * it }
    return Triple(v, v < Config.BLUR_THRESHOLD, gray)
}

fun checkResolution(w: Int, h: Int) = w < Config.MIN_NATIVE_CARD_WIDTH || h < Config.MIN_NATIVE_CARD_HEIGHT

/** Largest n' <= n with no prime factor above 5: sizes OpenCV's DFT handles fast. */
private fun smooth235Below(n: Int): Int {
    var m = n
    while (true) {
        var r = m
        for (p in intArrayOf(2, 3, 5)) while (r % p == 0) r /= p
        if (r == 1) return m
        m--
    }
}

/** check_effective_resolution: FFT radial-energy cutoff of the gray native crop. (cutoff_frac, upsampled) */
fun checkEffectiveResolution(grayNative: Mat): Pair<Double, Boolean> {
    // shortcut: OpenCV's DFT is O(n^2) along a prime-length axis (numpy's is not), so the crop is centre-cropped
    // to the nearest smaller 2/3/5-smooth size (<= ~5% of each axis); drop this if the metric drifts from Python
    val h = smooth235Below(grayNative.rows())
    val w = smooth235Below(grayNative.cols())
    val y0 = (grayNative.rows() - h) / 2
    val x0 = (grayNative.cols() - w) / 2
    val src = Mat()
    val crop = grayNative.submat(y0, y0 + h, x0, x0 + w)
    crop.convertTo(src, CvType.CV_32F)
    crop.release()
    val spec = Mat()
    Core.dft(src, spec, Core.DFT_COMPLEX_OUTPUT)
    src.release()
    val planes = ArrayList<Mat>()
    Core.split(spec, planes)
    spec.release()
    val magMat = Mat()
    Core.magnitude(planes[0], planes[1], magMat)
    planes.forEach { it.release() }
    val mag = FloatArray(h * w)
    magMat.get(0, 0, mag)
    magMat.release()

    val cy = h / 2
    val cx = w / 2
    val maxR = min(cy, cx)
    // fftshift moves bin u to (u + h//2) % h; squared distances from the centre per row / column
    val dy2 = IntArray(h) { val d = (it + h / 2) % h - cy; d * d }
    val dx2 = IntArray(w) { val d = (it + w / 2) % w - cx; d * d }
    val outside = (maxR + 1) * (maxR + 1)  // int(sqrt(d2)) > maxR  <=>  d2 >= (maxR + 1)^2
    val sum = DoubleArray(maxR + 1)
    val count = IntArray(maxR + 1)
    for (u in 0 until h) {
        val row = u * w
        val ry = dy2[u]
        if (ry >= outside) continue
        for (v in 0 until w) {
            val d2 = ry + dx2[v]
            if (d2 >= outside) continue
            val r = sqrt(d2.toDouble()).toInt()
            sum[r] += mag[row + v]
            count[r]++
        }
    }
    val db = DoubleArray(maxR + 1) { 20 * log10(sum[it] / max(count[it], 1) + 1e-6) }
    val tail = max(5, maxR / 20)
    val noiseFloor = db.takeLast(tail).average()
    val cutoffR = db.indices.lastOrNull { db[it] > noiseFloor + 6.0 } ?: 0
    val frac = cutoffR.toDouble() / maxR
    return frac to (frac < Config.MIN_EFFECTIVE_RES_FRAC)
}

/** enhance_rectified_clahe: CLAHE on the L channel of LAB. */
fun enhanceRectifiedClahe(bgr: Mat, clipLimit: Double = 2.0, tile: Double = 8.0): Mat {
    val lab = Mat()
    Imgproc.cvtColor(bgr, lab, Imgproc.COLOR_BGR2Lab)
    val ch = ArrayList<Mat>()
    Core.split(lab, ch)
    val clahe: CLAHE = Imgproc.createCLAHE(clipLimit, Size(tile, tile))
    clahe.apply(ch[0], ch[0])
    Core.merge(ch, lab)
    val out = Mat()
    Imgproc.cvtColor(lab, out, Imgproc.COLOR_Lab2BGR)
    lab.release(); ch.forEach { it.release() }
    return out
}

/** DocOrientationClassifier.rotate_to_upright */
fun rotateToUpright(bgr: Mat, angle: Int): Mat {
    val code = when (angle) {
        90 -> Core.ROTATE_90_COUNTERCLOCKWISE
        180 -> Core.ROTATE_180
        270 -> Core.ROTATE_90_CLOCKWISE
        else -> return bgr
    }
    return Mat().also { Core.rotate(bgr, it, code) }
}

