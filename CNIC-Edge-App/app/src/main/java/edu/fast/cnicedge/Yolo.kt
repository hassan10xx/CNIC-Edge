package edu.fast.cnicedge

import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max
import kotlin.math.min

// Inference-layer pre/post-processing: what ultralytics 8.4.184 does around a fixed-size exported model
// (LetterBox, non_max_suppression, process_mask, scale_boxes, classify_transforms) and what
// predict_glare_mask does around the glare model. All model tensors are NCHW float32, RGB, as exported.

/** BGR uint8 Mat -> NCHW RGB float32, x / 255 then (x - mean) / std per channel. */
fun bgrToNchw(bgr: Mat, mean: FloatArray = floatArrayOf(0f, 0f, 0f), std: FloatArray = floatArrayOf(1f, 1f, 1f)): FloatArray {
    val plane = bgr.rows() * bgr.cols()
    val out = FloatArray(3 * plane)
    val tmp = FloatArray(plane)
    val bgrPlanes = ArrayList<Mat>()
    Core.split(bgr, bgrPlanes)
    val f = Mat()
    for (c in 0 until 3) {  // RGB plane c is BGR plane 2 - c; (x / 255 - mean) / std as one vectorised x * a + b
        bgrPlanes[2 - c].convertTo(f, CvType.CV_32F, 1.0 / (255.0 * std[c]), -mean[c].toDouble() / std[c])
        f.get(0, 0, tmp)
        System.arraycopy(tmp, 0, out, c * plane, plane)
    }
    f.release(); bgrPlanes.forEach { it.release() }
    return out
}

/** ultralytics LetterBox(new_shape=(size, size), auto=False, center=True) on a BGR image. */
class Letterbox(val input: FloatArray, val top: Int, val left: Int, val newW: Int, val newH: Int, val srcW: Int, val srcH: Int, val size: Int) {
    /** scale_boxes: input-pixel xyxy -> source-image xyxy, clipped. */
    fun toSource(b: FloatArray): DoubleArray {
        val gx = newW.toDouble() / srcW
        val gy = newH.toDouble() / srcH
        val px = pyRound((size - newW) / 2.0 - 0.1)
        val py = pyRound((size - newH) / 2.0 - 0.1)
        return doubleArrayOf(
            ((b[0] - px) / gx).coerceIn(0.0, srcW.toDouble()), ((b[1] - py) / gy).coerceIn(0.0, srcH.toDouble()),
            ((b[2] - px) / gx).coerceIn(0.0, srcW.toDouble()), ((b[3] - py) / gy).coerceIn(0.0, srcH.toDouble()),
        )
    }
}

fun letterbox(bgr: Mat, size: Int): Letterbox {
    val h = bgr.rows()
    val w = bgr.cols()
    val r = min(size.toDouble() / h, size.toDouble() / w)
    val nw = max(pyRound(w * r).toInt(), 1)
    val nh = max(pyRound(h * r).toInt(), 1)
    val dw = (size - nw) / 2.0
    val dh = (size - nh) / 2.0
    val top = pyRound(dh - 0.1).toInt()
    val bottom = pyRound(dh + 0.1).toInt()
    val left = pyRound(dw - 0.1).toInt()
    val right = pyRound(dw + 0.1).toInt()
    var img = bgr
    if (nw != w || nh != h) img = Mat().also { Imgproc.resize(bgr, it, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR) }
    val padded = Mat()
    Core.copyMakeBorder(img, padded, top, bottom, left, right, Core.BORDER_CONSTANT, Scalar(114.0, 114.0, 114.0))
    if (img !== bgr) img.release()
    val input = bgrToNchw(padded)
    padded.release()
    return Letterbox(input, top, left, nw, nh, w, h, size)
}

class Det(val box: FloatArray, val conf: Float, val cls: Int, val anchor: Int)

private fun iou(a: FloatArray, b: FloatArray): Float {
    val iw = max(0f, min(a[2], b[2]) - max(a[0], b[0]))
    val ih = max(0f, min(a[3], b[3]) - max(a[1], b[1]))
    val inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
}

/**
 * non_max_suppression (multi_label=False, agnostic=False, max_det=300) on a raw (4 + nc + extra, anchors) output.
 * ultralytics' LiteRT export divides cx, cy, w, h by the input size (its runtime multiplies them back), so
 * `boxScale` = input size restores letterboxed input pixels.
 */
fun nms(out: FloatArray, nc: Int, anchors: Int, confThres: Float, iouThres: Float, boxScale: Float, maxDet: Int = 300): List<Det> {
    val cands = ArrayList<Det>()
    for (a in 0 until anchors) {
        var best = -1f
        var j = 0
        for (c in 0 until nc) {
            val s = out[(4 + c) * anchors + a]
            if (s > best) { best = s; j = c }
        }
        if (best <= confThres) continue
        val cx = out[a] * boxScale
        val cy = out[anchors + a] * boxScale
        val bw = out[2 * anchors + a] * boxScale / 2
        val bh = out[3 * anchors + a] * boxScale / 2
        cands.add(Det(floatArrayOf(cx - bw, cy - bh, cx + bw, cy + bh), best, j, a))
    }
    cands.sortByDescending { it.conf }
    val keep = ArrayList<Det>()
    val dead = BooleanArray(cands.size)
    for (i in cands.indices) {
        if (dead[i]) continue
        keep.add(cands[i])
        if (keep.size == maxDet) break
        for (k in i + 1 until cands.size)  // class offset in ultralytics = boxes of different classes never overlap
            if (!dead[k] && cands[k].cls == cands[i].cls && iou(cands[i].box, cands[k].box) > iouThres) dead[k] = true
    }
    return keep
}

/**
 * Stage 0's best detection (what run_detection keeps) with its mask: process_mask(upsample=True) -- prototype
 * mix, bilinear upsample to the input size, > 0, zero outside the box -- then the letterbox padding is cut off
 * and the mask resized (INTER_NEAREST) to the source frame, as the notebook does with ultralytics' rect input.
 * Returns null when nothing clears ultralytics' default conf (0.25).
 */
class SegDet(val cls: Int, val conf: Float, val bbox: DoubleArray, val mask: Mat)

fun decodeSegBest(out: FloatArray, protos: FloatArray, lb: Letterbox, nc: Int, nm: Int = 32, ph: Int = 160, pw: Int = 160): SegDet? {
    val anchors = out.size / (4 + nc + nm)
    // SegmentationPredictor drops detections whose cropped mask is empty; the notebook then takes the most
    // confident of the rest. Emptiness is judged without the padding, which the notebook's rect input lacks.
    for (det in nms(out, nc, anchors, Config.STAGE0_CONF, 0.7f, lb.size.toFloat())) {
        val m = protoMask(out, protos, anchors, nc, nm, ph, pw, det, lb.size)
        val unpadded = m.submat(Rect(lb.left, lb.top, lb.newW, lb.newH))
        if (Core.countNonZero(unpadded) > 0) {
            val mask = Mat()
            Imgproc.resize(unpadded, mask, Size(lb.srcW.toDouble(), lb.srcH.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
            unpadded.release(); m.release()
            return SegDet(det.cls, det.conf, lb.toSource(det.box), mask)
        }
        unpadded.release(); m.release()
    }
    return null
}

/** process_mask(upsample=True) for one detection: 0/1 CV_8U mask over the size x size letterboxed input. */
private fun protoMask(out: FloatArray, protos: FloatArray, anchors: Int, nc: Int, nm: Int, ph: Int, pw: Int, det: Det, size: Int): Mat {
    val logits = FloatArray(ph * pw)
    for (k in 0 until nm) {
        val coef = out[(4 + nc + k) * anchors + det.anchor]
        val base = k * ph * pw
        for (i in 0 until ph * pw) logits[i] += coef * protos[base + i]
    }
    val small = Mat(ph, pw, CvType.CV_32F).apply { put(0, 0, logits) }
    val up = Mat()
    Imgproc.resize(small, up, Size(size.toDouble(), size.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
    small.release()
    val bin = Mat()
    Imgproc.threshold(up, bin, 0.0, 1.0, Imgproc.THRESH_BINARY)  // logits > 0  <=>  sigmoid > 0.5
    up.release()
    val m = Mat.zeros(size, size, CvType.CV_8U)
    // crop_mask keeps columns c with x1 <= c < x2 (likewise rows): integer range ceil(x1) .. ceil(x2) - 1
    val x1 = Math.ceil(det.box[0].toDouble()).toInt().coerceIn(0, size)
    val y1 = Math.ceil(det.box[1].toDouble()).toInt().coerceIn(0, size)
    val x2 = Math.ceil(det.box[2].toDouble()).toInt().coerceIn(0, size)
    val y2 = Math.ceil(det.box[3].toDouble()).toInt().coerceIn(0, size)
    if (x2 > x1 && y2 > y1) {
        val src = bin.submat(y1, y2, x1, x2)
        val dst = m.submat(y1, y2, x1, x2)
        src.convertTo(dst, CvType.CV_8U)
        src.release(); dst.release()  // a live submat header keeps its parent's buffer allocated
    }
    bin.release()
    return m
}

/**
 * classify_transforms(224) for an exported model: Resize(224) on the shortest edge, CenterCrop(224), /255, RGB.
 * shortcut: INTER_AREA stands in for PIL's antialiased bilinear resize -- not bit-exact; port PIL's resampler
 * if on-device orientation scores drift from the notebook's.
 */
fun classifyInput(bgr: Mat, size: Int): FloatArray {
    val h = bgr.rows()
    val w = bgr.cols()
    // torchvision: the short side becomes `size`, the long side int(size * long / short)
    val (nw, nh) = if (w <= h) size to (size.toLong() * h / w).toInt() else (size.toLong() * w / h).toInt() to size
    val resized = Mat()
    Imgproc.resize(bgr, resized, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
    val top = pyRound((nh - size) / 2.0).toInt()
    val left = pyRound((nw - size) / 2.0).toInt()
    val view = resized.submat(top, top + size, left, left + size)
    val crop = view.clone()
    view.release(); resized.release()
    return bgrToNchw(crop).also { crop.release() }
}

private val IMAGENET_MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
private val IMAGENET_STD = floatArrayOf(0.229f, 0.224f, 0.225f)

/** predict_glare_mask's pre-processing: letterbox onto black at the top-left-centred square. */
class GlareInput(val input: FloatArray, val top: Int, val left: Int, val nw: Int, val nh: Int)

fun glareInput(bgr: Mat, size: Int): GlareInput {
    val h = bgr.rows()
    val w = bgr.cols()
    val s = size.toDouble() / max(h, w)
    val nw = max(1, pyRound(w * s).toInt())
    val nh = max(1, pyRound(h * s).toInt())
    val canvas = Mat.zeros(size, size, CvType.CV_8UC3)
    val top = (size - nh) / 2
    val left = (size - nw) / 2
    val roi = canvas.submat(top, top + nh, left, left + nw)
    Imgproc.resize(bgr, roi, Size(nw.toDouble(), nh.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)  // writes into the canvas
    roi.release()
    return GlareInput(bgrToNchw(canvas, IMAGENET_MEAN, IMAGENET_STD), top, left, nw, nh).also { canvas.release() }
}

/** check_glare_model's coverage: crop the probability map back to the card, resize to it, share >= threshold. */
fun glareCoverage(probs: FloatArray, gi: GlareInput, size: Int, srcW: Int, srcH: Int): Double {
    val p = Mat(size, size, CvType.CV_32F).apply { put(0, 0, probs) }
    val full = Mat()
    val card = p.submat(gi.top, gi.top + gi.nh, gi.left, gi.left + gi.nw)
    Imgproc.resize(card, full, Size(srcW.toDouble(), srcH.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
    card.release(); p.release()
    val glare = Mat()
    Core.compare(full, Scalar(Config.GLARE_MODEL_PROB_THRESHOLD.toDouble()), glare, Core.CMP_GE)
    val n = Core.countNonZero(glare)
    full.release(); glare.release()
    return n.toDouble() / (srcW.toDouble() * srcH)
}
