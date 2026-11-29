package edu.fast.cnicedge

import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.max

// Orchestration layer: run_stage0 / finalize_capture / run_stage1_detection / verify_field_completeness /
// draw_stage1_annotations / run_pipeline from current_work_done.ipynb cell 0, in the same order and with the
// same early exits. Every step's wall time lands in `timings` (ms) for the latency and scheduling work.

/** A loaded model: one NCHW float32 input, its float32 outputs, and the class names embedded in the file. */
interface Model : AutoCloseable {
    val names: Map<Int, String>
    fun run(input: FloatArray): List<FloatArray>
}

/** load_and_preprocess minus file decoding (the camera frame or decoded photo is `orig`); the CLAHE gray work
 *  image is not built because no gate reads it. */
class Frame(val orig: Mat) {
    val scale: Double
    val work: Mat
    val w: Int
    val h: Int

    init {
        val longEdge = max(orig.rows(), orig.cols())
        scale = if (longEdge > Config.WORKING_MAX_DIM) longEdge.toDouble() / Config.WORKING_MAX_DIM else 1.0
        w = (orig.cols() / scale).toInt()
        h = (orig.rows() / scale).toInt()
        work = Mat()
        Imgproc.resize(orig, work, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
    }

    fun release() = work.release()
}

class Stage0Result(
    val code: String,
    val cardClass: String?,
    val confidence: Float,
    val corners: Quad?,
    val cornersSource: String,
    val metrics: MutableMap<String, Any?>,
    val native: Mat?,  // the card warped at native aspect; set once the geometric gates passed
) {
    val status get() = if (code == "PASS") "PASS" else "FAIL"
    val message get() = MESSAGES.getValue(code)
}

class FieldDet(val classId: Int, val className: String, val confidence: Float, val bbox: IntArray)

class Completeness(
    val status: String, val code: String, val cardType: String?,
    val required: List<String>, val present: List<String>, val missing: List<String>,
) {
    val message get() = MESSAGES.getValue(if (code == "PASS") "PASS" else code)
}

class PipelineResult(
    val stage0: Stage0Result,
    val detections: List<FieldDet> = emptyList(),
    val completeness: Completeness? = null,
    val finalStatus: String = stage0.status,
    val rectified: Mat? = null,
    val annotated: Mat? = null,
)

class Pipeline(private val stage0: Model, private val glare: Model, private val ori: Model, private val stage1: Model) : AutoCloseable {
    val timings = LinkedHashMap<String, Double>()

    private inline fun <T> timed(key: String, block: () -> T): T {
        val t0 = System.nanoTime()
        return block().also { timings[key] = (System.nanoTime() - t0) / 1e6 }
    }

    private class Detection(val confidence: Float = 0f, val cardClass: String? = null, val mask: Mat? = null,
                            val corners: Quad? = null, val cornersSource: String = "none") {
        val valid get() = corners != null
    }

    /** run_detection: Stage 0 segmentation, best detection, quad fit. */
    private fun runDetection(frame: Frame): Detection {
        val lb = timed("stage0_pre") { letterbox(frame.work, Config.STAGE0_IMG_SIZE) }
        val outs = timed("stage0_infer") { stage0.run(lb.input) }
        return timed("stage0_post") {
            val (pred, protos) = outs.sortedBy { it.size }  // (1, 4+nc+32, 8400) is smaller than the (1, 32, 160, 160) protos
            val seg = decodeSegBest(pred, protos, lb, stage0.names.size)
            when {
                seg == null -> Detection()
                seg.conf < Config.MIN_DET_CONFIDENCE -> Detection(seg.conf).also { seg.mask.release() }
                else -> {
                    val (corners, source) = fitQuadCorners(seg.mask, seg.bbox)
                    Detection(seg.conf, stage0.names[seg.cls] ?: seg.cls.toString(), seg.mask, corners, source)
                }
            }
        }
    }

    /** One throwaway pass of all four models and the gate / capture image ops on a grey card-sized image, at load.
     *  Their first call is slower (XNNPACK weight packing, OpenCV and JIT setup) and otherwise lands on the user's
     *  first capture: 591 ms vs 166-251 ms steady on the Infinix X6853. */
    fun warmUp() {
        val card = Mat(Config.RECTIFIED_HEIGHT, Config.RECTIFIED_WIDTH, CvType.CV_8UC3, Scalar(128.0, 128.0, 128.0))
        val frame = Frame(card)
        try {  // leaves its step times in `timings` for the caller to log
            runStage0(frame).native?.release()
            val gray = timed("blur") { checkBlurNative(card).third }
            timed("fft") { checkEffectiveResolution(gray) }
            gray.release()
            timed("glare_infer") { glare.run(glareInput(card, Config.GLARE_MODEL_IMG_SIZE).input) }
            finalizeCapture(card, mutableMapOf()).also { runStage1(it) }.release()
        } finally {
            frame.release(); card.release()
        }
    }

    /** run_stage0: the live-phase gate chain. The caller releases result.native (and nothing else).
     *  [fillMin] and [glareMax] default to the notebook's values; the app passes its own (Config, product tuning). */
    fun runStage0(
        frame: Frame, runQualityChecks: Boolean = true,
        fillMin: Double = Config.GUIDE_BOX_TARGET_FILL_MIN, glareMax: Double = Config.GLARE_COVERAGE_THRESHOLD,
    ): Stage0Result {
        timings.clear()
        val det = runDetection(frame)
        val metrics = linkedMapOf<String, Any?>(
            "fill_ratio_guide" to null, "tilt_deg" to null, "blur_var" to null, "glare_pct" to null,
            "occlusion_pct" to null, "luma" to null, "confidence" to det.confidence, "native_shape" to null,
            "effective_res_frac" to null, "orientation" to null,
        )
        var native: Mat? = null
        fun result(code: String, withCorners: Boolean = true) = Stage0Result(
            code, det.cardClass, det.confidence, if (withCorners) det.corners else null,
            if (withCorners) det.cornersSource else "none", metrics, native,
        ).also { det.mask?.release() }

        if (!det.valid) return result("NO_CARD", false)
        val c = det.corners!!
        val mask = det.mask!!
        metrics["sanity"] = sanityGate(c, frame.w, frame.h)
        if (metrics["sanity"] != null) {
            metrics["rejected_quad"] = c.map { listOf(it.x, it.y) } + listOf(det.cornersSource)  // debugging aid only
            return result("NO_CARD", false)
        }

        // Only fronts are verified: a back face (or any class Stage 1 has no field list for) stops here.
        if (det.cardClass !in Config.STAGE0_TO_CARD_TYPE) return result("BACK_FACE")
        if (checkCutOff(c, frame.w, frame.h)) return result("CUT_OFF")

        val tilt = tiltDeg(c)
        metrics["tilt_deg"] = tilt
        if (tilt > Config.MAX_TILT_DEG || perspectiveRatioBad(c)) return result("TILTED")

        val fr = fillRatioGuide(mask, frame.w, frame.h)
        metrics["fill_ratio_guide"] = fr
        if (fr < fillMin) return result("TOO_FAR")
        if (fr > Config.GUIDE_BOX_TARGET_FILL_MAX) return result("TOO_CLOSE")
        if (notCenteredGuide(c, frame.w, frame.h)) return result("NOT_CENTERED")
        if (!runQualityChecks) return result("PASS")

        // Geometry done; every remaining live gate is orientation-invariant and runs on the un-rotated crop.
        native = timed("rectify") { rectifyCardNative(frame.orig, c, frame.scale) }
        val nat: Mat = native

        val (luma, lightCode) = timed("lighting") { checkLighting(nat) }
        metrics["luma"] = luma
        if (lightCode != null) return result(lightCode)

        val (occ, occBad) = checkOcclusion(mask, c)
        metrics["occlusion_pct"] = occ
        if (occBad) return result("OCCLUDED")

        val (blurVar, blurBad, gray) = timed("blur") { checkBlurNative(nat) }
        metrics["blur_var"] = blurVar
        metrics["native_shape"] = listOf(nat.rows(), nat.cols())
        try {
            if (checkResolution(nat.cols(), nat.rows())) return result("LOW_RES")
            if (blurBad) return result("BLUR")

            // Glare runs only on frames that passed every cheap gate. The FFT gate comes after it (DQ3, deviates
            // from the notebook's order): it costs ~110 ms and rejected no live frame in the card session, while
            // glare rejected 88 % of the frames it saw. Same PASS/FAIL; a frame failing FFT and another gate now
            // shows the other gate's message (BLUR / GLARE) instead of UPSCALED.
            val gi = timed("glare_pre") { glareInput(nat, Config.GLARE_MODEL_IMG_SIZE) }
            val probs = timed("glare_infer") { glare.run(gi.input)[0] }
            val cov = timed("glare_post") { glareCoverage(probs, gi, Config.GLARE_MODEL_IMG_SIZE, nat.cols(), nat.rows()) }
            metrics["glare_pct"] = cov
            if (cov > glareMax) return result("GLARE")

            val (cutoff, upsampled) = timed("fft") { checkEffectiveResolution(gray) }
            metrics["effective_res_frac"] = cutoff
            if (upsampled) return result("UPSCALED")
        } finally {
            gray.release()
        }
        return result("PASS")
    }

    /** finalize_capture: Stage 0.4 orientation -> resize to RECTIFIED_WIDTH x HEIGHT -> CLAHE. */
    fun finalizeCapture(native: Mat, metrics: MutableMap<String, Any?>): Mat {
        var upright = native
        if (Config.ORI_CHECK_ENABLED) {
            val probs = timed("ori_infer") { ori.run(classifyInput(native, Config.ORI_IMG_SIZE))[0] }
            val idx = probs.indices.maxBy { probs[it] }
            val angle = ori.names.getValue(idx).toInt()  // folder names "000"/"090"/... -> degrees
            upright = rotateToUpright(native, angle)
            metrics["orientation"] = mapOf("angle" to angle, "score" to probs[idx])
        }
        val rectified = Mat()
        Imgproc.resize(upright, rectified, Size(Config.RECTIFIED_WIDTH.toDouble(), Config.RECTIFIED_HEIGHT.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        if (upright !== native) upright.release()
        return enhanceRectifiedClahe(rectified).also { rectified.release() }
    }

    /** run_stage1_detection: fields at STAGE1_MIN_CONFIDENCE after NMS, plus the best confidence per class. */
    fun runStage1(final: Mat): Pair<List<FieldDet>, Map<String, Float>> {
        val lb = letterbox(final, Config.STAGE1_IMG_SIZE)
        val out = timed("stage1_infer") { stage1.run(lb.input)[0] }
        val nc = stage1.names.size
        val dets = nms(out, nc, out.size / (4 + nc), Config.STAGE1_MIN_CONFIDENCE, Config.STAGE1_IOU_THRESHOLD, lb.size.toFloat()).map { d ->
            val b = lb.toSource(d.box)
            FieldDet(d.cls, stage1.names[d.cls] ?: d.cls.toString(), d.conf, IntArray(4) { b[it].toInt() })
        }
        val best = LinkedHashMap<String, Float>()
        for (d in dets) if (d.confidence > (best[d.className] ?: -1f)) best[d.className] = d.confidence
        return dets to best
    }

    fun verifyFieldCompleteness(best: Map<String, Float>, cardType: String?): Completeness {
        val required = Config.STAGE1_REQUIRED_CLASSES[cardType]
            ?: return Completeness("SKIPPED", "NOT_A_FRONT_CARD", cardType, emptyList(), best.keys.sorted(), emptyList())
        val present = required.filter { it in best }
        val missing = required.filter { it !in best }
        val ok = missing.isEmpty()
        return Completeness(if (ok) "PASS" else "FAIL", if (ok) "PASS" else "NON_CNIC", cardType, required, present, missing)
    }

    fun drawAnnotations(final: Mat, dets: List<FieldDet>, completeness: Completeness): Mat {
        val annotated = final.clone()
        val color = Scalar(0.0, 255.0, 0.0)
        val font = Imgproc.FONT_HERSHEY_SIMPLEX
        for (d in dets) {
            val (x1, y1, x2, y2) = d.bbox.toList()
            val label = "${d.className} ${"%.2f".format(d.confidence)}"
            Imgproc.rectangle(annotated, Point(x1.toDouble(), y1.toDouble()), Point(x2.toDouble(), y2.toDouble()), color, 2)
            val baseline = IntArray(1)
            val ts = Imgproc.getTextSize(label, font, 0.5, 1, baseline)
            val labelY0 = max(0.0, y1 - ts.height - baseline[0] - 4)
            Imgproc.rectangle(annotated, Point(x1.toDouble(), labelY0), Point(x1 + ts.width + 4, y1.toDouble()), color, -1)
            Imgproc.putText(annotated, label, Point(x1 + 2.0, y1 - baseline[0] - 2.0), font, 0.5, Scalar(0.0, 0.0, 0.0), 1, Imgproc.LINE_AA)
        }
        if (completeness.missing.isNotEmpty()) {
            val h = annotated.rows().toDouble()
            Imgproc.rectangle(annotated, Point(0.0, h - 26), Point(annotated.cols().toDouble(), h), Scalar(0.0, 0.0, 255.0), -1)
            Imgproc.putText(annotated, "MISSING: " + completeness.missing.joinToString(", "), Point(6.0, h - 7), font, 0.5,
                Scalar(255.0, 255.0, 255.0), 1, Imgproc.LINE_AA)
        }
        return annotated
    }

    /** Capture phase for a live-phase PASS: everything after it runs once, not per preview frame. */
    fun capture(s0: Stage0Result): PipelineResult {
        val rectified = timed("finalize") { finalizeCapture(s0.native!!, s0.metrics) }
        val cardType = Config.STAGE0_TO_CARD_TYPE[s0.cardClass]
        val (dets, best) = timed("stage1") { runStage1(rectified) }
        val completeness = verifyFieldCompleteness(best, cardType)
        val annotated = drawAnnotations(rectified, dets, completeness)
        // Back faces stop in the live phase (BACK_FACE), so only a completeness PASS passes.
        return PipelineResult(s0, dets, completeness, if (completeness.status == "PASS") "PASS" else "FAIL", rectified, annotated)
    }

    /** run_pipeline on one frame (live phase, then capture phase if it passed). */
    fun runPipeline(frame: Frame, fillMin: Double = Config.GUIDE_BOX_TARGET_FILL_MIN): PipelineResult {
        val s0 = runStage0(frame, fillMin = fillMin)
        if (s0.status != "PASS" || s0.native == null) return PipelineResult(s0)
        return capture(s0)  // timings now hold both phases
    }

    override fun close() {
        stage0.close(); glare.close(); ori.close(); stage1.close()
    }
}
