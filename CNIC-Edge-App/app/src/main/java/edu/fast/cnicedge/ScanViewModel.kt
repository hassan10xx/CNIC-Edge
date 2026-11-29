package edu.fast.cnicedge

import android.app.Application
import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import androidx.camera.core.ImageProxy
import androidx.lifecycle.AndroidViewModel
import com.google.ai.edge.litert.Environment
import kotlinx.coroutines.flow.MutableStateFlow
import org.json.JSONArray
import org.json.JSONObject
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.concurrent.Executor
import java.util.concurrent.Executors

const val TAG = "CNICEdge"

// Camera frames for the live phase: 4:3 like the notebook's photos, large enough that a card filling the guide
// frame clears the 320 px resolution floor; the gates downscale to WORKING_MAX_DIM themselves.
private val ANALYSIS_SIZE = Size(1600, 1200)

/** The real check takes 0.2-0.6 s; the processing screen stays at least this long so it does not just flash. */
private const val MIN_PROCESSING_MS = 1200L

sealed interface Screen {
    data object Home : Screen
    data object Camera : Screen
    data object Processing : Screen
    data class Result(val outcome: Outcome) : Screen
    /** Photo-evaluation mode (`--ez eval true`), driven by conversion/parity_app.py; not reachable from the UI. */
    data class Eval(val status: String) : Screen
}

/** What the result screen shows. [code] is PASS, a gate code, NON_CNIC, UNREADABLE or LOAD_FAILED. */
class Outcome(
    val verified: Boolean, val code: String, val cardType: String?, val image: Bitmap?,
    val present: List<String>, val missing: List<String>, val fromGallery: Boolean,
    val glare: Double? = null,  // glare coverage of the checked frame, when the glare model ran
)

/** Live guidance for the camera screen: the last frame's gate code, and whether it passed ("hold steady"). */
class Guidance(val code: String, val holding: Boolean, val hud: String?)

/**
 * Orchestration between the UI and the pipeline: loads and warms the models on one worker thread, runs the live
 * phase on camera frames, captures on "hold steady", and checks photos picked from the gallery.
 *
 * Measurement options (intent extras, used by conversion/dq3_live.py, d4_unplugged.py and parity_app.py):
 * `--ez camera true` opens straight on the camera, `--ez hud true` shows timings, `--ei threads N`, `--ez fp16 false`,
 * `--ei min_interval_ms N`, `--ei analysis_w W --ei analysis_h H`, `--ez eval true`, `--es demo <screen>`.
 */
class ScanViewModel(app: Application) : AndroidViewModel(app) {
    private val worker = Executors.newSingleThreadExecutor()  // models are created and run on this one thread
    private val main = Handler(Looper.getMainLooper())
    private var env: Environment? = null
    @Volatile private var pipeline: Pipeline? = null
    private val hold = HoldSteady()
    private val frameTimes = ArrayDeque<Long>()
    private var lastStart = 0L
    private var minIntervalNs = 0L  // preview throttling: evaluates at most one frame per min_interval_ms
    private var showHud = false
    private var started = false
    private var evalMode: String? = null
    private var evalFillMin = Config.GUIDE_BOX_TARGET_FILL_MIN

    /** Set by the camera screen: the torch adds a glare hotspot, so the glare gate is stricter while it is on. */
    @Volatile var torchOn = false

    val screen = MutableStateFlow<Screen>(Screen.Home)
    val guidance = MutableStateFlow<Guidance?>(null)
    val ready = MutableStateFlow(false)
    val loadFailed = MutableStateFlow(false)
    var analysisSize = ANALYSIS_SIZE
        private set
    val analysisExecutor: Executor get() = worker

    fun start(intent: Intent) {
        if (started) return  // the activity is recreated on theme / language changes; the models stay loaded
        started = true
        minIntervalNs = intent.getIntExtra("min_interval_ms", 0) * 1_000_000L
        showHud = intent.getBooleanExtra("hud", false)
        analysisSize = Size(intent.getIntExtra("analysis_w", ANALYSIS_SIZE.width), intent.getIntExtra("analysis_h", ANALYSIS_SIZE.height))
        val eval = intent.getBooleanExtra("eval", false)
        evalMode = intent.getStringExtra("eval_mode")
        // --es eval_fill photo: the size gate of the gallery photo check instead of the notebook's (parity keeps the latter)
        if (intent.getStringExtra("eval_fill") == "photo") evalFillMin = Config.PHOTO_FILL_MIN
        if (eval) screen.value = Screen.Eval("loading models")
        else if (intent.getBooleanExtra("camera", false)) screen.value = Screen.Camera
        else intent.getStringExtra("demo")?.let { screen.value = demoScreen(it) }
        val threads = intent.getIntExtra("threads", Runtime.getRuntime().availableProcessors())
        val fp16 = intent.getBooleanExtra("fp16", true)
        worker.execute {
            try {
                val t0 = System.nanoTime()
                val e = Environment.create().also { env = it }
                Log.i(TAG, "LiteRT CPU: threads=$threads forceFp16=$fp16")
                val assets = getApplication<Application>().assets
                fun load(file: String) = LiteRtModel(assets, file, e, threads, fp16)
                val p = Pipeline(load(Config.STAGE0_MODEL), load(Config.GLARE_MODEL), load(Config.ORI_MODEL), load(Config.STAGE1_MODEL))
                Log.i(TAG, "models loaded in ${"%.0f".format((System.nanoTime() - t0) / 1e6)} ms")
                val t1 = System.nanoTime()
                p.warmUp()  // before the first live frame: the analyzer runs on this same worker thread
                Log.i(TAG, "warm-up in ${"%.0f".format((System.nanoTime() - t1) / 1e6)} ms ${p.timings}")
                pipeline = p
                ready.value = true
                if (eval) runEval(p)
            } catch (t: Throwable) {
                Log.e(TAG, "the pipeline failed to load", t)
                loadFailed.value = true
            }
        }
    }

    /** `--es demo processing|verified|failed|glare_failed|photo_failed`: a screen with a synthetic placeholder card, for screenshots
     *  and the demo video (no real CNIC may appear in the report, proposal section 5.4). */
    private fun demoScreen(name: String): Screen {
        val smart = Config.STAGE1_REQUIRED_CLASSES.getValue("smart")
        val card = Bitmap.createBitmap(Config.RECTIFIED_WIDTH, Config.RECTIFIED_HEIGHT, Bitmap.Config.ARGB_8888).apply {
            eraseColor(0xFFE3F1E9.toInt())
            val ink = android.graphics.Paint().apply { color = 0xFF9CC9B0.toInt() }
            android.graphics.Canvas(this).run {  // photo box, header and four text lines
                drawRoundRect(60f, 170f, 280f, 450f, 20f, 20f, ink)
                drawRoundRect(60f, 60f, 520f, 105f, 22f, 22f, ink)
                for ((i, len) in listOf(420f, 310f, 370f, 240f).withIndex()) drawRoundRect(340f, 190f + i * 72f, 340f + len, 222f + i * 72f, 16f, 16f, ink)
            }
        }
        return when (name) {
            "verified" -> Screen.Result(Outcome(true, "PASS", "smart", card, smart, emptyList(), fromGallery = false))
            "failed" -> Screen.Result(Outcome(false, "NON_CNIC", "smart", card, smart.drop(2), smart.take(2), fromGallery = false))
            "glare_failed" -> Screen.Result(Outcome(false, "NON_CNIC", "smart", card, smart.drop(2), smart.take(2), fromGallery = false, glare = 0.12))
            "photo_failed" -> Screen.Result(Outcome(false, "TOO_FAR", null, null, emptyList(), emptyList(), fromGallery = true))
            else -> Screen.Processing
        }
    }

    fun openCamera() {
        hold.reset()
        guidance.value = null
        screen.value = Screen.Camera
    }

    fun goHome() {
        screen.value = Screen.Home
    }

    /** ImageProxy (RGBA_8888, possibly row-padded) -> BGR Mat, the cv2 layout every gate expects. Wraps the camera's
     *  direct buffer (row stride included) instead of copying it; call before image.close(). */
    private fun toBgr(image: ImageProxy): Mat {
        val plane = image.planes[0]
        val rgba = Mat(image.height, image.width, CvType.CV_8UC4, plane.buffer, plane.rowStride.toLong())
        return Mat().also { Imgproc.cvtColor(rgba, it, Imgproc.COLOR_RGBA2BGR); rgba.release() }
    }

    /** Live phase on one camera frame (runs on the worker thread). */
    fun analyze(image: ImageProxy) {
        val p = pipeline
        val t0 = System.nanoTime()
        if (screen.value != Screen.Camera || p == null || t0 - lastStart < minIntervalNs) { image.close(); return }
        lastStart = t0
        val orig = toBgr(image)
        image.close()
        p.timings.clear()
        val toBgrMs = (System.nanoTime() - t0) / 1e6
        val tr = System.nanoTime()
        val frame = Frame(orig)
        val resizeMs = (System.nanoTime() - tr) / 1e6
        val s0 = p.runStage0(frame, fillMin = Config.LIVE_FILL_MIN,
            glareMax = if (torchOn) Config.TORCH_GLARE_COVERAGE_THRESHOLD else Config.GLARE_COVERAGE_THRESHOLD)
        val liveMs = (System.nanoTime() - t0) / 1e6
        val frameW = orig.cols()
        val frameH = orig.rows()
        frame.release()
        orig.release()

        val now = System.nanoTime()
        frameTimes.addLast(now)
        while (frameTimes.size > 1 && now - frameTimes.first() > 2_000_000_000L) frameTimes.removeFirst()
        val fps = if (frameTimes.size > 1) (frameTimes.size - 1) / ((now - frameTimes.first()) / 1e9) else 0.0
        Log.i(TAG, "frame code=${s0.code} live_ms=${"%.1f".format(liveMs)} to_bgr=${"%.1f".format(toBgrMs)} " +
            "resize=${"%.1f".format(resizeMs)} ${p.timings} ${frameW}x$frameH fill=${fmt(s0.metrics["fill_ratio_guide"])} " +
            "glare=${fmt(s0.metrics["glare_pct"])} torch=$torchOn")  // fill / glare: for tuning the product thresholds
        val hud = if (!showHud) null else "live ${"%.0f".format(liveMs)} ms  ${"%.1f".format(fps)} fps  ${frameW}x$frameH\n" +
            p.timings.entries.joinToString(" ") { "${it.key.removeSuffix("_infer")}=${"%.0f".format(it.value)}" }
        val pass = s0.code == "PASS"
        val capture = hold.onFrame(pass)
        if (screen.value != Screen.Camera) { s0.native?.release(); return }  // the user left while this frame ran
        guidance.value = Guidance(s0.code, pass, hud)
        if (!capture) { s0.native?.release(); return }

        // ---- frame captured: the capture phase runs once, on this frame ----
        hold.reset()
        screen.value = Screen.Processing
        val shownAt = SystemClock.uptimeMillis()
        val t1 = System.nanoTime()
        val r = p.capture(s0)
        val captureMs = (System.nanoTime() - t1) / 1e6
        Log.i(TAG, "capture final=${r.finalStatus} capture_ms=${"%.1f".format(captureMs)} ${p.timings}")
        showResult(finish(r, fromGallery = false), shownAt)
    }

    /** The whole pipeline on a photo from the gallery picker. */
    fun checkPhoto(uri: Uri) {
        screen.value = Screen.Processing
        val shownAt = SystemClock.uptimeMillis()
        worker.execute {  // queued behind the model load, so the pipeline is there unless loading failed
            val app = getApplication<Application>()
            val tmp = File(app.cacheDir, "picked_photo")
            val failed = { code: String -> Outcome(false, code, null, null, emptyList(), emptyList(), fromGallery = true) }
            val outcome = try {
                val p = pipeline
                if (p == null) failed("LOAD_FAILED") else {
                    // through a file so the photo is decoded exactly as photo mode decodes it (EXIF rotation included)
                    app.contentResolver.openInputStream(uri)!!.use { input -> tmp.outputStream().use { input.copyTo(it) } }
                    val orig = Imgcodecs.imread(tmp.path)
                    if (orig.empty()) failed("UNREADABLE") else {
                        val frame = Frame(orig)
                        val r = p.runPipeline(frame, fillMin = Config.PHOTO_FILL_MIN)
                        frame.release(); orig.release()
                        Log.i(TAG, "photo code=${r.stage0.code} final=${r.finalStatus} ${p.timings} " +
                            "fill=${fmt(r.stage0.metrics["fill_ratio_guide"])} glare=${fmt(r.stage0.metrics["glare_pct"])}")
                        finish(r, fromGallery = true)
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "could not read the picked photo", e)
                failed("UNREADABLE")
            } finally {
                tmp.delete()  // an ID photo: never left behind
            }
            showResult(outcome, shownAt)
        }
    }

    /** Turns a pipeline result into what the result screen shows; keeps the validated crop (FR8) and frees the Mats. */
    private fun finish(r: PipelineResult, fromGallery: Boolean): Outcome {
        val ok = r.finalStatus == "PASS"
        if (ok) Imgcodecs.imwrite(File(getApplication<Application>().filesDir, "validated_crop.png").path, r.rectified)  // FR8
        val c = r.completeness
        val outcome = if (c == null) Outcome(false, r.stage0.code, null, null, emptyList(), emptyList(), fromGallery)
        else Outcome(ok, if (ok) "PASS" else c.code, c.cardType, r.rectified?.let(::toBitmap), c.present, c.missing, fromGallery,
            glare = r.stage0.metrics["glare_pct"] as? Double)
        r.annotated?.release(); r.rectified?.release(); r.stage0.native?.release()
        return outcome
    }

    private fun fmt(v: Any?) = (v as? Double)?.let { "%.4f".format(it) } ?: "-"

    private fun toBitmap(bgr: Mat): Bitmap {
        val rgba = Mat().also { Imgproc.cvtColor(bgr, it, Imgproc.COLOR_BGR2RGBA) }
        return Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888).also { Utils.matToBitmap(rgba, it); rgba.release() }
    }

    private fun showResult(outcome: Outcome, processingShownAt: Long) {
        main.postAtTime({
            if (screen.value == Screen.Processing) screen.value = Screen.Result(outcome)
        }, processingShownAt + MIN_PROCESSING_MS)
    }

    /** Offline evaluation: the full pipeline (both phases) on each image in <external files>/eval. */
    private fun runEval(p: Pipeline) {
        val dir = File(getApplication<Application>().getExternalFilesDir(null), "eval")
        val files = dir.listFiles { f -> f.extension.lowercase() in setOf("jpg", "jpeg", "png") }?.sortedBy { it.name }.orEmpty()
        val out = JSONArray()
        for ((i, f) in files.withIndex()) {
            screen.value = Screen.Eval("eval ${i + 1}/${files.size}: ${f.name}")
            val orig = Imgcodecs.imread(f.path)  // IMREAD_COLOR applies EXIF orientation, like exif_transpose
            if (orig.empty()) continue
            if (evalMode == "capture") {
                out.put(evalCapture(p, f, orig)); orig.release(); continue
            }
            val frame = Frame(orig)
            val r = p.runPipeline(frame, fillMin = evalFillMin)
            val s0 = r.stage0
            out.put(JSONObject().apply {
                put("image", f.name)
                put("code", s0.code)
                put("card_class", s0.cardClass ?: JSONObject.NULL)
                put("confidence", s0.confidence.toDouble())
                put("corners", s0.corners?.let { c -> JSONArray(c.map { JSONArray(listOf(it.x, it.y)) }) } ?: JSONObject.NULL)
                put("corners_source", s0.cornersSource)
                put("metrics", JSONObject(s0.metrics.mapValues { (_, v) -> toJson(v) }))
                put("final_status", r.finalStatus)
                r.completeness?.let { c ->
                    put("completeness", JSONObject().put("status", c.status).put("code", c.code).put("card_type", c.cardType)
                        .put("present", JSONArray(c.present)).put("missing", JSONArray(c.missing)))
                }
                put("detections", JSONArray(r.detections.map {
                    JSONObject().put("class_name", it.className).put("confidence", it.confidence.toDouble()).put("bbox", JSONArray(it.bbox.toList()))
                }))
                put("timings_ms", JSONObject(p.timings as Map<*, *>))
            })
            r.annotated?.release(); r.rectified?.release(); s0.native?.release()
            frame.release(); orig.release()
        }
        // world-readable so adb (conversion/parity_app.py) can pull it: app files are owner-only, and newer Android
        // (seen on 16) no longer lets the shell read them in Android/data
        File(dir, "results.json").apply { writeText(out.toString(1)); setReadable(true, false) }
        Log.i(TAG, "eval done: ${out.length()} images -> ${dir.path}/results.json")
        screen.value = Screen.Eval("eval done: ${out.length()} images")
    }

    /** `--es eval_mode capture`: the image is already the flat card crop the live gates hand over, so only the capture
     *  phase runs (orientation, resize + CLAHE, Stage 1, completeness). Stage 0 is skipped, so the card type comes from
     *  the file name (smart__* / legacy__*). For the FR3 / FR6 test-split checks (conversion/d5_testsplit.py). */
    private fun evalCapture(p: Pipeline, f: File, crop: Mat): JSONObject {
        p.timings.clear()
        val metrics = mutableMapOf<String, Any?>()
        val rectified = p.finalizeCapture(crop, metrics)
        val (dets, best) = p.runStage1(rectified)
        rectified.release()
        val type = f.name.substringBefore("__").takeIf { it in Config.STAGE1_REQUIRED_CLASSES }
        val c = p.verifyFieldCompleteness(best, type)
        return JSONObject().put("image", f.name).put("card_type", type ?: JSONObject.NULL)
            .put("orientation", toJson(metrics["orientation"]))
            .put("completeness", JSONObject().put("status", c.status).put("code", c.code)
                .put("present", JSONArray(c.present)).put("missing", JSONArray(c.missing)))
            .put("detections", JSONArray(dets.map {
                JSONObject().put("class_name", it.className).put("confidence", it.confidence.toDouble()).put("bbox", JSONArray(it.bbox.toList()))
            }))
            .put("timings_ms", JSONObject(p.timings as Map<*, *>))
    }

    private fun toJson(v: Any?): Any = when (v) {
        null -> JSONObject.NULL
        is Map<*, *> -> JSONObject(v.mapKeys { it.key.toString() }.mapValues { toJson(it.value) })
        is List<*> -> JSONArray(v.map { toJson(it) })
        is Float -> v.toDouble()
        else -> v
    }

    override fun onCleared() {
        worker.execute { pipeline?.close(); env?.close() }
        worker.shutdown()
    }
}
