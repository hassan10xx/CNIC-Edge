package edu.fast.cnicedge

// CONFIG and MESSAGES from current_work_done.ipynb cell 0. Keep in sync with the notebook: the gates are
// only validated at these values.
object Config {
    // ---------------- Stage 0: card localization / quality gate ----------------
    const val WORKING_MAX_DIM = 960

    const val MIN_DET_CONFIDENCE = 0.55f
    const val ASPECT_MIN = 1.586 * 0.40
    const val ASPECT_MAX = 1.586 * 2.20
    const val MIN_QUAD_AREA_FRAC = 0.03
    const val PARALLEL_TOL_DEG = 12.0

    const val EDGE_MARGIN_PCT = 0.015
    const val MAX_TILT_DEG = 13.0
    const val PERSPECTIVE_RATIO_TOL = 0.30

    const val GUIDE_BOX_TARGET_FILL_MIN = 0.35
    const val GUIDE_BOX_TARGET_FILL_MAX = 0.92
    const val GUIDE_BOX_CENTER_TOL_FRAC = 0.20

    const val RECTIFIED_WIDTH = 900
    const val RECTIFIED_HEIGHT = 570
    const val BLUR_THRESHOLD = 60.0
    const val DARK_LUMA = 60.0
    const val BRIGHT_LUMA = 235.0
    const val OCCLUSION_MAX_PCT = 0.12

    const val MIN_NATIVE_CARD_WIDTH = 320
    const val MIN_NATIVE_CARD_HEIGHT = 320
    const val MIN_EFFECTIVE_RES_FRAC = 0.55
    // ENABLE_RESAMPLING_CHECK is False in the notebook, so check_resampling_periodicity is not ported.

    const val GLARE_MODEL_IMG_SIZE = 512
    const val GLARE_MODEL_PROB_THRESHOLD = 0.5f
    const val GLARE_COVERAGE_THRESHOLD = 0.08

    // ---------------- Product tuning (not from the notebook) ----------------
    // Chosen after hands-on use on 2026-11-29 and one logged session (each live frame logs fill and glare).
    // Photo-eval mode (conversion/parity_app.py) keeps the notebook's values above, so the parity check still
    // compares like with like.
    // Live camera: card >= 65 % of the view width (the notebook's 0.35 needed 86 %: corners had to touch the guide).
    // Logged session: the user held the card at fill 0.18-0.33, median 0.25; at 0.25, 37 frames were TOO_FAR at 0.18-0.25.
    // At 65 % the card is still 780 x 490 px in the 1600x1200 frame, well above the 320 px resolution gate.
    const val LIVE_FILL_MIN = 0.20
    const val PHOTO_FILL_MIN = 0.12  // gallery photo: card >= ~50 % of a portrait photo's width; LOW_RES / UPSCALED still guard quality
    // Glare: the app uses the notebook's GLARE_COVERAGE_THRESHOLD (8 %) and a stricter limit while the torch is on
    // (user decision 2026-11-29). 15 % and 10 % were tried the same day and were too loose: captures at 9.9 % and
    // 12.8 % glare got through with light hiding a field. Logged readings on a genuine card under indoor light were
    // 6.2-16.1 %, and 6.2-12.8 % with the torch on, so expect frequent GLARE guidance and almost always with the torch.
    const val TORCH_GLARE_COVERAGE_THRESHOLD = 0.04
    // A failed field check with at least this much glare on the card is explained to the user as glare.
    const val GLARE_SUSPECT_FLOOR = 0.02

    // ---------------- Stage 0.4: document orientation classifier ----------------
    const val ORI_IMG_SIZE = 224
    const val ORI_CHECK_ENABLED = true

    // ---------------- Stage 1: field detection model ----------------
    const val STAGE1_MIN_CONFIDENCE = 0.40f
    const val STAGE1_IOU_THRESHOLD = 0.45f
    const val STAGE1_IMG_SIZE = 640

    // ultralytics predict() defaults the notebook relies on for Stage 0 (it passes no conf/iou)
    const val STAGE0_IMG_SIZE = 640
    const val STAGE0_CONF = 0.25f

    // ---------------- Stage 0 -> Stage 1 card-type handoff ----------------
    val STAGE0_TO_CARD_TYPE = mapOf("front_smart" to "smart", "legacy_front" to "legacy")

    val STAGE1_REQUIRED_CLASSES = mapOf(
        "smart" to listOf(
            "CNIC-HHMI", "bdate", "country", "edate", "fname", "gender",
            "id", "idate", "nadra_logo", "name", "pak_logo", "picture", "signature",
        ),
        "legacy" to listOf(
            "CNIC-HHMI", "bdate", "fname", "gender", "id",
            "nadra_logo", "name", "picture", "signature",
        ),
    )

    // Model files (assets, copied from conversion/models by app/build.gradle.kts)
    const val STAGE0_MODEL = "stage0_seg_640_fp16.tflite"
    const val GLARE_MODEL = "glare_512_fp16.tflite"
    const val ORI_MODEL = "orient_cls_224_fp16.tflite"
    const val STAGE1_MODEL = "stage1_det_640_fp16.tflite"
}

val MESSAGES = mapOf(
    "NO_CARD" to "Place your ID card inside the frame",
    "BACK_FACE" to "Turn the card over — show the front side",
    "CUT_OFF" to "Move the card back",
    "TOO_FAR" to "Move closer",
    "TOO_CLOSE" to "Move the card back",
    "TILTED" to "Hold the card straight and flat",
    "NOT_CENTERED" to "Center the card",
    "GLARE" to "Tilt the card to remove glare",
    "DARK" to "Move to better lighting",
    "BRIGHT" to "Move to less bright / avoid direct light",
    "OCCLUDED" to "Card not clear — remove fingers from the card",
    "BLUR" to "Image blurry — clean your lens / hold steady",
    "LOW_RES" to "Move closer — image resolution too low to read text clearly",
    "UPSCALED" to "Image appears low quality — retake with camera, don't use an edited/enlarged photo",
    "RESAMPLED" to "Image appears edited or resized — please retake with camera directly",
    "PASS" to "Looks good — hold steady",
    "NON_CNIC" to "Card does not match expected layout — required fields missing",
    "NOT_A_FRONT_CARD" to "Back side or unrecognized card face — field check skipped",
)
