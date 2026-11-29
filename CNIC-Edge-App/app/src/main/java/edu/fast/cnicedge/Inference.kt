package edu.fast.cnicedge

import android.content.res.AssetManager
import android.util.Log
import com.google.ai.edge.litert.Accelerator
import com.google.ai.edge.litert.CompiledModel
import com.google.ai.edge.litert.Environment
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.Inflater

// Inference layer: LiteRT CompiledModel on the CPU (XNNPACK), the runtime and settings chosen in
// conversion/ (DQ1): FP16 files, XNNPACK forced to FP16 arithmetic, 8 threads on the Infinix NOTE 11.

// tflite/delegates/xnnpack/xnnpack_delegate.h: LiteRT 2.3.0's default flags are QS8|QU8 (0x3, read back by
// conversion/litert_bench); FORCE_FP16 (0x4) is added on top, exactly as the benchmarks ran.
private const val XNN_DEFAULT_FLAGS = 0x3
private const val XNN_FORCE_FP16 = 0x4

class LiteRtModel(assets: AssetManager, private val file: String, env: Environment, threads: Int, forceFp16: Boolean) : Model {
    // CPUs without FP16 arithmetic (32-bit ARM, Cortex-A53/A73) cannot honour FORCE_FP16: fall back to FP32 maths.
    // shortcut: fallback not run on such a phone (none available), verify on one before relying on it
    private val model: CompiledModel = run {
        fun compile(fp16: Boolean) = CompiledModel.create(assets, file, CompiledModel.Options(Accelerator.CPU).apply {
            cpuOptions = CompiledModel.CpuOptions(threads, XNN_DEFAULT_FLAGS or (if (fp16) XNN_FORCE_FP16 else 0), null)
        }, env)
        if (!forceFp16) compile(false) else try {
            compile(true)
        } catch (e: Exception) {
            Log.w("CNIC-Edge", "$file: FP16 arithmetic unavailable, using FP32 maths", e)
            compile(false)
        }
    }
    private val inputs = model.createInputBuffers()
    private val outputs = model.createOutputBuffers()
    override val names: Map<Int, String> = readNames(assets, file)

    override fun run(input: FloatArray): List<FloatArray> {
        inputs[0].writeFloat(input)
        model.run(inputs, outputs)
        return outputs.map { it.readFloat() }
    }

    override fun close() {
        (inputs + outputs).forEach { it.close() }
        model.close()
    }
}

/**
 * Class names from the metadata.json that ultralytics appends to its exports as a zip entry -- the model's own
 * id -> name mapping (proposal §6.1), never a hand-typed list. Empty for files without it (glare).
 */
fun readNames(assets: AssetManager, file: String): Map<Int, String> {
    val bytes = assets.open(file).use { it.readBytes() }
    val json = zipEntry(bytes, "metadata.json") ?: return emptyMap()
    val names = JSONObject(json).getJSONObject("names")
    return names.keys().asSequence().associate { it.toInt() to names.getString(it) }
}

/** The named entry of a zip appended to `data`, read from its local file header (stored or deflated). */
private fun zipEntry(data: ByteArray, name: String): String? {
    val buf = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
    val nameBytes = name.toByteArray()
    var p = data.size - 30
    while (p >= 0) {
        if (buf.getInt(p) == 0x04034b50 && buf.getShort(p + 26).toInt() == nameBytes.size &&
            data.copyOfRange(p + 30, p + 30 + nameBytes.size).contentEquals(nameBytes)
        ) {
            val method = buf.getShort(p + 8).toInt()
            val compSize = buf.getInt(p + 18)
            val size = buf.getInt(p + 22)
            val start = p + 30 + nameBytes.size + buf.getShort(p + 28)
            val raw = data.copyOfRange(start, start + compSize)
            return when (method) {
                0 -> String(raw)
                8 -> Inflater(true).run {
                    setInput(raw)
                    val out = ByteArray(size)
                    inflate(out)
                    end()
                    String(out)
                }
                else -> null
            }
        }
        p--
    }
    return null
}
