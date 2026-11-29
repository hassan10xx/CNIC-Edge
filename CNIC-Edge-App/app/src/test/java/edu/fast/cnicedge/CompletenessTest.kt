package edu.fast.cnicedge

import org.junit.Assert.assertEquals
import org.junit.Test

/** FR6 completeness gate: 13 fields on a smart front, 9 on a legacy front. Plain JVM test (no model or OpenCV call). */
class CompletenessTest {
    private object Unused : Model {
        override val names = emptyMap<Int, String>()
        override fun run(input: FloatArray): List<FloatArray> = error("not called")
        override fun close() {}
    }

    private val p = Pipeline(Unused, Unused, Unused, Unused)
    private val smart = Config.STAGE1_REQUIRED_CLASSES.getValue("smart").associateWith { 0.9f }
    private val legacy = Config.STAGE1_REQUIRED_CLASSES.getValue("legacy").associateWith { 0.9f }

    @Test fun requiredFieldCounts() {
        assertEquals(13, smart.size)
        assertEquals(9, legacy.size)
    }

    @Test fun allFieldsPresentPasses() {
        assertEquals("PASS", p.verifyFieldCompleteness(smart, "smart").code)
        assertEquals("PASS", p.verifyFieldCompleteness(legacy, "legacy").code)
    }

    @Test fun aMissingFieldIsNonCnicAndNamed() {
        val c = p.verifyFieldCompleteness(smart - "signature", "smart")
        assertEquals("FAIL", c.status)
        assertEquals("NON_CNIC", c.code)
        assertEquals(listOf("signature"), c.missing)
        // a legacy card's 9 fields are not enough for a smart front
        assertEquals(listOf("country", "edate", "idate", "pak_logo"), p.verifyFieldCompleteness(legacy, "smart").missing)
    }

    @Test fun backFaceIsNotFieldChecked() {
        val c = p.verifyFieldCompleteness(smart, null)
        assertEquals("SKIPPED", c.status)
        assertEquals("NOT_A_FRONT_CARD", c.code)
    }
}
