package io.github.zerodevi1.hlecg

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp

/**
 * Standalone, zero-dependency pure-Kotlin/JVM inference engine for HL-ECG (`ecg_hl_v1.hlw`).
 *
 * - Zero neural networks, zero gradient descent, zero ONNX/TFLite/native dependencies.
 * - Loads the dual-mode symmetric-INT8 `.hlw` binary (777.6 KiB total):
 *   - `std12` (509.0 KiB): Standard 12-lead ECG (I, II, III, aVR, aVL, aVF, V1..V6), 71 SCP + 5 superclasses.
 *   - `limb6` (268.6 KiB): Limb 6-lead ECG (I..aVF), enabling graceful degradation on right-precordial /
 *     posterior extended 12-lead ECGs (V3R..V5R, V7..V9) while masking precordial-only labels.
 */
class HlEcgEngine private constructor(
    val bundle: ModelBundle,
) {

    class QuantizedHlModel(
        val modeId: Int,
        val addAbs: Boolean,
        val useStage2: Boolean,
        val hasExtraS2: Boolean,
        val dRaw: Int,
        val absLimitDim: Int,
        val p1: Int,
        val cOut: Int,
        val p2: Int,
        val mean: FloatArray,
        val invStd: FloatArray,
        val w1Scale: FloatArray,
        val w1Q: ByteArray,      // [cOut * p1] row-major by class
        val b1: FloatArray,
        val w2Scale: FloatArray?,
        val w2Q: ByteArray?,     // [cOut * p2] row-major by class
        val b2: FloatArray?,
        val calA: FloatArray,
        val calB: FloatArray,
        val thresholds: FloatArray,
    ) {
        fun predictProbs(rawFeatures: FloatArray): FloatArray {
            require(rawFeatures.size == dRaw) {
                "HL feature size mismatch: got ${rawFeatures.size}, expected $dRaw"
            }
            val z1 = FloatArray(p1)
            for (i in 0 until dRaw) {
                val z = (rawFeatures[i] - mean[i]) * invStd[i]
                val bounded = z / (1f + abs(z) * 0.2f) // soft_bound(z, 5.0)
                z1[i] = bounded
                if (addAbs && i < absLimitDim) {
                    z1[dRaw + i] = abs(bounded)
                }
            }

            // Stage 1: per-class symmetric int8 dot product
            val s1 = FloatArray(cOut)
            for (c in 0 until cOut) {
                val rowOff = c * p1
                var acc = 0f
                for (i in 0 until p1) {
                    acc += z1[i] * w1Q[rowOff + i].toFloat()
                }
                s1[c] = acc * w1Scale[c] + b1[c]
            }

            // Stage 2: electrophysiological class co-occurrence secondary verification
            val sFinal = if (useStage2 && w2Q != null && w2Scale != null && b2 != null) {
                val z2 = FloatArray(p2)
                for (j in 0 until cOut) {
                    val sc = s1[j].coerceIn(-2.5f, 2.5f)
                    z2[j] = sc
                    z2[cOut + j] = if (sc > 0f) sc else 0f
                    z2[2 * cOut + j] = sc * sc
                }
                val s2 = FloatArray(cOut)
                for (c in 0 until cOut) {
                    val rowOff = c * p2
                    var acc = 0f
                    for (i in 0 until p2) {
                        acc += z2[i] * w2Q[rowOff + i].toFloat()
                    }
                    s2[c] = acc * w2Scale[c] + b2[c]
                }
                s2
            } else {
                s1
            }

            val probs = FloatArray(cOut)
            for (c in 0 until cOut) {
                val logit = (sFinal[c] * calA[c] + calB[c]).toDouble().coerceIn(-40.0, 40.0)
                probs[c] = (1.0 / (1.0 + exp(-logit))).toFloat()
            }
            return probs
        }
    }

    class ModelBundle(
        val std12: QuantizedHlModel,
        val limb6: QuantizedHlModel,
    )

    /**
     * Predict calibrated 76-target probabilities (71 PTB-XL SCP codes + 5 diagnostic superclasses)
     * from a 100 Hz, 10-second ECG matrix `sigMv100Hz[L][1000]` in millivolts (mV).
     * Lead order: I, II, III, aVR, aVL, aVF (, V1, V2, V3, V4, V5, V6).
     */
    fun predictRawProbs(sigMv100Hz: Array<FloatArray>, isStd12: Boolean): FloatArray {
        val feats = EcgHeuristicFeatureExtractor.extract(sigMv100Hz, isStd12)
        val model = if (isStd12) bundle.std12 else bundle.limb6
        return model.predictProbs(feats)
    }

    companion object {
        val STANDARD_12_LEADS = listOf("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
        val LIMB_6_LEADS = listOf("I", "II", "III", "aVR", "aVL", "aVF")

        /** Precordial-only SCP codes masked when degrading to Limb-6 on extended 12-lead ECGs. */
        val PRECORDIAL_ONLY_CODES: Set<String> = setOf(
            "AMI", "ASMI", "ALMI",
            "INJAS", "INJAL", "ISCAS", "ISCAN", "ISCAL",
            "VCLVH", "RVH", "SEHYP", "ANEUR", "LAO/LAE", "RAO/RAE",
            "PMI", "IPMI", "IPLMI",
        )

        fun fromBytes(bytes: ByteArray): HlEcgEngine = HlEcgEngine(parseHlw(bytes))

        fun parseHlw(bytes: ByteArray): ModelBundle {
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(bytes.size >= 12) { "HLW binary too short (${bytes.size} bytes)" }
            val magic = "${bb.get().toInt().toChar()}${bb.get().toInt().toChar()}" +
                "${bb.get().toInt().toChar()}${bb.get().toInt().toChar()}"
            require(magic == "HLE1") { "Invalid HLW magic: $magic" }
            val version = bb.int
            val nModels = bb.int
            require(version == 1 && nModels >= 2) { "Unsupported HLW version=$version nModels=$nModels" }

            fun readFloatArray(n: Int): FloatArray = FloatArray(n) { bb.float }
            fun readByteArray(n: Int): ByteArray = ByteArray(n).also { bb.get(it) }

            var std12: QuantizedHlModel? = null
            var limb6: QuantizedHlModel? = null
            repeat(nModels) {
                val modeId = bb.int
                val flags = bb.int
                val dRaw = bb.int
                val absLimitDim = bb.int
                val p1 = bb.int
                val cOut = bb.int
                val p2 = bb.int

                val addAbs = (flags and 1) != 0
                val useStage2 = (flags and 2) != 0
                val hasExtraS2 = (flags and 4) != 0

                val mean = readFloatArray(dRaw)
                val invStd = readFloatArray(dRaw)
                val w1Scale = readFloatArray(cOut)
                val w1Q = readByteArray(cOut * p1)
                val b1 = readFloatArray(cOut)

                val w2Scale = if (useStage2 && p2 > 0) readFloatArray(cOut) else null
                val w2Q = if (useStage2 && p2 > 0) readByteArray(cOut * p2) else null
                val b2 = if (useStage2 && p2 > 0) readFloatArray(cOut) else null

                val calA = readFloatArray(cOut)
                val calB = readFloatArray(cOut)
                val thresholds = readFloatArray(cOut)

                val model = QuantizedHlModel(
                    modeId, addAbs, useStage2, hasExtraS2, dRaw, absLimitDim, p1, cOut, p2,
                    mean, invStd, w1Scale, w1Q, b1, w2Scale, w2Q, b2, calA, calB, thresholds,
                )
                if (modeId == 0) std12 = model else if (modeId == 1) limb6 = model
            }
            return ModelBundle(
                std12 = std12 ?: error("Missing std12 model in HLW"),
                limb6 = limb6 ?: error("Missing limb6 model in HLW"),
            )
        }
    }
}
