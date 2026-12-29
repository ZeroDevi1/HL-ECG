package io.github.zerodevi1.hlecg

import java.io.File
import kotlin.math.abs

/**
 * Zero-dependency standalone JVM parity runner for HL-ECG.
 *
 * Compiles and runs with plain `kotlinc` + `java` (no Android SDK, no JUnit, no JSON libraries needed):
 *   kotlinc kotlin/EcgHeuristicFeatureExtractor.kt kotlin/HlEcgEngine.kt kotlin/HlEcgParityTest.kt \
 *       -include-runtime -d hl_parity.jar
 *   java -jar hl_parity.jar assets/ecg_hl_v1.hlw kotlin/test_data/ecg_hl_golden.json
 */
fun main(args: Array<String>) {
    val hlwPath = args.getOrNull(0) ?: "assets/ecg_hl_v1.hlw"
    val goldenPath = args.getOrNull(1) ?: "kotlin/test_data/ecg_hl_golden.json"

    val hlwBytes = File(hlwPath).readBytes()
    val engine = HlEcgEngine.fromBytes(hlwBytes)
    @Suppress("UNCHECKED_CAST")
    val root = MinimalJson.parse(File(goldenPath).readText()) as Map<String, Any?>
    @Suppress("UNCHECKED_CAST")
    val cases = root["cases"] as List<Map<String, Any?>>

    var maxFeatDiff = 0.0
    var maxProb12 = 0.0
    var maxProb6 = 0.0
    var ns12 = 0L
    var ns6 = 0L

    for (c in cases) {
        val tag = c["case_tag"] as String
        @Suppress("UNCHECKED_CAST")
        val rawUv = c["raw_uv_12x1000"] as List<List<Number>>
        val sig12 = Array(12) { l -> FloatArray(1000) { t -> rawUv[l][t].toInt() / 1000f } }
        val sig6 = Array(6) { l -> sig12[l] }

        val feats12 = EcgHeuristicFeatureExtractor.extract(sig12, isStd12 = true)
        @Suppress("UNCHECKED_CAST")
        val expFeat = c["std12_feat_first32"] as List<Number>
        for (i in expFeat.indices) {
            maxFeatDiff = maxOf(maxFeatDiff, abs(feats12[i].toDouble() - expFeat[i].toDouble()))
        }

        val t0 = System.nanoTime()
        val p12 = engine.predictRawProbs(sig12, isStd12 = true)
        ns12 += System.nanoTime() - t0

        @Suppress("UNCHECKED_CAST")
        val exp12 = c["std12_probs_76"] as List<Number>
        for (i in 0 until 76) {
            val d = abs(p12[i].toDouble() - exp12[i].toDouble())
            maxProb12 = maxOf(maxProb12, d)
            check(d < 1e-4) { "Std12 parity failed on $tag class=$i diff=$d" }
        }

        val t1 = System.nanoTime()
        val p6 = engine.predictRawProbs(sig6, isStd12 = false)
        ns6 += System.nanoTime() - t1

        @Suppress("UNCHECKED_CAST")
        val exp6 = c["limb6_probs_76"] as List<Number>
        for (i in 0 until 76) {
            val d = abs(p6[i].toDouble() - exp6[i].toDouble())
            maxProb6 = maxOf(maxProb6, d)
            check(d < 1e-4) { "Limb6 parity failed on $tag class=$i diff=$d" }
        }
    }

    val avg12 = ns12 / 1e6 / cases.size
    val avg6 = ns6 / 1e6 / cases.size
    println(
        "[HL-Kotlin-Parity OK] cases=${cases.size} hlw=${hlwBytes.size / 1024}KiB " +
            "maxFeat32Diff=${"%.6f".format(maxFeatDiff)} " +
            "maxProbDiffStd12=${"%.6f".format(maxProb12)} " +
            "maxProbDiffLimb6=${"%.6f".format(maxProb6)} " +
            "avgMs(std12=${"%.2f".format(avg12)}, limb6=${"%.2f".format(avg6)})"
    )
}

/** Tiny self-contained recursive-descent JSON parser so zero external dependencies are needed. */
private object MinimalJson {
    fun parse(text: String): Any? = Parser(text).parseValue()

    private class Parser(private val s: String) {
        private var pos = 0

        private fun skipWs() {
            while (pos < s.length && s[pos].isWhitespace()) pos++
        }

        fun parseValue(): Any? {
            skipWs()
            return when (val ch = s[pos]) {
                '{' -> parseObject()
                '[' -> parseArray()
                '"' -> parseString()
                't' -> { pos += 4; true }
                'f' -> { pos += 5; false }
                'n' -> { pos += 4; null }
                else -> parseNumber()
            }
        }

        private fun parseObject(): Map<String, Any?> {
            pos++ // '{'
            val map = LinkedHashMap<String, Any?>()
            skipWs()
            if (s[pos] == '}') { pos++; return map }
            while (true) {
                skipWs()
                val k = parseString()
                skipWs(); pos++ // ':'
                map[k] = parseValue()
                skipWs()
                if (s[pos] == ',') { pos++ } else { pos++; break }
            }
            return map
        }

        private fun parseArray(): List<Any?> {
            pos++ // '['
            val list = ArrayList<Any?>()
            skipWs()
            if (s[pos] == ']') { pos++; return list }
            while (true) {
                list.add(parseValue())
                skipWs()
                if (s[pos] == ',') { pos++ } else { pos++; break }
            }
            return list
        }

        private fun parseString(): String {
            pos++ // '"'
            val sb = StringBuilder()
            while (s[pos] != '"') {
                val c = s[pos++]
                if (c == '\\') {
                    val esc = s[pos++]
                    sb.append(
                        when (esc) {
                            '"', '\\', '/' -> esc
                            'n' -> '\n'
                            'r' -> '\r'
                            't' -> '\t'
                            else -> esc
                        }
                    )
                } else {
                    sb.append(c)
                }
            }
            pos++ // '"'
            return sb.toString()
        }

        private fun parseNumber(): Number {
            val start = pos
            if (s[pos] == '-') pos++
            while (pos < s.length && (s[pos].isDigit() || s[pos] in ".eE+-")) pos++
            val tok = s.substring(start, pos)
            return if ('.' in tok || 'e' in tok || 'E' in tok) tok.toDouble() else tok.toLong()
        }
    }
}
