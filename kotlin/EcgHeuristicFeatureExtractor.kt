package io.github.zerodevi1.hlecg

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cbrt
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 纯 Kotlin 确定性启发式学习（HL）心电特征提取器（v3）。
 * - 零神经网络、零 ONNX Runtime、零原生库依赖。
 * - 与离线脚本 `scripts/hl_features.py` (`version="v3"`) 逐算子对齐，确保跨端浮点一致性。
 * - 支持两种模式：
 *   - `std12`: 标准 12 导联（I, II, III, aVR, aVL, aVF, V1–V6），输出 4,766 维特征；
 *   - `limb6`: 肢体 6 导联（I, II, III, aVR, aVL, aVF），输出 2,412 维特征，供右胸/后壁扩展 12 导联使用。
 */
object EcgHeuristicFeatureExtractor {

    private const val T_SAMPLES = 1000
    private const val FFT_N = 1024

    // 全部 84 个 MiniROCKET 长度-9 零和核：从 0..8 选 3 个位置权重 +2，其余 6 个位置权重 -1
    private val ALL_84_KERNELS: Array<IntArray> = buildList {
        for (a in 0 until 9) {
            for (b in a + 1 until 9) {
                for (c in b + 1 until 9) {
                    add(intArrayOf(a, b, c))
                }
            }
        }
    }.toTypedArray()

    private val TEMPLATE_KERNELS_14: Array<IntArray> = Array(14) { i -> ALL_84_KERNELS[i * 3] }
    private val SIGNAL_KERNELS_42: Array<IntArray> = Array(42) { i -> ALL_84_KERNELS[i * 2] }

    private val TEMPLATE_DILATIONS = intArrayOf(1, 2, 4)
    private val SIGNAL_DILATIONS = intArrayOf(1, 2, 4, 8, 16, 32)

    private val SPECTRAL_BANDS_HZ: Array<DoubleArray> = arrayOf(
        doubleArrayOf(0.5, 2.0),
        doubleArrayOf(2.0, 4.0),
        doubleArrayOf(4.0, 6.5),
        doubleArrayOf(6.5, 9.5),
        doubleArrayOf(9.5, 15.0),
        doubleArrayOf(15.0, 22.0),
        doubleArrayOf(22.0, 32.0),
        doubleArrayOf(32.0, 45.0),
    )

    private class SpatialTerm(val lead: Int, val coeff: Float)

    private val SPATIAL_STD12: Array<Array<SpatialTerm>> = arrayOf(
        arrayOf(SpatialTerm(0, 1.0f)),
        arrayOf(SpatialTerm(1, 1.0f)),
        arrayOf(SpatialTerm(2, 1.0f)),
        arrayOf(SpatialTerm(3, 1.0f)),
        arrayOf(SpatialTerm(4, 1.0f)),
        arrayOf(SpatialTerm(5, 1.0f)),
        arrayOf(SpatialTerm(6, 1.0f)),
        arrayOf(SpatialTerm(7, 1.0f)),
        arrayOf(SpatialTerm(8, 1.0f)),
        arrayOf(SpatialTerm(9, 1.0f)),
        arrayOf(SpatialTerm(10, 1.0f)),
        arrayOf(SpatialTerm(11, 1.0f)),
        arrayOf(SpatialTerm(1, 0.5f), SpatialTerm(2, 0.5f), SpatialTerm(5, 0.5f)),
        arrayOf(SpatialTerm(6, 0.5f), SpatialTerm(7, 0.5f), SpatialTerm(8, 0.5f)),
        arrayOf(SpatialTerm(9, 0.5f), SpatialTerm(10, 0.5f), SpatialTerm(11, 0.5f)),
        arrayOf(SpatialTerm(1, 0.7f), SpatialTerm(4, -0.7f)),
        arrayOf(SpatialTerm(6, 0.7f), SpatialTerm(11, -0.7f)),
        arrayOf(SpatialTerm(6, 0.7f), SpatialTerm(11, 0.7f)),
        arrayOf(SpatialTerm(7, -0.7f), SpatialTerm(9, 0.7f)),
        arrayOf(SpatialTerm(8, -0.7f), SpatialTerm(10, 0.7f)),
        arrayOf(SpatialTerm(0, 0.7f), SpatialTerm(5, 0.7f)),
        arrayOf(SpatialTerm(0, 0.7f), SpatialTerm(5, -0.7f)),
        arrayOf(SpatialTerm(1, 0.7f), SpatialTerm(6, 0.7f)),
        arrayOf(SpatialTerm(3, 0.7f), SpatialTerm(10, 0.7f)),
    )

    private val SPATIAL_LIMB6: Array<Array<SpatialTerm>> = arrayOf(
        arrayOf(SpatialTerm(0, 1.0f)),
        arrayOf(SpatialTerm(1, 1.0f)),
        arrayOf(SpatialTerm(2, 1.0f)),
        arrayOf(SpatialTerm(3, 1.0f)),
        arrayOf(SpatialTerm(4, 1.0f)),
        arrayOf(SpatialTerm(5, 1.0f)),
        arrayOf(SpatialTerm(1, 0.5f), SpatialTerm(2, 0.5f), SpatialTerm(5, 0.5f)),
        arrayOf(SpatialTerm(0, 0.7f), SpatialTerm(4, 0.7f)),
        arrayOf(SpatialTerm(1, 0.7f), SpatialTerm(4, -0.7f)),
        arrayOf(SpatialTerm(0, 0.7f), SpatialTerm(5, 0.7f)),
        arrayOf(SpatialTerm(0, 0.7f), SpatialTerm(5, -0.7f)),
        arrayOf(SpatialTerm(1, 0.7f), SpatialTerm(3, -0.7f)),
    )

    /**
     * 提取单个 100 Hz、10 秒（1000 点）mV 心电矩阵 `[L][1000]` 的 v3 特征向量 `[f0, f1, f3, f2]`。
     */
    fun extract(sigMv: Array<FloatArray>, isStd12: Boolean): FloatArray {
        val nLeads = if (isStd12) 12 else 6
        require(sigMv.size >= nLeads) { "Expected at least $nLeads leads, got ${sigMv.size}" }
        val xRaw = Array(nLeads) { l -> sigMv[l] }

        // 0.61s 零相位对称滑窗去基线
        val xClean = Array(nLeads) { l ->
            val base = movingAverage1d(xRaw[l], 30)
            FloatArray(T_SAMPLES) { t -> xRaw[l][t] - base[t] }
        }
        val dx = Array(nLeads) { FloatArray(T_SAMPLES) }
        val ddx = Array(nLeads) { FloatArray(T_SAMPLES) }
        computeDerivatives(xClean, dx, ddx)

        val f0 = extractV0Stats(xRaw, xClean, dx, ddx)
        val peaks = detectRPeaks100Hz(xClean, dx)
        val (f1, tpl) = extractV1Clinical(xClean, dx, peaks, isStd12)
        val f3 = extractV3Targeted(xRaw, xClean, peaks, isStd12)
        val f2 = extractV2SpectralAndKernels(xClean, tpl, isStd12)

        val out = FloatArray(f0.size + f1.size + f3.size + f2.size)
        var pos = 0
        System.arraycopy(f0, 0, out, pos, f0.size); pos += f0.size
        System.arraycopy(f1, 0, out, pos, f1.size); pos += f1.size
        System.arraycopy(f3, 0, out, pos, f3.size); pos += f3.size
        System.arraycopy(f2, 0, out, pos, f2.size)
        for (i in out.indices) {
            if (!out[i].isFinite()) out[i] = 0f
        }
        return out
    }

    private fun movingAverage1d(x: FloatArray, radius: Int): FloatArray {
        val n = x.size
        if (radius <= 0 || n == 0) return x.copyOf()
        val cs = DoubleArray(n + 1)
        var acc = 0.0
        for (i in 0 until n) {
            acc += x[i].toDouble()
            cs[i + 1] = acc
        }
        val out = FloatArray(n)
        for (i in 0 until n) {
            val lo = max(0, i - radius)
            val hi = min(n, i + radius + 1)
            out[i] = ((cs[hi] - cs[lo]) / (hi - lo)).toFloat()
        }
        return out
    }

    private fun computeDerivatives(x: Array<FloatArray>, dx: Array<FloatArray>, ddx: Array<FloatArray>) {
        for (l in x.indices) {
            val xl = x[l]
            val d1 = dx[l]
            val d2 = ddx[l]
            d1[0] = xl[1] - xl[0]
            d1[T_SAMPLES - 1] = xl[T_SAMPLES - 1] - xl[T_SAMPLES - 2]
            for (t in 1 until T_SAMPLES - 1) {
                d1[t] = 0.5f * (xl[t + 1] - xl[t - 1])
                d2[t] = xl[t + 1] - 2f * xl[t] + xl[t - 1]
            }
        }
    }

    private fun percentileFloat(arr: FloatArray, q: Double): Double {
        val sorted = arr.copyOf()
        sorted.sort()
        return percentileSortedFloat(sorted, q)
    }

    private fun percentileSortedFloat(sorted: FloatArray, q: Double): Double {
        val n = sorted.size
        if (n == 0) return 0.0
        if (n == 1) return sorted[0].toDouble()
        val pos = (q / 100.0) * (n - 1)
        val lo = floor(pos).toInt().coerceIn(0, n - 1)
        val hi = min(n - 1, lo + 1)
        val frac = pos - lo
        return sorted[lo].toDouble() + frac * (sorted[hi].toDouble() - sorted[lo].toDouble())
    }

    private fun percentileDouble(arr: DoubleArray, q: Double): Double {
        val sorted = arr.copyOf()
        sorted.sort()
        val n = sorted.size
        if (n == 0) return 0.0
        if (n == 1) return sorted[0]
        val pos = (q / 100.0) * (n - 1)
        val lo = floor(pos).toInt().coerceIn(0, n - 1)
        val hi = min(n - 1, lo + 1)
        val frac = pos - lo
        return sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }

    private fun medianFloatSlice(arr: FloatArray, from: Int, toExclusive: Int): Float {
        val len = toExclusive - from
        if (len <= 0) return 0f
        val tmp = FloatArray(len) { arr[from + it] }
        tmp.sort()
        val mid = len / 2
        return if (len % 2 == 1) tmp[mid] else 0.5f * (tmp[mid - 1] + tmp[mid])
    }

    private fun detectRPeaks100Hz(xClean: Array<FloatArray>, dx: Array<FloatArray>): IntArray {
        val nLeads = xClean.size
        val invL = 1.0 / nLeads
        val sv = FloatArray(T_SAMPLES)
        val vEnergy = FloatArray(T_SAMPLES)
        for (t in 0 until T_SAMPLES) {
            var sD = 0.0
            var sE = 0.0
            for (l in 0 until nLeads) {
                val dv = dx[l][t].toDouble()
                val xv = xClean[l][t].toDouble()
                sD += dv * dv
                sE += xv * xv
            }
            sv[t] = sqrt(sD * invL).toFloat()
            vEnergy[t] = sqrt(sE * invL).toFloat()
        }
        val svEnv = movingAverage1d(sv, 3)
        val svSorted = svEnv.copyOf().also { it.sort() }
        val p98 = percentileSortedFloat(svSorted, 98.0)
        val med = percentileSortedFloat(svSorted, 50.0)
        val thr = max(0.30 * p98, max(2.6 * med, 0.012))

        val candT = IntArray(T_SAMPLES)
        val candV = DoubleArray(T_SAMPLES)
        var candCount = 0
        for (t in 2 until T_SAMPLES - 2) {
            val v = svEnv[t].toDouble()
            if (v >= thr && v >= svEnv[t - 1].toDouble() && v >= svEnv[t + 1].toDouble()) {
                candT[candCount] = t
                candV[candCount] = v
                candCount++
            }
        }
        val order = Array(candCount) { it }
        order.sortWith(compareByDescending<Int> { candV[it] }.thenBy { candT[it] })

        val blocked = BooleanArray(T_SAMPLES)
        val peaks = ArrayList<Int>(24)
        for (oi in order) {
            val t = candT[oi]
            if (blocked[t]) continue
            val lo = max(1, t - 4)
            val hi = min(T_SAMPLES - 1, t + 5)
            var best = lo
            var bestV = vEnergy[lo]
            for (k in lo + 1 until hi) {
                if (vEnergy[k] > bestV) {
                    bestV = vEnergy[k]
                    best = k
                }
            }
            peaks.add(best)
            val bLo = max(0, best - 26)
            val bHi = min(T_SAMPLES, best + 27)
            for (k in bLo until bHi) blocked[k] = true
        }
        peaks.sort()
        return IntArray(peaks.size) { peaks[it] }
    }

    private fun extractV0Stats(
        xRaw: Array<FloatArray>,
        xClean: Array<FloatArray>,
        dx: Array<FloatArray>,
        ddx: Array<FloatArray>,
    ): FloatArray {
        val nLeads = xClean.size
        val out = FloatArray(nLeads * 20)
        val qs = doubleArrayOf(2.0, 10.0, 25.0, 50.0, 75.0, 90.0, 98.0)
        for (l in 0 until nLeads) {
            val xc = xClean[l]
            val xr = xRaw[l]
            val d1 = dx[l]
            val d2 = ddx[l]

            var sum = 0.0
            var absSum = 0.0
            var sqSum = 0.0
            var maxV = xc[0].toDouble()
            var minV = xc[0].toDouble()
            var d1Sq = 0.0
            var d1MaxAbs = 0.0
            var d2Sq = 0.0
            var zcX = 0
            var zcD = 0
            var driftSum = 0.0
            var driftSq = 0.0

            for (t in 0 until T_SAMPLES) {
                val v = xc[t].toDouble()
                sum += v
                absSum += abs(v)
                sqSum += v * v
                if (v > maxV) maxV = v
                if (v < minV) minV = v

                val dv1 = d1[t].toDouble()
                d1Sq += dv1 * dv1
                val ad1 = abs(dv1)
                if (ad1 > d1MaxAbs) d1MaxAbs = ad1

                val dv2 = d2[t].toDouble()
                d2Sq += dv2 * dv2

                val dr = xr[t].toDouble() - v
                driftSum += dr
                driftSq += dr * dr

                if (t < T_SAMPLES - 1) {
                    if (xc[t] * xc[t + 1] < 0f) zcX++
                    if (d1[t] * d1[t + 1] < 0f) zcD++
                }
            }
            val mean = sum / T_SAMPLES
            var varSum = 0.0
            for (t in 0 until T_SAMPLES) {
                val d = xc[t].toDouble() - mean
                varSum += d * d
            }
            val std = sqrt(varSum / T_SAMPLES)
            val invS = 1.0 / (std + 1e-4)
            var skewSum = 0.0
            var kurtSum = 0.0
            for (t in 0 until T_SAMPLES) {
                val z = xc[t].toDouble() * invS
                val z2 = z * z
                skewSum += z2 * z
                kurtSum += z2 * z2
            }
            val skew = skewSum / T_SAMPLES
            val kurt = kurtSum / T_SAMPLES
            val skewSigned = ln(1.0 + abs(skew)) * if (skew < 0.0) -1.0 else 1.0
            val driftMean = driftSum / T_SAMPLES
            val driftStd = sqrt(max(0.0, driftSq / T_SAMPLES - driftMean * driftMean))

            val sorted = xc.copyOf().also { it.sort() }
            val off = l * 20
            out[off + 0] = mean.toFloat()
            out[off + 1] = std.toFloat()
            out[off + 2] = (absSum / T_SAMPLES).toFloat()
            out[off + 3] = sqrt(sqSum / T_SAMPLES).toFloat()
            out[off + 4] = maxV.toFloat()
            out[off + 5] = minV.toFloat()
            for (qi in 0 until 7) {
                out[off + 6 + qi] = percentileSortedFloat(sorted, qs[qi]).toFloat()
            }
            out[off + 13] = skewSigned.toFloat()
            out[off + 14] = ln(1.0 + max(0.0, kurt)).toFloat()
            out[off + 15] = sqrt(d1Sq / T_SAMPLES).toFloat()
            out[off + 16] = d1MaxAbs.toFloat()
            out[off + 17] = sqrt(d2Sq / T_SAMPLES).toFloat()
            out[off + 18] = (zcX.toDouble() / T_SAMPLES).toFloat()
            out[off + 19] = driftStd.toFloat()
        }
        return out
    }

    private fun extractV1Clinical(
        xClean: Array<FloatArray>,
        dx: Array<FloatArray>,
        peaks: IntArray,
        isStd12: Boolean,
    ): Pair<FloatArray, Array<FloatArray>> {
        val nLeads = xClean.size
        val pre = 30
        val post = 45
        val w = pre + post + 1 // 76

        // 1. RR & Rhythm dynamics (30 dims)
        val nBeats = peaks.size
        val rhythm = FloatArray(30)
        rhythm[0] = nBeats.toFloat()
        var rrMed = 80.0

        if (nBeats >= 2) {
            val m = nBeats - 1
            val rr = DoubleArray(m) { (peaks[it + 1] - peaks[it]) * 10.0 }
            rrMed = percentileDouble(rr, 50.0) / 10.0
            val rrMean = rr.average()
            var rrVar = 0.0
            var rrMin = rr[0]
            var rrMax = rr[0]
            for (v in rr) {
                val d = v - rrMean
                rrVar += d * d
                if (v < rrMin) rrMin = v
                if (v > rrMax) rrMax = v
            }
            val rrStd = sqrt(rrVar / m)
            val rrQ25 = percentileDouble(rr, 25.0)
            val rrQ75 = percentileDouble(rr, 75.0)
            val rrIqr = rrQ75 - rrQ25
            val medMs = rrMed * 10.0

            rhythm[1] = (60000.0 / max(rrMean, 150.0)).toFloat()
            rhythm[2] = (60000.0 / max(medMs, 150.0)).toFloat()
            rhythm[3] = (60000.0 / max(rrMax, 150.0)).toFloat()
            rhythm[4] = (60000.0 / max(rrMin, 150.0)).toFloat()
            rhythm[5] = rrMean.toFloat()
            rhythm[6] = medMs.toFloat()
            rhythm[7] = rrStd.toFloat()
            rhythm[8] = rrIqr.toFloat()
            rhythm[9] = rrMin.toFloat()
            rhythm[10] = rrMax.toFloat()
            rhythm[11] = (rrMax - rrMin).toFloat()
            rhythm[12] = (rrStd / (rrMean + 1e-3)).toFloat()
            rhythm[13] = (rrIqr / (medMs + 1e-3)).toFloat()
            rhythm[14] = (rrMin / (medMs + 1e-3)).toFloat()
            rhythm[15] = (rrMax / (medMs + 1e-3)).toFloat()

            val short80 = BooleanArray(m) { rr[it] < 0.80 * medMs }
            val short88 = BooleanArray(m) { rr[it] < 0.88 * medMs }
            val long118 = BooleanArray(m) { rr[it] > 1.18 * medMs }
            val long130 = BooleanArray(m) { rr[it] > 1.30 * medMs }
            rhythm[16] = (short80.count { it }.toDouble() / m).toFloat()
            rhythm[17] = (short88.count { it }.toDouble() / m).toFloat()
            rhythm[18] = (long118.count { it }.toDouble() / m).toFloat()
            rhythm[19] = (long130.count { it }.toDouble() / m).toFloat()

            if (m >= 2) {
                val dm = m - 1
                var drrSq = 0.0
                var c20 = 0
                var c50 = 0
                var c100 = 0
                var sThenL = 0
                for (i in 0 until dm) {
                    val drr = rr[i + 1] - rr[i]
                    drrSq += drr * drr
                    val ad = abs(drr)
                    if (ad > 20.0) c20++
                    if (ad > 50.0) c50++
                    if (ad > 100.0) c100++
                    if (short88[i] && long118[i + 1]) sThenL++
                }
                val rmssd = sqrt(drrSq / dm)
                val sd1 = rmssd / sqrt(2.0)
                val sd2 = sqrt(max(0.0, 2.0 * rrStd * rrStd - 0.5 * rmssd * rmssd))
                rhythm[20] = rmssd.toFloat()
                rhythm[21] = (rmssd / (rrMean + 1e-3)).toFloat()
                rhythm[22] = (c20.toDouble() / dm).toFloat()
                rhythm[23] = (c50.toDouble() / dm).toFloat()
                rhythm[24] = (c100.toDouble() / dm).toFloat()
                rhythm[25] = sd1.toFloat()
                rhythm[26] = sd2.toFloat()
                rhythm[27] = (sd1 / (sd2 + 1.0)).toFloat()
                rhythm[28] = (sThenL.toDouble() / dm).toFloat()
                if (m >= 4 && rrStd > 1e-3) {
                    var num = 0.0
                    var den = 0.0
                    for (i in 0 until m) {
                        val c = rr[i] - rrMean
                        den += c * c
                        if (i < m - 1) num += c * (rr[i + 1] - rrMean)
                    }
                    rhythm[29] = (num / (den + 1e-6)).toFloat()
                }
            }
        }

        // 2. Aligned beat extraction & median/IQR templates
        val interior = peaks.filter { it >= pre && it + post < T_SAMPLES }
        val validPeaks = if (interior.isNotEmpty()) interior else peaks.toList()
        val nVal = validPeaks.size
        val beats: Array<Array<FloatArray>>
        val tpl = Array(nLeads) { FloatArray(w) }
        val tplIqr = Array(nLeads) { FloatArray(w) }

        if (nVal > 0) {
            beats = Array(nVal) { bi ->
                val p = validPeaks[bi]
                val s0 = p - pre
                val s1 = p + post + 1
                Array(nLeads) { l ->
                    val seg = FloatArray(w)
                    val xl = xClean[l]
                    if (s0 >= 0 && s1 <= T_SAMPLES) {
                        System.arraycopy(xl, s0, seg, 0, w)
                    } else {
                        val dst0 = max(0, -s0)
                        val src0 = max(0, s0)
                        val src1 = min(T_SAMPLES, s1)
                        if (src1 > src0) System.arraycopy(xl, src0, seg, dst0, src1 - src0)
                    }
                    val prBase = medianFloatSlice(seg, pre - 12, pre - 6)
                    for (k in 0 until w) seg[k] -= prBase
                    seg
                }
            }
            val colBuf = FloatArray(nVal)
            for (l in 0 until nLeads) {
                for (k in 0 until w) {
                    for (bi in 0 until nVal) colBuf[bi] = beats[bi][l][k]
                    colBuf.sort()
                    tpl[l][k] = percentileSortedFloat(colBuf, 50.0).toFloat()
                    if (nVal >= 3) {
                        val q25 = percentileSortedFloat(colBuf, 25.0)
                        val q75 = percentileSortedFloat(colBuf, 75.0)
                        tplIqr[l][k] = (q75 - q25).toFloat()
                    }
                }
            }
        } else {
            beats = emptyArray()
        }

        // 3. Inter-beat morphology stability & outlier beat delta
        val stability = FloatArray(14)
        val outlierDelta = FloatArray(nLeads * 6)
        val qrsLo = pre - 8
        val qrsHi = pre + 13 // exclusive
        var tplQrsNormSq = 0.0
        for (l in 0 until nLeads) {
            for (k in qrsLo until qrsHi) {
                val v = tpl[l][k].toDouble()
                tplQrsNormSq += v * v
            }
        }
        val tplQrsNorm = sqrt(tplQrsNormSq) + 1e-6

        if (nVal >= 2) {
            val corrs = FloatArray(nVal)
            val ampRatios = FloatArray(nVal)
            var worstIdx = 0
            var worstCorr = Float.POSITIVE_INFINITY
            for (bi in 0 until nVal) {
                var dot = 0.0
                var bSq = 0.0
                for (l in 0 until nLeads) {
                    val bl = beats[bi][l]
                    val tl = tpl[l]
                    for (k in qrsLo until qrsHi) {
                        val bv = bl[k].toDouble()
                        dot += bv * tl[k].toDouble()
                        bSq += bv * bv
                    }
                }
                val bn = sqrt(bSq) + 1e-6
                val c = (dot / (bn * tplQrsNorm)).toFloat()
                corrs[bi] = c
                ampRatios[bi] = (bn / tplQrsNorm).toFloat()
                if (c < worstCorr) {
                    worstCorr = c
                    worstIdx = bi
                }
            }
            val cSorted = corrs.copyOf().also { it.sort() }
            var cSum = 0.0
            var lt85 = 0
            var lt70 = 0
            for (c in corrs) {
                cSum += c.toDouble()
                if (c < 0.85f) lt85++
                if (c < 0.70f) lt70++
            }
            val cMean = cSum / nVal
            var cVar = 0.0
            for (c in corrs) {
                val d = c.toDouble() - cMean
                cVar += d * d
            }
            var arMean = 0.0
            var arMin = ampRatios[0].toDouble()
            var arMax = ampRatios[0].toDouble()
            for (a in ampRatios) {
                val av = a.toDouble()
                arMean += av
                if (av < arMin) arMin = av
                if (av > arMax) arMax = av
            }
            arMean /= nVal
            var arVar = 0.0
            for (a in ampRatios) {
                val d = a.toDouble() - arMean
                arVar += d * d
            }

            stability[0] = cSorted[0]
            stability[1] = percentileSortedFloat(cSorted, 10.0).toFloat()
            stability[2] = percentileSortedFloat(cSorted, 25.0).toFloat()
            stability[3] = percentileSortedFloat(cSorted, 50.0).toFloat()
            stability[4] = cMean.toFloat()
            stability[5] = sqrt(cVar / nVal).toFloat()
            stability[6] = (lt85.toDouble() / nVal).toFloat()
            stability[7] = (lt70.toDouble() / nVal).toFloat()
            stability[8] = sqrt(arVar / nVal).toFloat()
            stability[9] = (arMax - arMin).toFloat()

            val subWins = arrayOf(
                intArrayOf(6, 22), intArrayOf(22, 28), intArrayOf(28, 34),
                intArrayOf(34, 42), intArrayOf(42, 54), intArrayOf(54, 74),
            )
            for (l in 0 until nLeads) {
                val bl = beats[worstIdx][l]
                val tl = tpl[l]
                for (wi in 0 until 6) {
                    val a = subWins[wi][0]
                    val b = subWins[wi][1]
                    var sq = 0.0
                    for (k in a until b) {
                        val d = bl[k].toDouble() - tl[k].toDouble()
                        sq += d * d
                    }
                    outlierDelta[l * 6 + wi] = sqrt(sq / (b - a)).toFloat()
                }
            }
        }

        // 4. Atrial / P-wave coherence & TQ-masked roughness
        var pCohSum = 0.0
        var pIqrSum = 0.0
        val pCount = nLeads * 17
        for (l in 0 until nLeads) {
            for (k in pre - 24 until pre - 7) {
                val pv = tpl[l][k].toDouble()
                val iv = tplIqr[l][k].toDouble()
                pCohSum += pv * pv
                pIqrSum += iv * iv
            }
        }
        val pCohE = pCohSum / pCount
        val pIqrE = pIqrSum / pCount
        stability[10] = pCohE.toFloat()
        stability[11] = pIqrE.toFloat()
        stability[12] = (pCohE / (pIqrE + 1e-5)).toFloat()

        val tqMask = BooleanArray(T_SAMPLES) { true }
        for (p in peaks) {
            val lo = max(0, p - 8)
            val hi = min(T_SAMPLES, p + 27)
            for (t in lo until hi) tqMask[t] = false
        }
        val tqCount = tqMask.count { it }
        if (tqCount >= 50) {
            val atrialLeads = if (isStd12) intArrayOf(1, 5, 6) else intArrayOf(1, 5, 2)
            var tqDSq = 0.0
            var tqXSq = 0.0
            val denom = atrialLeads.size * tqCount
            for (al in atrialLeads) {
                val xl = xClean[al]
                val dl = dx[al]
                for (t in 0 until T_SAMPLES) {
                    if (tqMask[t]) {
                        val xv = xl[t].toDouble()
                        val dv = dl[t].toDouble()
                        tqXSq += xv * xv
                        tqDSq += dv * dv
                    }
                }
            }
            stability[13] = (sqrt(tqDSq / denom) / (sqrt(tqXSq / denom) + 1e-4)).toFloat()
        }

        // 5. Compact template profiles (tpl_profile [L*30], iqr_profile [L*6], rr_t_profile [L*6])
        val pEdges = intArrayOf(0, 4, 8, 12, 16, 19, 22)
        val stEdges = intArrayOf(38, 42, 46, 50, 55, 60, 65, 70, 76)
        val tplProfile = FloatArray(nLeads * 30)
        for (l in 0 until nLeads) {
            val tl = tpl[l]
            val off = l * 30
            for (k in 0 until 6) {
                var s = 0.0
                for (t in pEdges[k] until pEdges[k + 1]) s += tl[t].toDouble()
                tplProfile[off + k] = (s / (pEdges[k + 1] - pEdges[k])).toFloat()
            }
            for (k in 0 until 16) {
                tplProfile[off + 6 + k] = tl[22 + k]
            }
            for (k in 0 until 8) {
                var s = 0.0
                for (t in stEdges[k] until stEdges[k + 1]) s += tl[t].toDouble()
                tplProfile[off + 22 + k] = (s / (stEdges[k + 1] - stEdges[k])).toFloat()
            }
        }

        val iqrWins = arrayOf(
            intArrayOf(6, 22), intArrayOf(22, 28), intArrayOf(28, 34),
            intArrayOf(34, 42), intArrayOf(42, 55), intArrayOf(55, 75),
        )
        val iqrProfile = FloatArray(nLeads * 6)
        for (l in 0 until nLeads) {
            val il = tplIqr[l]
            for (k in 0 until 6) {
                val a = iqrWins[k][0]
                val b = iqrWins[k][1]
                var s = 0.0
                for (t in a until b) s += il[t].toDouble()
                iqrProfile[l * 6 + k] = (s / (b - a)).toFloat()
            }
        }

        val rrTProfile = FloatArray(nLeads * 6)
        val rrClamped = rrMed.coerceIn(35.0, 130.0)
        for (k in 0 until 6) {
            val frac = 0.14 + k * (0.42 / 5.0)
            val offIdx = round(pre + frac * rrClamped).toInt()
            val lo = max(pre + 4, min(w - 2, offIdx - 1))
            val hi = min(w, lo + 3)
            for (l in 0 until nLeads) {
                var s = 0.0
                for (t in lo until hi) s += tpl[l][t].toDouble()
                rrTProfile[l * 6 + k] = (s / (hi - lo)).toFloat()
            }
        }

        // 6. Per-lead clinical measurements (24 dims/lead)
        val leadMeas = FloatArray(nLeads * 24)
        val qrsWidths = FloatArray(nLeads)
        val rAmps = FloatArray(nLeads)
        val sAmps = FloatArray(nLeads)
        val qAmps = FloatArray(nLeads)
        val st60s = FloatArray(nLeads)
        val tAreas = FloatArray(nLeads)
        val pAreas = FloatArray(nLeads)
        val qrsAreas = FloatArray(nLeads)

        for (l in 0 until nLeads) {
            val y = tpl[l]
            var pMax = y[6].toDouble()
            var pMin = y[6].toDouble()
            var pArea = 0.0
            var pPkIdx = 0
            var pPkAbs = -1.0
            for (k in 6 until 23) {
                val v = y[k].toDouble()
                if (v > pMax) pMax = v
                if (v < pMin) pMin = v
                pArea += v
                if (abs(v) > pPkAbs) {
                    pPkAbs = abs(v)
                    pPkIdx = k - 6
                }
            }

            var rRel = 0
            var rMax = y[22].toDouble()
            var qrsMin = y[22].toDouble()
            for (k in 22 until 41) {
                val v = y[k].toDouble()
                if (v > rMax) {
                    rMax = v
                    rRel = k - 22
                }
                if (v < qrsMin) qrsMin = v
            }
            val rIdx = 22 + rRel
            val qEnd = max(23, rIdx)
            var qMin = y[22].toDouble()
            var qWCount = 0
            for (k in 22 until qEnd) {
                val v = y[k].toDouble()
                if (v < qMin) qMin = v
                if (v <= -0.04) qWCount++
            }
            val sStart = min(40, rIdx + 1)
            var sMin = 0.0
            if (sStart < 42) {
                sMin = y[sStart].toDouble()
                for (k in sStart + 1 until 42) {
                    val v = y[k].toDouble()
                    if (v < sMin) sMin = v
                }
            }
            val qrsP2p = rMax - qrsMin
            var qrsArea = 0.0
            for (k in 24 until 38) qrsArea += y[k].toDouble()

            var qrsPkAbs = 0.0
            for (k in 22 until 42) {
                val av = abs(y[k].toDouble())
                if (av > qrsPkAbs) qrsPkAbs = av
            }
            qrsPkAbs += 1e-5
            var firstAct = -1
            var lastAct = -1
            for (k in 0 until 20) {
                if (abs(y[22 + k].toDouble()) >= 0.15 * qrsPkAbs) {
                    if (firstAct < 0) firstAct = k
                    lastAct = k
                }
            }
            val qrsW = if (firstAct >= 0) (lastAct - firstAct + 1) * 10.0 else 80.0

            var notches = 0
            for (k in 23 until 38) {
                val dA = y[k + 1] - y[k]
                val dB = y[k + 2] - y[k + 1]
                if (dA * dB < 0f) notches++
            }

            val qW = qWCount * 10.0
            val qrRatio = abs(min(0.0, qMin)) / max(0.05, rMax)
            val rsRatio = max(0.0, rMax) / (abs(min(0.0, sMin)) + 0.05)

            val jIdx = min(44, max(33, 22 + if (lastAct >= 0) lastAct else 12))
            val stJ = y[jIdx].toDouble()
            val stJ20 = y[min(w - 1, jIdx + 2)].toDouble()
            val stJ40 = y[min(w - 1, jIdx + 4)].toDouble()
            val stJ60 = y[min(w - 1, jIdx + 6)].toDouble()
            val stJ80 = y[min(w - 1, jIdx + 8)].toDouble()
            val stSlope = stJ80 - stJ
            val stArch = stJ40 - 0.5 * (stJ + stJ80)

            val tStart = min(w - 5, jIdx + 5)
            var tMax = y[tStart].toDouble()
            var tMin = y[tStart].toDouble()
            var tArea = 0.0
            var tPkRel = 0
            var tPkAbs = -1.0
            for (k in tStart until w) {
                val v = y[k].toDouble()
                if (v > tMax) tMax = v
                if (v < tMin) tMin = v
                tArea += v
                if (abs(v) > tPkAbs) {
                    tPkAbs = abs(v)
                    tPkRel = k - tStart
                }
            }
            val tPkPos = tPkRel * 10.0

            qrsWidths[l] = qrsW.toFloat()
            rAmps[l] = rMax.toFloat()
            sAmps[l] = abs(min(0.0, sMin)).toFloat()
            qAmps[l] = min(0.0, qMin).toFloat()
            st60s[l] = stJ60.toFloat()
            tAreas[l] = tArea.toFloat()
            pAreas[l] = pArea.toFloat()
            qrsAreas[l] = qrsArea.toFloat()

            val off = l * 24
            leadMeas[off + 0] = pMax.toFloat()
            leadMeas[off + 1] = pMin.toFloat()
            leadMeas[off + 2] = pArea.toFloat()
            leadMeas[off + 3] = (24 - pPkIdx).toFloat()
            leadMeas[off + 4] = qMin.toFloat()
            leadMeas[off + 5] = qW.toFloat()
            leadMeas[off + 6] = qrRatio.toFloat()
            leadMeas[off + 7] = rMax.toFloat()
            leadMeas[off + 8] = sMin.toFloat()
            leadMeas[off + 9] = rsRatio.toFloat()
            leadMeas[off + 10] = qrsP2p.toFloat()
            leadMeas[off + 11] = qrsArea.toFloat()
            leadMeas[off + 12] = qrsW.toFloat()
            leadMeas[off + 13] = notches.toFloat()
            leadMeas[off + 14] = stJ.toFloat()
            leadMeas[off + 15] = stJ20.toFloat()
            leadMeas[off + 16] = stJ40.toFloat()
            leadMeas[off + 17] = stJ60.toFloat()
            leadMeas[off + 18] = stJ80.toFloat()
            leadMeas[off + 19] = stSlope.toFloat()
            leadMeas[off + 20] = stArch.toFloat()
            leadMeas[off + 21] = tMax.toFloat()
            leadMeas[off + 22] = tMin.toFloat()
            leadMeas[off + 23] = (tArea + 0.001 * tPkPos).toFloat()
        }

        // 7. Cross-lead composite features
        fun axisCosSin(vI: Float, vAvf: Float): Pair<Float, Float> {
            val ang = atan2(2.0 * vAvf.toDouble(), sqrt(3.0) * vI.toDouble() + 1e-7)
            return cos(ang).toFloat() to sin(ang).toFloat()
        }
        val (pAxC, pAxS) = axisCosSin(pAreas[0], pAreas[5])
        val (qrsAxC, qrsAxS) = axisCosSin(qrsAreas[0], qrsAreas[5])
        val (tAxC, tAxS) = axisCosSin(tAreas[0], tAreas[5])
        val qrsTCos = qrsAxC * tAxC + qrsAxS * tAxS

        val limbP2p = FloatArray(6) { leadMeas[it * 24 + 10] }
        val infStMax = max(st60s[1], max(st60s[2], st60s[5]))
        val infStMin = min(st60s[1], min(st60s[2], st60s[5]))
        val hlatStMax = max(st60s[0], st60s[4])
        val hlatStMin = min(st60s[0], st60s[4])
        val infQCount = (if (qAmps[1] <= -0.10f) 1f else 0f) +
            (if (qAmps[2] <= -0.10f) 1f else 0f) +
            (if (qAmps[5] <= -0.10f) 1f else 0f)

        val comp = ArrayList<Float>(45)
        comp.add(pAxC); comp.add(pAxS); comp.add(qrsAxC); comp.add(qrsAxS)
        comp.add(tAxC); comp.add(tAxS); comp.add(qrsTCos)
        comp.add(percentileFloat(qrsWidths, 50.0).toFloat())
        comp.add(qrsWidths.max())
        comp.add(limbP2p.min())
        comp.add(limbP2p.max())
        comp.add(limbP2p.average().toFloat())
        comp.add(infStMax); comp.add(infStMin); comp.add(hlatStMax); comp.add(hlatStMin)
        comp.add(infStMax - hlatStMin)
        comp.add(hlatStMax - infStMin)
        comp.add(st60s[3])
        comp.add(infQCount)

        if (isStd12) {
            val precP2p = FloatArray(6) { leadMeas[(6 + it) * 24 + 10] }
            val sokolow = sAmps[6] + max(rAmps[10], rAmps[11])
            val cornell = rAmps[4] + sAmps[8]
            var antStMax = st60s[6]
            var antStMin = st60s[6]
            for (k in 7..9) {
                if (st60s[k] > antStMax) antStMax = st60s[k]
                if (st60s[k] < antStMin) antStMin = st60s[k]
            }
            val latIdx = intArrayOf(0, 4, 10, 11)
            var latStMax = st60s[0]
            var latStMin = st60s[0]
            for (idx in latIdx) {
                if (st60s[idx] > latStMax) latStMax = st60s[idx]
                if (st60s[idx] < latStMin) latStMin = st60s[idx]
            }
            val stDeprCnt = st60s.count { it <= -0.07f }.toFloat()
            val stElevCnt = st60s.count { it >= 0.08f }.toFloat()
            val precQCnt = (6 until 12).count { qAmps[it] <= -0.10f }.toFloat()
            val v1Net = qrsAreas[6]
            val v6Net = qrsAreas[11]
            val precQrsW = FloatArray(6) { qrsWidths[6 + it] }

            comp.add(precP2p.min())
            comp.add(precP2p.max())
            comp.add(precP2p.average().toFloat())
            comp.add(sokolow)
            comp.add(cornell)
            comp.add(antStMax); comp.add(antStMin); comp.add(latStMax); comp.add(latStMin)
            comp.add(antStMax - infStMin)
            comp.add(stDeprCnt); comp.add(stElevCnt); comp.add(precQCnt)
            comp.add(v1Net); comp.add(v6Net); comp.add(v1Net * v6Net)
            comp.add(percentileFloat(precQrsW, 50.0).toFloat())
            for (k in 0 until 6) {
                comp.add((rAmps[6 + k] / (rAmps[6 + k] + sAmps[6 + k] + 0.05f)))
            }
        }

        val compArr = FloatArray(comp.size) { comp[it] }
        val totalLen = rhythm.size + stability.size + tplProfile.size + iqrProfile.size +
            rrTProfile.size + outlierDelta.size + leadMeas.size + compArr.size
        val feats = FloatArray(totalLen)
        var pos = 0
        System.arraycopy(rhythm, 0, feats, pos, rhythm.size); pos += rhythm.size
        System.arraycopy(stability, 0, feats, pos, stability.size); pos += stability.size
        System.arraycopy(tplProfile, 0, feats, pos, tplProfile.size); pos += tplProfile.size
        System.arraycopy(iqrProfile, 0, feats, pos, iqrProfile.size); pos += iqrProfile.size
        System.arraycopy(rrTProfile, 0, feats, pos, rrTProfile.size); pos += rrTProfile.size
        System.arraycopy(outlierDelta, 0, feats, pos, outlierDelta.size); pos += outlierDelta.size
        System.arraycopy(leadMeas, 0, feats, pos, leadMeas.size); pos += leadMeas.size
        System.arraycopy(compArr, 0, feats, pos, compArr.size)
        return feats to tpl
    }

    private fun extractV3Targeted(
        xRaw: Array<FloatArray>,
        xClean: Array<FloatArray>,
        peaks: IntArray,
        isStd12: Boolean,
    ): FloatArray {
        val nLeads = xRaw.size
        val xWide = Array(nLeads) { l ->
            val base = movingAverage1d(xRaw[l], 80)
            FloatArray(T_SAMPLES) { t -> xRaw[l][t] - base[t] }
        }
        val pre = 30
        val postExt = 58
        val wExt = pre + postExt + 1 // 89

        val interior = peaks.filter { it >= pre && it + postExt < T_SAMPLES }
        val validPeaks = if (interior.isNotEmpty()) interior else peaks.toList()
        val nVal = validPeaks.size
        val tplW = Array(nLeads) { FloatArray(wExt) }
        if (nVal > 0) {
            val beatsW = Array(nVal) { bi ->
                val p = validPeaks[bi]
                val s0 = p - pre
                val s1 = p + postExt + 1
                Array(nLeads) { l ->
                    val seg = FloatArray(wExt)
                    val xl = xWide[l]
                    if (s0 >= 0 && s1 <= T_SAMPLES) {
                        System.arraycopy(xl, s0, seg, 0, wExt)
                    } else {
                        val dst0 = max(0, -s0)
                        val src0 = max(0, s0)
                        val src1 = min(T_SAMPLES, s1)
                        if (src1 > src0) System.arraycopy(xl, src0, seg, dst0, src1 - src0)
                    }
                    val prRef = medianFloatSlice(seg, pre - 14, pre - 7)
                    for (k in 0 until wExt) seg[k] -= prRef
                    seg
                }
            }
            val colBuf = FloatArray(nVal)
            for (l in 0 until nLeads) {
                for (k in 0 until wExt) {
                    for (bi in 0 until nVal) colBuf[bi] = beatsW[bi][l][k]
                    colBuf.sort()
                    tplW[l][k] = percentileSortedFloat(colBuf, 50.0).toFloat()
                }
            }
        }

        val rrSec = if (peaks.size >= 2) {
            val diffs = DoubleArray(peaks.size - 1) { (peaks[it + 1] - peaks[it]).toDouble() }
            (percentileDouble(diffs, 50.0) / 100.0).coerceIn(0.30, 1.80)
        } else {
            0.80
        }

        val leadV3 = FloatArray(nLeads * 10)
        val stJ20All = FloatArray(nLeads)
        val stJ60All = FloatArray(nLeads)
        for (l in 0 until nLeads) {
            val y = tplW[l]
            val st20 = y[pre + 6].toDouble()
            val st40 = y[pre + 8].toDouble()
            val st60 = y[pre + 10].toDouble()
            val st80 = y[pre + 12].toDouble()
            val scoop = st40 - 0.5 * (st20 + st80)

            var lateSum = 0.0
            var lateAbs = 0.0
            val lateN = wExt - (pre + 40)
            for (k in pre + 40 until wExt) {
                val v = y[k].toDouble()
                lateSum += v
                lateAbs += abs(v)
            }
            var earlySlope = 0.0
            for (k in pre - 8 until pre - 3) {
                val d = abs(y[k + 1].toDouble() - y[k].toDouble())
                if (d > earlySlope) earlySlope = d
            }
            var coreSlope = 0.0
            for (k in pre - 3 until pre + 3) {
                val d = abs(y[k + 1].toDouble() - y[k].toDouble())
                if (d > coreSlope) coreSlope = d
            }
            val slurRatio = earlySlope / (coreSlope + 1e-4)
            var pNegArea = 0.0
            for (k in pre - 18 until pre - 6) {
                val v = y[k].toDouble()
                if (v < 0.0) pNegArea += v
            }

            stJ20All[l] = st20.toFloat()
            stJ60All[l] = st60.toFloat()
            val off = l * 10
            leadV3[off + 0] = st20.toFloat()
            leadV3[off + 1] = st40.toFloat()
            leadV3[off + 2] = st60.toFloat()
            leadV3[off + 3] = st80.toFloat()
            leadV3[off + 4] = scoop.toFloat()
            leadV3[off + 5] = (lateSum / lateN).toFloat()
            leadV3[off + 6] = (lateAbs / lateN).toFloat()
            leadV3[off + 7] = earlySlope.toFloat()
            leadV3[off + 8] = slurRatio.toFloat()
            leadV3[off + 9] = pNegArea.toFloat()
        }

        // Global QT / QTc via multi-lead RMS envelope on extended template
        val rmsEnv = DoubleArray(wExt)
        val invL = 1.0 / nLeads
        for (k in 0 until wExt) {
            var sq = 0.0
            for (l in 0 until nLeads) {
                val v = tplW[l][k].toDouble()
                sq += v * v
            }
            rmsEnv[k] = sqrt(sq * invL)
        }
        var qrsPk = 0.0
        for (k in pre - 5 until pre + 6) if (rmsEnv[k] > qrsPk) qrsPk = rmsEnv[k]
        qrsPk += 1e-5
        var qrsOn = pre - 4
        for (k in pre - 12..pre) {
            if (rmsEnv[k] >= 0.12 * qrsPk) {
                qrsOn = k
                break
            }
        }
        var qrsOff = pre + 5
        for (k in pre + 14 downTo pre) {
            if (rmsEnv[k] >= 0.12 * qrsPk) {
                qrsOff = k
                break
            }
        }
        val tLo = min(wExt - 6, qrsOff + 6)
        val tHi = min(wExt - 2, max(tLo + 8, pre + round(0.64 * rrSec * 100.0).toInt()))
        var tPkIdx = tLo
        var tPkVal = rmsEnv[tLo]
        for (k in tLo + 1 until tHi) {
            if (rmsEnv[k] > tPkVal) {
                tPkVal = rmsEnv[k]
                tPkIdx = k
            }
        }
        var tEndIdx = min(wExt - 1, tPkIdx + 12)
        val tailEnd = min(wExt - 1, tPkIdx + 22)
        if (tailEnd > tPkIdx + 2) {
            var steepRel = 0
            var steepSlope = rmsEnv[tPkIdx + 1] - rmsEnv[tPkIdx]
            for (k in tPkIdx until tailEnd) {
                val d = rmsEnv[k + 1] - rmsEnv[k]
                if (d < steepSlope) {
                    steepSlope = d
                    steepRel = k - tPkIdx
                }
            }
            if (steepSlope < -1e-4) {
                val kSteep = tPkIdx + steepRel
                var baseTail = rmsEnv[kSteep]
                for (k in kSteep..tailEnd) if (rmsEnv[k] < baseTail) baseTail = rmsEnv[k]
                val est = kSteep + (rmsEnv[kSteep] - baseTail) / (-steepSlope)
                tEndIdx = round(est.coerceIn(tPkIdx + 2.0, (wExt - 1).toDouble())).toInt()
            }
        }

        val qtMs = max(200, (tEndIdx - qrsOn) * 10).toDouble()
        val qtPeakMs = max(150, (tPkIdx - qrsOn) * 10).toDouble()
        val qtcBazett = qtMs / sqrt(rrSec)
        val qtcFrid = qtMs / cbrt(rrSec)
        val qrsGlobalMs = ((qrsOff - qrsOn) * 10).toDouble()

        // P-wave in II (lead 1)
        val pIiLo = pre - 26
        val pIiHi = pre - 4
        var pIiMaxAbs = 0.0
        var pIiPkRel = 0
        for (k in pIiLo until pIiHi) {
            val av = abs(tplW[1][k].toDouble())
            if (av > pIiMaxAbs) {
                pIiMaxAbs = av
                pIiPkRel = k - pIiLo
            }
        }
        val pIiPk = pIiLo + pIiPkRel
        val prMsProxy = max(60, (qrsOn - pIiPk) * 10).toDouble()
        var pIiDurCnt = 0
        for (k in pIiLo until pIiHi) {
            if (abs(tplW[1][k].toDouble()) >= 0.25 * (pIiMaxAbs + 1e-5)) pIiDurCnt++
        }
        val pIiDur = pIiDurCnt * 10.0
        var pIiNotches = 0
        for (k in pIiLo until pIiHi - 2) {
            val dA = tplW[1][k + 1] - tplW[1][k]
            val dB = tplW[1][k + 2] - tplW[1][k + 1]
            if (dA * dB < 0f) pIiNotches++
        }

        // TQ-masked narrowband flutter spectral peakiness (3.5-6.5 Hz vs 6.5-10.5 Hz)
        val atrialIdx = if (isStd12) intArrayOf(1, 2, 5, 6) else intArrayOf(1, 2, 5)
        val df = 100.0 / FFT_N
        val kFl0 = ceil(3.5 / df).toInt()
        val kFl1 = floor(6.5 / df).toInt() + 1
        val kAf0 = ceil(6.5 / df).toInt()
        val kAf1 = floor(10.5 / df).toInt() + 1
        var flSum = 1e-8
        var afSum = 1e-8
        var flPeakAcc = 0.0
        var afPeakAcc = 0.0
        val realBuf = DoubleArray(FFT_N)
        val imagBuf = DoubleArray(FFT_N)

        for (al in atrialIdx) {
            realBuf.fill(0.0)
            imagBuf.fill(0.0)
            val src = xClean[al]
            for (t in 0 until T_SAMPLES) realBuf[t] = src[t].toDouble()
            for (p in peaks) {
                val lo = max(0, p - 8)
                val hi = min(T_SAMPLES, p + 25)
                for (t in lo until hi) realBuf[t] = 0.0
            }
            fft1024(realBuf, imagBuf)
            var bFlSum = 0.0
            var bFlMax = 0.0
            for (k in kFl0 until kFl1) {
                val pw = realBuf[k] * realBuf[k] + imagBuf[k] * imagBuf[k]
                bFlSum += pw
                if (pw > bFlMax) bFlMax = pw
            }
            var bAfSum = 0.0
            var bAfMax = 0.0
            for (k in kAf0 until kAf1) {
                val pw = realBuf[k] * realBuf[k] + imagBuf[k] * imagBuf[k]
                bAfSum += pw
                if (pw > bAfMax) bAfMax = pw
            }
            flSum += bFlSum
            afSum += bAfSum
            flPeakAcc += bFlMax / (bFlSum / (kFl1 - kFl0) + 1e-8)
            afPeakAcc += bAfMax / (bAfSum / (kAf1 - kAf0) + 1e-8)
        }
        val flPeakiness = flPeakAcc / atrialIdx.size
        val afPeakiness = afPeakAcc / atrialIdx.size
        val flToAfRatio = ln((flSum + 1e-5) / (afSum + 1e-5))

        val infSorted = floatArrayOf(stJ60All[1], stJ60All[2], stJ60All[5]).also { it.sort() }
        val globals = ArrayList<Float>(24)
        globals.add(qtMs.toFloat())
        globals.add(qtPeakMs.toFloat())
        globals.add(qtcBazett.toFloat())
        globals.add(qtcFrid.toFloat())
        globals.add(qrsGlobalMs.toFloat())
        globals.add(prMsProxy.toFloat())
        globals.add(pIiDur.toFloat())
        globals.add(pIiNotches.toFloat())
        globals.add(ln(1.0 + flSum).toFloat())
        globals.add(ln(1.0 + afSum).toFloat())
        globals.add(flPeakiness.toFloat())
        globals.add(afPeakiness.toFloat())
        globals.add(flToAfRatio.toFloat())
        globals.add(stJ20All.max())
        globals.add(stJ20All.min())
        globals.add(stJ60All.max())
        globals.add(stJ60All.min())
        globals.add(stJ60All.count { it >= 0.08f }.toFloat())
        globals.add(stJ60All.count { it <= -0.06f }.toFloat())
        globals.add(infSorted[1])

        if (isStd12) {
            val ptfV1 = leadV3[6 * 10 + 9]
            val antSorted = floatArrayOf(stJ60All[6], stJ60All[7], stJ60All[8], stJ60All[9]).also { it.sort() }
            val latSorted = floatArrayOf(stJ60All[0], stJ60All[4], stJ60All[10], stJ60All[11]).also { it.sort() }
            globals.add(ptfV1)
            globals.add(antSorted[2])
            globals.add(latSorted[2])
        }

        val out = FloatArray(leadV3.size + globals.size)
        System.arraycopy(leadV3, 0, out, 0, leadV3.size)
        for (i in globals.indices) out[leadV3.size + i] = globals[i]
        return out
    }

    private fun extractV2SpectralAndKernels(
        xClean: Array<FloatArray>,
        tpl: Array<FloatArray>,
        isStd12: Boolean,
    ): FloatArray {
        val nLeads = xClean.size
        val nBands = SPECTRAL_BANDS_HZ.size

        // 1. 1024-pt radix-2 FFT spectral bands
        val specFeats = FloatArray(nLeads * nBands * 2)
        val df = 100.0 / FFT_N
        val totLo = ceil(0.5 / df).toInt()
        val totHi = floor(45.0 / df).toInt() + 1
        val bandK0 = IntArray(nBands) { ceil(SPECTRAL_BANDS_HZ[it][0] / df).toInt() }
        val bandK1 = IntArray(nBands) { floor(SPECTRAL_BANDS_HZ[it][1] / df).toInt() + 1 }

        val realBuf = DoubleArray(FFT_N)
        val imagBuf = DoubleArray(FFT_N)
        val pwr = DoubleArray(FFT_N / 2 + 1)
        for (l in 0 until nLeads) {
            realBuf.fill(0.0)
            imagBuf.fill(0.0)
            val xl = xClean[l]
            for (t in 0 until T_SAMPLES) realBuf[t] = xl[t].toDouble()
            fft1024(realBuf, imagBuf)
            for (k in 0..FFT_N / 2) {
                pwr[k] = realBuf[k] * realBuf[k] + imagBuf[k] * imagBuf[k]
            }
            var totPwr = 1e-8
            for (k in totLo until totHi) totPwr += pwr[k]
            val off = l * nBands * 2
            for (bi in 0 until nBands) {
                var bp = 0.0
                for (k in bandK0[bi] until bandK1[bi]) bp += pwr[k]
                specFeats[off + bi] = ln(1.0 + bp).toFloat()
                specFeats[off + nBands + bi] = (bp / totPwr).toFloat()
            }
        }

        // 2. Multi-scale {-1, +2} dilated 1D kernels on median beat template [L, 76]
        val w = tpl[0].size
        val nTk = TEMPLATE_KERNELS_14.size * TEMPLATE_DILATIONS.size
        val tplConv = FloatArray(nLeads * nTk * 3)
        for (l in 0 until nLeads) {
            val tl = tpl[l]
            var col = 0
            for (d in TEMPLATE_DILATIONS) {
                val outLen = w - 8 * d
                val baseSum = FloatArray(outLen)
                for (tap in 0 until 9) {
                    val tOff = tap * d
                    for (t in 0 until outLen) baseSum[t] += tl[tOff + t]
                }
                for (k in TEMPLATE_KERNELS_14) {
                    val o0 = k[0] * d
                    val o1 = k[1] * d
                    val o2 = k[2] * d
                    var mx = Float.NEGATIVE_INFINITY
                    var mn = Float.POSITIVE_INFINITY
                    var posSum = 0.0
                    for (t in 0 until outLen) {
                        val z = 3f * (tl[o0 + t] + tl[o1 + t] + tl[o2 + t]) - baseSum[t]
                        if (z > mx) mx = z
                        if (z < mn) mn = z
                        if (z > 0f) posSum += z.toDouble()
                    }
                    val idx = (l * nTk + col) * 3
                    tplConv[idx + 0] = mx
                    tplConv[idx + 1] = mn
                    tplConv[idx + 2] = (posSum / outLen).toFloat()
                    col++
                }
            }
        }

        // 3. Full 10s spatial-temporal MiniROCKET-style {-1, +2} dilated kernels
        val spSpec = if (isStd12) SPATIAL_STD12 else SPATIAL_LIMB6
        val cSp = spSpec.size
        val sp = Array(cSp) { ci ->
            val terms = spSpec[ci]
            val arr = FloatArray(T_SAMPLES)
            for (term in terms) {
                val src = xClean[term.lead]
                val c = term.coeff
                for (t in 0 until T_SAMPLES) arr[t] += c * src[t]
            }
            arr
        }

        val nDil = SIGNAL_DILATIONS.size
        val nKPerD = 3
        val sigConv = FloatArray(cSp * nDil * nKPerD * 4)
        for (di in 0 until nDil) {
            val d = SIGNAL_DILATIONS[di]
            val outLen = T_SAMPLES - 8 * d
            val invOut = 1.0 / outLen
            val baseSum = FloatArray(outLen)
            for (ci in 0 until cSp) {
                val sc = sp[ci]
                baseSum.fill(0f)
                for (tap in 0 until 9) {
                    val tOff = tap * d
                    for (t in 0 until outLen) baseSum[t] += sc[tOff + t]
                }
                for (ki in 0 until nKPerD) {
                    val kIdx = (ci * 7 + di * 5 + ki * 13) % SIGNAL_KERNELS_42.size
                    val k = SIGNAL_KERNELS_42[kIdx]
                    val o0 = k[0] * d
                    val o1 = k[1] * d
                    val o2 = k[2] * d
                    var c05 = 0
                    var c25 = 0
                    var mx = Float.NEGATIVE_INFINITY
                    var posSum = 0.0
                    for (t in 0 until outLen) {
                        val z = 3f * (sc[o0 + t] + sc[o1 + t] + sc[o2 + t]) - baseSum[t]
                        if (z > 0.05f) c05++
                        if (z > 0.25f) c25++
                        if (z > mx) mx = z
                        if (z > 0f) posSum += z.toDouble()
                    }
                    val idx = (((ci * nDil + di) * nKPerD) + ki) * 4
                    sigConv[idx + 0] = (c05 * invOut).toFloat()
                    sigConv[idx + 1] = (c25 * invOut).toFloat()
                    sigConv[idx + 2] = mx
                    sigConv[idx + 3] = (posSum * invOut).toFloat()
                }
            }
        }

        val out = FloatArray(specFeats.size + tplConv.size + sigConv.size)
        var pos = 0
        System.arraycopy(specFeats, 0, out, pos, specFeats.size); pos += specFeats.size
        System.arraycopy(tplConv, 0, out, pos, tplConv.size); pos += tplConv.size
        System.arraycopy(sigConv, 0, out, pos, sigConv.size)
        return out
    }

    /** 标准原地 1024 点基-2 Cooley-Tukey FFT（与 numpy.fft.rfft 数值一致）。 */
    private fun fft1024(re: DoubleArray, im: DoubleArray) {
        val n = FFT_N
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        var len = 2
        while (len <= n) {
            val half = len shr 1
            val ang = -2.0 * PI / len
            val wLenR = cos(ang)
            val wLenI = sin(ang)
            var i = 0
            while (i < n) {
                var wR = 1.0
                var wI = 0.0
                for (k in 0 until half) {
                    val uR = re[i + k]
                    val uI = im[i + k]
                    val vR = re[i + k + half] * wR - im[i + k + half] * wI
                    val vI = re[i + k + half] * wI + im[i + k + half] * wR
                    re[i + k] = uR + vR
                    im[i + k] = uI + vI
                    re[i + k + half] = uR - vR
                    im[i + k + half] = uI - vI
                    val nextWR = wR * wLenR - wI * wLenI
                    wI = wR * wLenI + wI * wLenR
                    wR = nextWR
                }
                i += len
            }
            len = len shl 1
        }
    }
}
