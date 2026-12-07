package id.ac.ecg.mobileedge.stream

/** Frozen source statistics; input is sensor microvolts, output normalized 100 Hz. */
class StreamPreprocessor(val mean: Double = MEAN, val sd: Double = SD, val profile: String = PROFILE) {
    init { require(mean.isFinite() && sd.isFinite() && sd > 0) }
    fun transform(raw: DoubleArray): FloatArray {
        require(raw.size == 1300 && raw.all(Double::isFinite))
        require(raw.maxOrNull()!! > raw.minOrNull()!!) { "Sinyal konstan" }
        // scipy resample_poly: up=10 down=13, 261-tap FIR, 13 leading zeros,
        // remove 11 output samples. Constant zero extension, centered window.
        val h = ResampleCoefficients.fir
        return FloatArray(1000) { n ->
            val position = (n + 11) * 13 - 13
            var value = 0.0
            val first = maxOf(0, (position-h.lastIndex+9)/10)
            val last = minOf(raw.lastIndex, position/10)
            for (i in first..last) {
                val k=position-i*10
                if(k in h.indices) value += raw[i]/1000.0*h[k]
            }
            ((value - mean) / sd).toFloat()
        }
    }
    companion object {
        const val PROFILE = "h10_130_100_source_stats_v1"
        const val MEAN = -0.002196804749403181
        const val SD = 0.17181388771997128
        const val E35_PROFILE = "h10_130_100_e35_source_stats_v1"
        const val E04_PROFILE = "h10_130_100_e04_source_stats_v1"
        const val E35_MEAN = -0.0020394792962952933
        const val E35_SD = 0.17551862287584283
    }
}

data class EcgPoint(val timestamp: Long, val voltage: Double)

/** Timestamp continuity is independent of packet arrival time. Bounded to 10 seconds. */
class StreamBuffer {
    private val ring=DoubleArray(1300)
    private var next=0
    var size=0; private set
    var lastTimestamp:Long?=null; private set
    var gaps=0; private set
    var total=0L; private set
    @Synchronized fun add(point:EcgPoint):Boolean {
        val old=lastTimestamp
        val valid=point.voltage.isFinite() && (old==null || kotlin.math.abs((point.timestamp-old)-1e9/130)<500_000)
        if(!valid){size=0;next=0;gaps++;lastTimestamp=if(point.voltage.isFinite())point.timestamp else null;return false}
        lastTimestamp=point.timestamp;ring[next]=point.voltage;next=(next+1)%ring.size;size=minOf(size+1,ring.size);total++;return true
    }
    @Synchronized fun snapshot():DoubleArray? = if(size<ring.size)null else DoubleArray(ring.size){ring[(next+it)%ring.size]}
}
