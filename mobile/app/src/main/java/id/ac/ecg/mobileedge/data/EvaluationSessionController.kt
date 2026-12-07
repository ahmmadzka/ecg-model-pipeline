package id.ac.ecg.mobileedge.data

enum class SessionPhase { IDLE, PREPARING, RUNNING, COMPLETED, INTERRUPTED, FAILED, SAVED, DISCARDED }
data class EvaluationConfig(val modelId: String, val datasetId: String?, val threads: Int, val backend: String)

/** One owner for execution; independent of the screen currently being displayed. */
class EvaluationSessionController {
    @Volatile var phase = SessionPhase.IDLE; private set
    @Volatile var stopReason: String? = null; private set
    val active get() = phase == SessionPhase.PREPARING || phase == SessionPhase.RUNNING
    val unresolved get() = active || phase in listOf(SessionPhase.COMPLETED, SessionPhase.INTERRUPTED, SessionPhase.FAILED)
    @Synchronized fun begin() { check(!unresolved) { "Simpan atau buang hasil sebelumnya." }; stopReason = null; phase = SessionPhase.PREPARING }
    fun running() { if (active) phase = SessionPhase.RUNNING }
    @Synchronized fun stop(reason: String) { if (active && stopReason == null) stopReason = reason }
    fun finish() { phase = if (stopReason == null) SessionPhase.COMPLETED else SessionPhase.INTERRUPTED }
    fun fail() { phase = SessionPhase.FAILED }
    fun saved() { check(!active); phase = SessionPhase.SAVED }
    fun discard() { check(!active); phase = SessionPhase.DISCARDED; stopReason = null }
}

/** Incremental confusion matrix, also used by the live snapshot. No second inference. */
class MetricsAccumulator(private val count: Int) {
    private val matrix = Array(count) { IntArray(count) }
    var processed = 0; private set
    var correct = 0; private set
    fun add(actual: Int, predicted: Int) { matrix[actual][predicted]++; processed++; if (actual == predicted) correct++ }
    val accuracy get() = if (processed == 0) null else correct.toDouble() / processed
    val macroF1: Double? get() {
        if (processed == 0) return null
        return matrix.indices.sumOf { i ->
            val denom = matrix[i].sum() + matrix.sumOf { it[i] }
            if (denom == 0) 0.0 else 2.0 * matrix[i][i] / denom
        } / count
    }
}
