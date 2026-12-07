package id.ac.ecg.mobileedge.data

/** One bounded waveform, emitted at most once per second, outside invoke timing. */
data class BatchObservation(val index: Int, val id: String, val actual: String, val predicted: String,
    val values: FloatArray, val correct: Int, val processed: Int, val elapsedMs: Long, val macroF1: Double? = null, val confidence: Double? = null)

data class ComparisonIdentity(val datasetHash: String, val classes: List<String>, val threads: Int,
    val backend: String, val protocol: String, val device: String, val runtime: String)

object BatchComparison {
    const val protocol = "batch_wave_observed_v1"
    fun rejection(items: List<ComparisonIdentity>): String? {
        if(items.size !in 2..3) return "Pilih dua atau tiga hasil."
        if(items.any{ !it.datasetHash.matches(Regex("[0-9a-f]{64}")) || it.classes.isEmpty() || it.protocol.isBlank() || it.device.isBlank() || it.runtime.isBlank() }) return "Identitas dataset/protokol/perangkat/runtime tidak lengkap."
        if(items.map{it.datasetHash}.distinct().size!=1) return "Hash dataset berbeda."
        if(items.map{it.classes}.distinct().size!=1) return "Urutan kelas berbeda."
        if(items.map{it.threads to it.backend}.distinct().size!=1) return "Konfigurasi thread/backend berbeda."
        if(items.map{it.protocol}.distinct().size!=1) return "Versi protokol pengukuran berbeda."
        if(items.map{it.device to it.runtime}.distinct().size!=1) return "Perangkat/runtime berbeda."
        return null
    }
}
