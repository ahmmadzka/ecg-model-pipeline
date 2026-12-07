package id.ac.ecg.mobileedge.data

/** Configuration offered by the UI and validated again before interpreter creation. */
object BatchExecutionPolicy {
    fun threadChoices(d23: Boolean, limit: Int): List<Int> =
        (if (d23) listOf(1, 2, 4) else listOf(1, 2, 4, 8)).filter { it <= limit.coerceAtLeast(1) }

    fun rejection(d23: Boolean, threads: Int, backend: String, limit: Int): String? = when {
        d23 && backend != "cpu" -> "Model E35 mendukung backend CPU saja."
        backend !in listOf("cpu", "nnapi") -> "Backend inferensi tidak didukung."
        threads !in threadChoices(d23, limit) ->
            "Pilih jumlah thread CPU: ${threadChoices(d23, limit).joinToString(", ")}."
        else -> null
    }
}
