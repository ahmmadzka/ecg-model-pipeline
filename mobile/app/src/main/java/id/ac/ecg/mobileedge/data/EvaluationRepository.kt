package id.ac.ecg.mobileedge.data

import android.content.Context
import android.net.Uri
import android.os.BatteryManager
import android.os.Looper
import android.os.Debug
import android.os.SystemClock
import android.provider.OpenableColumns
import android.util.Log
import kotlinx.coroutines.*
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.time.Instant
import java.util.UUID

class EvaluationRepository(context: Context) {
    private val app = context.applicationContext
    private val models = File(app.filesDir, "models").apply { mkdirs() }
    private val datasets = File(app.filesDir, "datasets").apply { mkdirs() }
    private val runs = File(app.filesDir, "runs").apply { mkdirs() }
    private val pending = File(app.cacheDir,"pending_sessions").apply { mkdirs() }
    private val events = File(app.filesDir, "validation_events.jsonl")
    private val resultCatalog=ResultCatalog(runs,File(app.cacheDir,"result_headers_v1"))
    fun modelItems() = models.listFiles().orEmpty().filter(File::isDirectory).mapNotNull { folder -> runCatching {
        val json = JSONObject(File(folder, "model_metadata.json").readText()); ModelItem(json.getString("model_id"), folder, json)
    }.getOrNull() }.sortedBy { it.id }
    fun datasetItems() = datasets.listFiles().orEmpty().filter(File::isDirectory).mapNotNull { folder -> runCatching {
        val json = JSONObject(File(folder, "dataset_metadata.json").readText()); DatasetItem(json.getString("dataset_id"), folder, json)
    }.getOrNull() }.sortedBy { it.id }
    fun latestRun(): RunItem? = runs.listFiles().orEmpty().filter { File(it,"run_result.json").isFile }
        .maxByOrNull { File(it,"run_result.json").lastModified() }?.let { folder -> runCatching {
            RunItem(folder,JSONObject(File(folder,"run_result.json").readText(Charsets.UTF_8)))
        }.getOrNull() }
    fun runSummaries():List<RunSummary> = resultCatalog.summaries()
    fun runHistory():List<Pair<String,String>> = runSummaries().map{r->
        r.id to "${r.startedAt} · ${r.mode}\n${r.modelId}\n${r.datasetId} · ${r.status}\n${r.nInferences ?: 0} proses · ${r.accuracy?.let{"Accuracy %.2f%%".format(java.util.Locale.US,it*100)} ?: if(r.mode=="STREAM")"Tanpa ground truth" else "Belum ada prediksi"}"
    }
    fun savedRun(id:String):RunItem = resultCatalog.detail(id)
    fun comparisonRuns(ids:List<String>):List<RunItem> = resultCatalog.comparisons(ids)
    private fun event(upload: String, stage: String, status: String, detail: String = "") {
        val row = JSONObject().put("upload_id", upload).put("stage", stage).put("status", status).put("detail", detail)
            .put("time", Instant.now().toString()).put("thread", Thread.currentThread().name)
        events.appendText(row.toString() + "\n"); Log.i("EcgValidation", row.toString())
    }
    suspend fun importPackage(uri: Uri, isModel: Boolean): String = withContext(Dispatchers.IO) { coroutineScope {
        check(Looper.myLooper() != Looper.getMainLooper()) { "Import harus di luar main thread" }
        val upload = UUID.randomUUID().toString(); var stage = "extract"
        val started = SystemClock.elapsedRealtimeNanos()
        val peakPss = java.util.concurrent.atomic.AtomicLong(0)
        val memoryCount = java.util.concurrent.atomic.AtomicInteger(0)
        var extractionMs = 0.0; var npyParseMs = 0.0; var status = "rejected"; var acceptedId: String? = null
        fun capturePss() {
            val memory = Debug.MemoryInfo(); Debug.getMemoryInfo(memory)
            if (memory.totalPss > 0) { peakPss.accumulateAndGet(memory.totalPss.toLong(), ::maxOf); memoryCount.incrementAndGet() }
        }
        capturePss()
        val sampler = launch(Dispatchers.Default) { while (isActive) { delay(50); capturePss() } }
        val temp = File(app.cacheDir, "import_$upload").apply { mkdirs() }
        try {
            app.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use {
                if (it.moveToFirst()) require(it.getString(0).endsWith(".zip", true)) { "Pilih berkas .zip" }
            }
            val archive = File(temp, "input.zip")
            app.contentResolver.openInputStream(uri)?.use { input -> archive.outputStream().use { output ->
                val buffer = ByteArray(65536); var total = 0L
                while (true) { val n = input.read(buffer); if (n < 0) break; total += n; require(total <= SafeZip.MAX_COMPRESSED) { "ZIP melebihi 512 MiB" }; output.write(buffer, 0, n) }
            } } ?: error("Dokumen ZIP tidak dapat dibaca")
            val payload = File(temp, "payload").apply { mkdirs() }
            val hasRecords = !isModel && java.util.zip.ZipFile(archive).use { it.getEntry("records.csv") != null }
            val required = if (isModel) setOf("model.tflite", "model_metadata.json") else setOf("samples.npy", "labels.csv", "dataset_metadata.json") + (if(hasRecords)setOf("records.csv") else emptySet())
            val extractionStart = SystemClock.elapsedRealtimeNanos()
            SafeZip.extract(archive, payload, required)
            extractionMs = (SystemClock.elapsedRealtimeNanos() - extractionStart) / 1_000_000.0
            capturePss(); event(upload, stage, "completed", "root-only ZIP dan CRC terverifikasi")
            val metadataFile = File(payload, if (isModel) "model_metadata.json" else "dataset_metadata.json")
            val metadata = JSONObject(metadataFile.readText(Charsets.UTF_8))
            val idKey = if (isModel) "model_id" else "dataset_id"
            val id = metadata.getString(idKey); require(id.isNotBlank()) { "$idKey kosong" }
            val classes = metadata.classes()
            val variable = metadata.optInt("package_version",1)==2
            require(metadata.optInt("package_version",1) in 1..2) { "Versi paket belum didukung" }
            if(!isModel) require(variable==hasRecords) { "records.csv wajib hanya untuk paket versi2" }
            stage = "hash"
            val actualHash = if (isModel) sha256(File(payload, "model.tflite")) else datasetHash(File(payload, "samples.npy"), File(payload, "labels.csv"),if(variable)File(payload,"records.csv") else null)
            verifyHash(metadata.getString("sha256"), actualHash); event(upload, stage, "completed", actualHash)
            if (isModel) {
                stage = "shape_dtype_quantization"
                require(metadata.getString("architecture").isNotBlank()) { "architecture kosong" }
                val shape = metadata.getJSONArray("input_shape").ints(); val out = metadata.getJSONArray("output_shape").ints()
                require(shape.size == 3 && shape[0] == 1 && (if(variable)shape[1]==-1 else shape[1]>0) && shape[2] == 1) { "input_shape harus [1,T,1] atau [1,-1,1] untuk versi2" }
                require(out == listOf(1, classes.size)) { "output_shape harus [1,${classes.size}]" }
                require(metadata.has("quantization_params_if_int8")) { "quantization_params_if_int8 wajib ada" }
                val prep = metadata.getJSONObject("preprocessing_required")
                if(variable) {
                    require(metadata.getString("quantization")=="float32" && prep.getInt("sampling_rate_hz")>0 && prep.getString("duration_policy")=="full_record" && prep.getString("lead").isNotBlank() && prep.getString("normalization").isNotBlank()) { "Kontrak full-record tidak valid" }
                    for(k in listOf("pipeline_sha256","statistics_sha256"))require(prep.getString(k).matches(Regex("[0-9a-f]{64}")))
                } else require(prep.getInt("sampling_rate_hz") > 0 && prep.getInt("segment_seconds") > 0 &&
                    prep.getInt("sampling_rate_hz").toLong() * prep.getInt("segment_seconds") == shape[1].toLong() && prep.getString("normalization").isNotBlank()) { "preprocessing_required tidak cocok dengan input_shape" }
                TfliteSession(File(payload, "model.tflite"), metadata).use { session ->
                    session.verifyShapeAndType(); event(upload, stage, "completed", "Bentuk/dtype/parameter dibandingkan tensor Interpreter nyata")
                    stage = "dummy_inference"
                    try {
                        val output = session.invoke(FloatArray(if(variable)1000 else shape[1]), probabilities = false)
                        event(upload, stage, "completed", "interpreter.run selesai 1 kali; output finite=${output.toList()}")
                    } catch (e: Exception) { throw IllegalArgumentException("Model gagal pada uji inferensi dummy: ${e.message}", e) }
                }
            } else {
                stage = "npy_labels"
                val shape = metadata.getJSONArray("input_shape_per_sample").ints()
                require(shape.size == 2 && (if(variable)shape[0]==-1 else shape[0]>0) && shape[1] == 1) { "input_shape_per_sample tidak sesuai versi paket" }
                if(variable) {
                    require(metadata.getInt("sampling_rate_hz")>0 && metadata.getString("lead").isNotBlank() && metadata.getString("duration_policy")=="full_record")
                    for(k in listOf("pipeline_sha256","statistics_sha256"))require(metadata.getString(k).matches(Regex("[0-9a-f]{64}")))
                }
                val parsingStart = SystemClock.elapsedRealtimeNanos()
                DatasetItem(id,payload,metadata).openReader().use { reader ->
                    require(reader.count == metadata.getInt("n_samples") && listOf(reader.timesteps, 1) == shape) { "Shape/N NPY tidak cocok metadata" }
                    reader.validateFinite()
                }
                npyParseMs = (SystemClock.elapsedRealtimeNanos() - parsingStart) / 1_000_000.0
                capturePss()
                Csv.labels(File(payload, "labels.csv"), classes, metadata.getInt("n_samples"))
                event(upload, stage, "completed", "Parser NPY, finite, urutan CSV dan semua label terverifikasi")
            }
            stage = "catalogue"
            val root = if (isModel) models else datasets
            val key = MessageDigest.getInstance("SHA-256").digest(id.toByteArray()).joinToString("") { "%02x".format(it) }
            val destination = File(root, key)
            if (destination.exists()) {
                val old = JSONObject(File(destination, metadataFile.name).readText())
                require(old.getString("sha256") == actualHash && old.toString() == metadata.toString()) { "$idKey '$id' sudah ada dengan hash/metadata berbeda" }
            } else require(payload.renameTo(destination)) { "Gagal menyimpan paket secara atomik" }
            event(upload, stage, "completed", id)
            status = "accepted"; acceptedId = id
            "${if (isModel) "Model" else "Dataset"} diterima: $id"
        } catch (e: Exception) {
            event(upload, stage, "rejected", e.message.orEmpty()); throw e
        } finally {
            sampler.cancelAndJoin(); capturePss(); temp.deleteRecursively()
            val measurement = JSONObject().put("upload_id", upload).put("item_id", acceptedId ?: JSONObject.NULL)
                .put("kind", if (isModel) "model" else "dataset").put("status", status)
                .put("extraction_ms", extractionMs).put("npy_parse_and_finite_scan_ms", npyParseMs)
                .put("total_upload_ms", (SystemClock.elapsedRealtimeNanos() - started) / 1_000_000.0)
                .put("peak_pss_mib", if (memoryCount.get() > 0) peakPss.get() / 1024.0 else JSONObject.NULL)
                .put("pss_sample_count", memoryCount.get()).put("sampling_interval_ms", 50)
                .put("scope", "PSS proses aplikasi selama upload; sampling periodik plus batas tahap, lower bound peak")
            File(app.filesDir, "upload_measurements.jsonl").appendText(measurement.toString() + "\n")
        }
    } }
    suspend fun delete(folder: File) = withContext(Dispatchers.IO) {
        require(folder.parentFile == models || folder.parentFile == datasets)
        require(folder.deleteRecursively()) { "Gagal menghapus item" }
    }
    suspend fun evaluate(model: ModelItem, dataset: DatasetItem, threads: Int, delegate: String,
                         progress: (Int, Int, String) -> Unit): RunItem = evaluateObserved(model,dataset,threads,delegate,null,null,progress)
    suspend fun evaluateObserved(model: ModelItem, dataset: DatasetItem, threads: Int, delegate: String,
                         hardware: HardwareProfile?, telemetry: ((ResourceSample)->Unit)?,
                         progress: (Int, Int, String) -> Unit, observation: ((BatchObservation)->Unit)? = null, controller: EvaluationSessionController? = null): RunItem = withContext(Dispatchers.IO) {
        val battery = app.getSystemService(BatteryManager::class.java).getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY)
        val diagnosis = id.ac.ecg.mobileedge.BuildConfig.DEBUG && File(app.filesDir, "latency_diagnosis.enabled").exists()
        val result = BatchEvaluator(diagnosis,telemetry,hardware,observation,controller,app).evaluate(model, dataset, threads, delegate, battery, progress)
        val destination = File(pending, result.getString("run_id")).apply { mkdirs() }
        atomicText(File(destination, "run_result.json"), result.toString(2))
        val predictions = result.getJSONObject("classification").getJSONArray("predictions")
        val csv = StringBuilder("record_id,true_label,pred_label" + dataset.classes.indices.joinToString("") { ",prob_$it" } + "\n")
        for (i in 0 until predictions.length()) {
            val p = predictions.getJSONObject(i)
            csv.append(listOf("record_id", "true_label", "pred_label").joinToString(",") { Csv.escape(p.getString(it)) })
            val probabilities = p.getJSONArray("probabilities")
            for (c in 0 until probabilities.length()) csv.append(',').append(probabilities.getDouble(c))
            csv.append('\n')
        }
        atomicText(File(destination, "predictions.csv"), csv.toString())
        Log.i("EcgRun", "completed ${result.getString("run_id")} interpreter.run=${50 + dataset.count}")
        RunItem(destination, result)
    }
    fun temporaryFolder(id:String):File = File(pending,id).apply { mkdirs() }
    fun nextResultName():String=ResultNaming.next(runSummaries().map{it.displayName})
    suspend fun save(run:RunItem,name:String=""):RunItem = withContext(Dispatchers.IO) {
        val destination=File(runs,run.id)
        require(!destination.exists()) { "Hasil sudah disimpan" }
        require(run.folder.parentFile==pending)
        val named=JSONObject(run.json.toString()).put("display_name",ResultNaming.resolve(name,runSummaries().map{it.displayName}))
        atomicText(File(run.folder,"run_result.json"),named.toString(2))
        require(run.folder.renameTo(destination)) { "Gagal menyimpan hasil; hasil sementara tetap tersedia" }
        RunItem(destination,named).also{resultCatalog.remember(it)}
    }
    suspend fun discard(run:RunItem?) = withContext(Dispatchers.IO) {
        if(run!=null && run.folder.parentFile==pending) require(run.folder.deleteRecursively())
    }
    suspend fun export(run: RunItem, name: String, uri: Uri) = withContext(Dispatchers.IO) {
        require(name in listOf("run_result.json", "predictions.csv"))
        app.contentResolver.openOutputStream(uri, "wt")?.use { out -> File(run.folder, name).inputStream().use { it.copyTo(out) } }
            ?: error("Tujuan ekspor tidak dapat ditulis")
        File(app.filesDir, "export_events.jsonl").appendText(JSONObject().put("run_id", run.id).put("file", name).put("uri", uri.toString()).put("status", "written").toString() + "\n")
    }
    suspend fun exportArchive(run:RunItem,uri:Uri)=withContext(Dispatchers.IO){
        require(run.folder.parentFile==runs)
        app.contentResolver.openOutputStream(uri,"wt")?.use{out->java.util.zip.ZipOutputStream(out).use{zip->
            run.folder.listFiles().orEmpty().filter{it.isFile}.sortedBy{it.name}.forEach{file->
                zip.putNextEntry(java.util.zip.ZipEntry(file.name));file.inputStream().use{it.copyTo(zip)};zip.closeEntry()
            }
        }} ?: error("Tujuan ekspor tidak dapat ditulis")
    }
    private fun atomicText(file: File, text: String) {
        val pending = File(file.parentFile, file.name + ".writing"); pending.writeText(text)
        require(pending.renameTo(file)) { "Gagal menulis hasil atomik" }
    }
}
