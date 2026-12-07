package id.ac.ecg.mobileedge.data

import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.Process
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.*
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.TensorFlowLite
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.Instant
import java.util.UUID
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.round

class BatchEvaluator(private val latencyDiagnostics: Boolean = false,
                  private val telemetry: ((ResourceSample) -> Unit)? = null,
                  private val hardware: HardwareProfile? = null,
                  private val observation: ((BatchObservation)->Unit)? = null,
                  private val controller: EvaluationSessionController? = null,
                  private val context: android.content.Context? = null) {
    // This runner owns no Activity/Fragment/View reference.
    suspend fun evaluate(model: ModelItem, dataset: DatasetItem, threads: Int, delegate: String,
                         battery: Int, onProgress: (Int, Int, String) -> Unit): JSONObject = coroutineScope {
        if(D23Profile.selected(model))return@coroutineScope D23BatchEvaluator(requireNotNull(context),telemetry,hardware,observation,controller).evaluate(model,dataset,threads,delegate,battery,onProgress)
        require(compatibility(model, dataset) == null) { compatibility(model, dataset) ?: "" }
        val preparationStart = SystemClock.elapsedRealtime()
        verifyHash(model.metadata.getString("sha256"),sha256(File(model.folder,"model.tflite")))
        verifyHash(dataset.metadata.getString("sha256"),dataset.actualHash())
        val cpuCapacity = hardware?.threadLimit ?: HardwareProbe.availableThreadLimit()
        require(threads in 1..cpuCapacity && delegate in listOf("cpu", "nnapi")) { "Thread harus 1–$cpuCapacity; backend CPU/NNAPI" }
        val started = Instant.now().toString(); val latencies = mutableListOf<Double>(); val predicted = mutableListOf<DoubleArray>()
        val breakdown = mutableListOf<TfliteSession.InvocationTiming>()
        val nativeLatencies = mutableListOf<Double>()
        val observed = java.util.Collections.synchronizedList(mutableListOf<ResourceSample>())
        val processed = java.util.concurrent.atomic.AtomicInteger(0)
        val timing: ((TfliteSession.InvocationTiming) -> Unit)? = { value -> breakdown.add(value); Unit }
        val readTimes=mutableListOf<Double>();val recordLengths=mutableListOf<Int>()
        var lastProgress = 0L
        var lastObservation = 0L; var correctCount = 0
        var observationStart = preparationStart
        var preparationMs = 0L
        var activeMs = 0L
        var warmups = 0
        val accumulator = MetricsAccumulator(dataset.classes.size)
        val labels = Csv.labels(File(dataset.folder, "labels.csv"), dataset.classes, dataset.count)
        data class Sample(val wall: Long, val cpu: Long, val pss: Double)
        val samples = java.util.Collections.synchronizedList(mutableListOf<Sample>())
        var previous: Sample? = null
        var resourceStart: Long? = null
        fun sampleResources() {
            val info = Debug.MemoryInfo(); Debug.getMemoryInfo(info)
            require(info.totalPss > 0) { "Pengukuran RAM PSS tidak tersedia" }
            val sample = Sample(SystemClock.elapsedRealtimeNanos(), Process.getElapsedCpuTime(), info.totalPss / 1024.0)
            if (resourceStart == null) resourceStart = sample.wall
            val cpu = previous?.takeIf { sample.wall > it.wall }?.let { (sample.cpu-it.cpu)*1_000_000.0/(sample.wall-it.wall)*100.0 }
            val point = ResourceSample((sample.wall-resourceStart!!)/1e6, cpu, cpu?.div(cpuCapacity), sample.pss, processed.get())
            samples.add(sample); observed.add(point); previous = sample; telemetry?.invoke(point)
        }
        TfliteSession(File(model.folder, "model.tflite"), model.metadata, threads, delegate).use { session ->
            session.verifyShapeAndType()
            dataset.openReader().use { reader ->
                val first = reader.sample(0)
                onProgress(0, dataset.count, "Menyiapkan 50 warm-up invoke")
                repeat(50) { ensureActive(); if(controller?.stopReason==null) { session.invoke(first); warmups++ } }
                preparationMs = SystemClock.elapsedRealtime()-observationStart
                observationStart = SystemClock.elapsedRealtime()
                controller?.running()
                sampleResources()
                val sampler = launch(Dispatchers.Default) { while (isActive) { delay(1000L); sampleResources() } }
                try {
                    for(index in 0 until dataset.count) {
                        if(controller?.stopReason!=null) break
                        ensureActive(); val readStart=SystemClock.elapsedRealtimeNanos(); val values = reader.sample(index)
                        if(model.variable){readTimes.add((SystemClock.elapsedRealtimeNanos()-readStart)/1e6);recordLengths.add(values.size)}
                        val start = SystemClock.elapsedRealtimeNanos(); val output = session.invoke(values, timing = timing)
                        latencies.add((SystemClock.elapsedRealtimeNanos() - start) / 1_000_000.0); predicted.add(output)
                        val best=output.indices.maxBy { output[it] }
                        accumulator.add(labels[index].index,best)
                        if(best==labels[index].index) correctCount++
                        val now=SystemClock.elapsedRealtime()
                        if(observation!=null && (lastObservation==0L || now-lastObservation>=1000L || index==dataset.count-1)) {
                            lastObservation=now
                            observation.invoke(BatchObservation(index,labels[index].id,labels[index].name,dataset.classes[best],values.copyOf(),correctCount,index+1,now-observationStart,accumulator.macroF1,output[best]))
                        }
                        session.interpreter.lastNativeInferenceDurationNanoseconds?.let { nativeLatencies.add(it / 1e6) }
                        processed.set(index + 1)
                        if(now-lastProgress>=1000L || index==dataset.count-1){lastProgress=now;onProgress(index + 1, dataset.count, "Rekaman diproses: ${index + 1}/${dataset.count}")}
                    }
                } finally { sampler.cancelAndJoin(); sampleResources(); activeMs=SystemClock.elapsedRealtime()-observationStart }
            }
        }
        val captured = samples.toList()
        val cpuSamples = captured.zipWithNext().filter { (a, b) -> b.wall > a.wall }.map { (a, b) ->
            (b.cpu - a.cpu) * 1_000_000.0 / (b.wall - a.wall) * 100.0
        }
        require(cpuSamples.isNotEmpty()) { "Pengukuran CPU tidak tersedia" }
        fun latency(q:Double):Any = if(latencies.isEmpty())JSONObject.NULL else Metrics.percentile(latencies,q)
        val completed=predicted.size
        val performance = JSONObject().put("n_inferences", completed)
            .put("active_duration_ms",activeMs).put("preparation_ms",preparationMs)
            .put("session_rate_per_sec",completed/(activeMs.coerceAtLeast(1)/1000.0))
            .put("median_latency_ms", latency(.5)).put("p95_latency_ms", latency(.95))
            .put("mean_cpu_percent", cpuSamples.average()).put("mean_ram_mb", captured.map { it.pss }.average())
            .put("peak_ram_mb", captured.maxOf { it.pss }).put("throughput_per_sec", if(latencies.isEmpty())JSONObject.NULL else completed / (latencies.sum() / 1000.0))
            .put("invoke_throughput_per_sec",if(breakdown.isEmpty())JSONObject.NULL else completed*1000.0/breakdown.sumOf{it.pureRunMs})
            .put("model_size_bytes", File(model.folder, "model.tflite").length())
            .put("p99_latency_ms", latency(.99)).put("min_latency_ms", latencies.minOrNull())
            .put("max_latency_ms", latencies.maxOrNull()).put("mean_latency_ms", if(latencies.isEmpty())JSONObject.NULL else latencies.average())
            .put("mean_cpu_capacity_percent", cpuSamples.average()/cpuCapacity)
        if (completed>0 && nativeLatencies.size == completed) performance.put("native_median_latency_ms", Metrics.percentile(nativeLatencies,.5))
            .put("native_p95_latency_ms", Metrics.percentile(nativeLatencies,.95))
        val actual = if (delegate == "cpu") "cpu_xnnpack_requested_execution_unverified" else "nnapi_requested_execution_unverified"
        val result = JSONObject().put("run_id", UUID.randomUUID().toString()).put("model_id", model.id).put("dataset_id", dataset.id)
            .put("model_metadata",JSONObject(model.metadata.toString())).put("dataset_metadata",JSONObject(dataset.metadata.toString()))
            .put("mode","BATCH").put("status",if(controller?.stopReason==null)"COMPLETED" else "INTERRUPTED").put("stop_reason",controller?.stopReason ?: JSONObject.NULL)
            .put("started_at", started).put("finished_at", Instant.now().toString())
            .put("config", JSONObject().put("threads", threads).put("delegate", delegate)
                .put("cpu_threads_selected",if(delegate=="cpu")threads else JSONObject.NULL)
                .put("nnapi_configuration",if(delegate=="nnapi")"driver_managed" else JSONObject.NULL))
            .put("classification", Metrics.classification(labels.take(completed), predicted, dataset.classes)).put("performance", performance)
            .put("device_metadata", JSONObject().put("model", Build.MODEL).put("android_version", Build.VERSION.RELEASE).put("battery_pct", battery)
                .put("hardware", hardware?.json() ?: JSONObject.NULL))
            .put("measurement_details", JSONObject().put("actual_delegate", actual).put("warmup_inferences", warmups)
                .put("completed_interpreter_run_calls", warmups + completed).put("batch_size", 1).put("ram_sampling_interval_ms", 1000)
                .put("ram_sample_count", captured.size).put("cpu_interval_count", cpuSamples.size).put("cpu_clock_resolution_ms", 10)
                .put("latencies_ms", JSONArray(latencies)).put("thread", Thread.currentThread().name)
                .put("nnapi_note", if (delegate == "nnapi") "Java Interpreter tidak mengekspos jumlah node yang didelegasikan; akselerasi/fallback tidak diklaim" else JSONObject.NULL))
        result.getJSONObject("measurement_details").put("measurement_protocol","batch_session_ui_v5").put("monitoring_revision", "ui_hardware_v1")
            .put("presentation_revision","refined_ui_20261024_v5").put("native_runtime_version",TensorFlowLite.runtimeVersion())
            .put("thread_setting_scope","TFLite CPU operators only; not core pinning or GPU/NPU thread count")
            .put("nnapi_accelerator_scheduling",if(delegate=="nnapi")"driver_managed_execution_unverified" else JSONObject.NULL)
            .put("cpu_ops_thread_limit",threads)
            .put("cpu_percent_basis", "100%=one logical CPU; process total may exceed100%; not per-core load")
            .put("cpu_capacity_denominator", cpuCapacity).put("cpu_capacity_basis", "process_cpu_percent / available logical CPUs; scheduler affinity not controlled")
            .put("resource_samples", JSONArray(observed.map { it.json() })).put("native_latencies_ms", JSONArray(nativeLatencies))
            .put("gpu_utilization_available", false).put("per_core_utilization_available", false)
            .put("unavailable_reason", "No verified Android GPU/per-core utilization source; values are null, not zero")
            .put("ram_sampling_actual_intervals_ms", JSONArray(captured.zipWithNext().map { (a,b) -> (b.wall-a.wall)/1e6 }))
            .put("build_revision", "refined_ui_20261024_v5")
        result.getJSONObject("measurement_details").put("ram_sampling_interval_ms",1000).put("record_lengths",JSONArray(recordLengths)).put("read_ms",JSONArray(readTimes)).put("resize_allocate_ms",JSONArray(breakdown.map{it.resizeMs})).put("reset_ms",JSONArray(breakdown.map{it.resetMs})).put("copy_input_ms",JSONArray(breakdown.map{it.setInputMs})).put("read_output_ms",JSONArray(breakdown.map{it.getOutputMs})).put("invoke_only_ms",JSONArray(breakdown.map{it.pureRunMs})).put("scope","Preprocessed input; no raw ECG preprocessing timed; full-record batch1")
        if (latencyDiagnostics) {
            require(breakdown.size == completed)
            result.put("latency_diagnosis", JSONObject().put("enabled", true).put("native_runtime_version", TensorFlowLite.runtimeVersion())
                .put("rows", JSONArray(breakdown.map { t -> JSONObject().put("set_input_ms", t.setInputMs).put("interpreter_run_ms", t.runMs)
                    .put("get_output_ms", t.getOutputMs).put("native_invoke_ms", t.nativeMs ?: JSONObject.NULL) }))
                .put("mean_set_input_ms", breakdown.map { it.setInputMs }.average())
                .put("mean_interpreter_run_ms", breakdown.map { it.runMs }.average())
                .put("mean_get_output_ms", breakdown.map { it.getOutputMs }.average())
                .put("scope", "setInput includes tensor lookup/clear/encoding; run includes Java/JNI buffer copies; getOutput includes rewind/decode/finite/probability checks; NPY read, UI progress and resource sampling excluded from timed interval"))
        }
        result
    }
}
