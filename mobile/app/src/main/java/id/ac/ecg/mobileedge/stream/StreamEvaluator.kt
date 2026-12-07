package id.ac.ecg.mobileedge.stream

import android.os.*
import id.ac.ecg.mobileedge.data.*
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.Channel
import org.json.*
import org.tensorflow.lite.TensorFlowLite
import java.io.File
import java.time.Instant
import java.util.UUID

data class StreamSnapshot(val phase:String, val elapsedMs:Long, val windows:Int, val samples:Long,
    val gaps:Int, val skipped:Int, val prediction:String?, val confidence:Double?, val values:FloatArray?,
    val distribution:Map<String,Int>, val standbySeconds:Int=0)

object StreamProfile {
    val e04Models = mapOf(
        "d23_phone1124_resnet_s20261211" to "aa97f25fb16440c4df2a299fe41ce9e7de6e7354291fb49953b952c67a93aa3f",
        "d23_phone1124_lstm_concat_s20261211" to "2b1ce63e90acba64578f0398429eddb7623b6464ec04ff383e00e446fcc6c503",
        "d23_phone1124_mobile_s20261211" to "55694f6d56bea36c185fde72f91b447dce0011d1651fb57f87aca9118588ffc4",
        "d23_gru_gru_2x208_frame8_s20261211" to "3040296bfe54385fa6544b3d8548dd44f4723a97595e873515d619042b846fe2"
    )
    private val e04Pipeline = "3c67daa2ce431467d0037c45e4cbfef6d4ade1493eaf699e1ef45602a71fd3bc"
    private val e04Statistics = "820e1201f50c87991090a0793fb768a3173c7530270fc318c27f80cfbc2a1d42"
    fun isE04(model: ModelItem) = e04Models[model.id] == model.metadata.optString("sha256")
    private val e35Hashes=setOf("ad0dbcf524c2218cbf615bc0df404ab7490b988d194cafc15f4c79d7dafab3d8",
        "0cac49d21518d3786d93ec25fb57043df203f6aba9d641b3ec48ffc31cfc0804",
        "0f165be3b290d88d1e7cff28e74f77c9c86cbcd264b3d591a57a56f4dde63ebb")
    fun preprocessor(model:ModelItem):StreamPreprocessor {
        require(rejection(model)==null)
        return if(isE04(model))
            StreamPreprocessor(StreamPreprocessor.E35_MEAN,StreamPreprocessor.E35_SD,StreamPreprocessor.E04_PROFILE)
        else if(model.metadata.optString("sha256") in e35Hashes)
            StreamPreprocessor(StreamPreprocessor.E35_MEAN,StreamPreprocessor.E35_SD,StreamPreprocessor.E35_PROFILE)
        else StreamPreprocessor()
    }
    private val hashes=setOf("14e105bbaea07e2b7bb6115b3950e58b0b057f5a98e9a815e6e300185d435752",
        "9f092e263e06d649d3026b7f5e2197e68f93f12b1f32ff82c6ed08e85d1d6a18",
        "708c24661cdf91850e8f983a9ba4c1ed995bb3df0c3a5fc79a2272b28f70bd80")
    fun rejection(model:ModelItem?):String? {
        if(model==null)return "Pilih model."
        val p=model.metadata.optJSONObject("preprocessing_required") ?: return "Profil preprocessing tidak tersedia."
        val e04=isE04(model)
        if((e04 || model.metadata.optString("sha256") in e35Hashes) && !model.variable &&
            model.metadata.optString("inference_profile")=="d23_window1000_mean_softmax_v1" &&
            model.metadata.optString("input_dtype")=="float32" && model.metadata.optString("quantization")=="float32" &&
            model.metadata.optJSONArray("input_shape")?.toString()=="[1,1000,1]" &&
            model.metadata.optJSONArray("output_shape")?.toString()=="[1,3]" &&
            model.classes==listOf("Normal","LBBB","RBBB") && p.optInt("sampling_rate_hz")==100 && p.optString("lead")=="I" &&
            p.optString("normalization")=="source_train_mean_population_sd" &&
            (!e04 || model.metadata.optInt("seed")==20261211) &&
            p.optString("pipeline_sha256")==if(e04)e04Pipeline else "f7ac149becb6d85bd5fbc667e5512dcaef66c2fda683168e6ed197c9d348f8d0") {
            if(p.optString("statistics_sha256")==if(e04)e04Statistics else "f826cd866b737ef989ce8a63cc7ba7c5031e5f8918a1d115a2d0efc7d6a483ef")return null
        }
        return if(model.metadata.optString("sha256") in hashes && model.variable && model.classes==listOf("Normal","LBBB","RBBB") &&
            p.optInt("sampling_rate_hz")==100 && p.optString("lead")=="I" && p.optString("normalization")=="source_train_mean_population_sd" &&
            p.optString("pipeline_sha256")=="41bbae26a768512656d472fc6e2f6a84674f2a175aa087cab10a7bb7d5de1626" &&
            p.optString("statistics_sha256")=="2ab32087022602f8914b033eefed8510ca7be42610b03cea0ffdf0d1eb51f8b6") null
        else "Model belum memiliki profil Stream 100 Hz yang didukung. Batch tetap tersedia."
    }
}

/** Bounded transport: a slow consumer interrupts instead of silently losing samples. */
class StreamEvaluator(private val repository:EvaluationRepository, private val controller:EvaluationSessionController) {
    private data class Frame(val points:List<EcgPoint>,val arrival:Long)
    private val frames=Channel<Frame>(64)
    private val events=java.util.concurrent.ConcurrentLinkedQueue<String>()
    fun accept(points:List<EcgPoint>) {
        if(!frames.trySend(Frame(points,SystemClock.elapsedRealtime())).isSuccess)controller.stop("BUFFER_OVERFLOW")
    }
    fun event(type:String,detail:String){events.add(JSONObject().put("time",Instant.now().toString()).put("type",type).put("detail",detail).toString())}
    suspend fun evaluate(model:ModelItem,threads:Int,backend:String,hardware:HardwareProfile,sensor:PolarConnectionManager,
        condition:String,telemetry:(ResourceSample)->Unit,observe:(StreamSnapshot)->Unit):RunItem = withContext(Dispatchers.IO) {
        require(StreamProfile.rejection(model)==null)
        verifyHash(model.metadata.getString("sha256"),sha256(File(model.folder,"model.tflite")))
        val id=UUID.randomUUID().toString();val folder=repository.temporaryFolder(id)
        val started=Instant.now().toString();val buffer=StreamBuffer();val prep=StreamProfile.preprocessor(model)
        val e04=prep.profile==StreamPreprocessor.E04_PROFILE
        val rows=JSONArray();val resources=JSONArray();val latency=mutableListOf<Double>();val invoke=mutableListOf<Double>();val native=mutableListOf<Double>()
        val distribution=model.classes.associateWith{0}.toMutableMap()
        var firstArrival:Long?=null;var lastArrival=0L;var activeStart:Long?=null;var activeEnd:Long?=null
        var nextSlot=0L;var skipped=0;var lastUi=0L;var lastCpu:Long?=null;var lastWall:Long?=null
        var prediction:String?=null;var confidence:Double?=null;var latest:FloatArray?=null
        var failure:String?=null
        val preparationStart=SystemClock.elapsedRealtime()
        var signalStart:Long?=if(e04)null else preparationStart
        var warmupMs=0L
        var preparationMs=0L;var warmups=0
        var activeSamples=0L;var contextSamples=0;var preparationGaps=0
        val context=java.util.ArrayDeque<Pair<EcgPoint,Long>>(1300)
        fun preparing(){
            val signalClock=signalStart
            val age=signalClock?.let{SystemClock.elapsedRealtime()-it} ?: 0L
            val phase=if(!e04)"Bersiap" else if(signalClock==null)"Pemanasan model" else "Menyiapkan sinyal"
            observe(StreamSnapshot(phase,0,0,if(e04)buffer.total else 0,0,0,null,null,null,distribution.toMap(),
                ((StreamPreparationPolicy.MIN_MS-age+999)/1000).toInt().coerceAtLeast(0)))
        }
        preparing()
        File(folder,"raw_ecg.csv").bufferedWriter().use { raw ->
         File(folder,"events.jsonl").bufferedWriter().use { log ->
          raw.appendLine("sensor_timestamp_ns,arrival_elapsed_ms,voltage_uv")
          try {
           TfliteSession(File(model.folder,"model.tflite"),model.metadata,threads,backend).use { session ->
            session.verifyShapeAndType()
            repeat(50){ensureActive();if(controller.stopReason==null){session.invoke(FloatArray(1000));warmups++}
                if(SystemClock.elapsedRealtime()-lastUi>=1000){lastUi=SystemClock.elapsedRealtime();preparing()}
                if(SystemClock.elapsedRealtime()-preparationStart>=if(e04)180_000 else StreamPreparationPolicy.MAX_MS)
                    controller.stop(if(e04)"WARMUP_TIMEOUT" else "PREPARATION_TIMEOUT")
            }
            preparationMs=SystemClock.elapsedRealtime()-preparationStart
            warmupMs=preparationMs
            if(e04 && controller.stopReason==null){signalStart=SystemClock.elapsedRealtime();event("signal_preparation_start","50 warmups completed")}
            withContext(Dispatchers.Main){if(controller.stopReason==null)sensor.stream()}
            val waitStart=SystemClock.elapsedRealtime()
            while(controller.stopReason==null) {
                ensureActive()
                val frame=withTimeoutOrNull(50){frames.receive()}
                if(frame!=null){
                    if(firstArrival==null)firstArrival=frame.arrival
                    lastArrival=frame.arrival
                    frame.points.forEach{p->
                        if(activeStart!=null)raw.appendLine("${p.timestamp},${frame.arrival},${p.voltage}")
                        val valid=buffer.add(p)
                        if(activeStart!=null && valid)activeSamples++
                        if(!valid)context.clear() else {context.addLast(p to frame.arrival);if(context.size>1300)context.removeFirst()}
                    }
                }
                val now=SystemClock.elapsedRealtime()
                if(firstArrival==null && now-waitStart>15_000)controller.stop("NO_SENSOR_DATA")
                if(firstArrival!=null && now-lastArrival>6_000)controller.stop("SENSOR_DATA_TIMEOUT")
                if(activeStart==null && controller.stopReason==null){
                    when(StreamPreparationPolicy.decide(now-checkNotNull(signalStart),true,buffer.size==1300,now-lastArrival)){
                        StreamPreparationPolicy.Decision.READY->{
                            File(folder,"context_ecg.csv").bufferedWriter().use{out->
                                out.appendLine("sensor_timestamp_ns,arrival_elapsed_ms,voltage_uv")
                                context.forEach{(p,arrival)->out.appendLine("${p.timestamp},$arrival,${p.voltage}")}
                            }
                            contextSamples=context.size;preparationGaps=buffer.gaps
                            if(e04)preparationMs=now-checkNotNull(signalStart)
                            activeStart=now;lastCpu=Process.getElapsedCpuTime();lastWall=now
                            controller.running();event("active_start","300 seconds; preparation excluded")
                        }
                        StreamPreparationPolicy.Decision.TIMEOUT->controller.stop("PREPARATION_TIMEOUT: sinyal kontinu belum siap; periksa strap lalu coba lagi")
                        else->Unit
                    }
                }
                if(controller.stopReason!=null)break
                val elapsed=activeStart?.let{now-it} ?: 0L
                if(activeStart!=null && elapsed>=300_000){activeEnd=now;break}
                if(activeStart!=null && elapsed>=nextSlot){
                    val slot=elapsed/2000
                    skipped+=maxOf(0,(slot-nextSlot/2000).toInt())
                    nextSlot=(slot+1)*2000
                    val x=buffer.snapshot()
                    if(x==null || now-lastArrival>StreamPreparationPolicy.FRESH_MS){skipped++;event("slot_skipped","$slot: incomplete/stale")}
                    else {
                        val t0=SystemClock.elapsedRealtimeNanos()
                        try {
                            val values=prep.transform(x);val ready=SystemClock.elapsedRealtimeNanos()
                            var timing:TfliteSession.InvocationTiming?=null
                            val output=session.invoke(values,timing={timing=it})
                            val end=SystemClock.elapsedRealtimeNanos();val best=output.indices.maxBy{output[it]}
                            prediction=model.classes[best];confidence=output[best];distribution[prediction!!]=distribution.getValue(prediction!!)+1
                            latest=values
                            latency.add((end-ready)/1e6);invoke.add(timing!!.pureRunMs);timing!!.nativeMs?.let{native.add(it)}
                            rows.put(JSONObject().put("window_id",rows.length()+1).put("slot",slot).put("elapsed_ms",elapsed)
                                .put("sensor_end_ns",buffer.lastTimestamp).put("pred_label",prediction).put("confidence",confidence)
                                .put("probabilities",JSONArray(output.toList())).put("preprocessing_ms",(ready-t0)/1e6)
                                .put("total_processing_ms",(end-t0)/1e6).put("wall_inference_ms",latency.last()).put("invoke_only_ms",invoke.last()).put("resize_ms",timing!!.resizeMs).put("reset_ms",timing!!.resetMs).put("copy_input_ms",timing!!.setInputMs).put("decode_ms",timing!!.getOutputMs).put("native_invoke_ms",timing!!.nativeMs ?: JSONObject.NULL))
                        } catch(e:IllegalArgumentException){if(e.message=="Sinyal konstan"){skipped++;event("slot_skipped","constant signal")}else throw e}
                    }
                }
                if(now-lastUi>=1000){
                    lastUi=now
                    if(activeStart!=null){
                        val cpu=Process.getElapsedCpuTime();val cpuPercent=lastWall?.let{w->(cpu-lastCpu!!)*100.0/(now-w).coerceAtLeast(1)}
                        val mem=Debug.MemoryInfo();Debug.getMemoryInfo(mem)
                        val point=ResourceSample(elapsed.toDouble(),cpuPercent,cpuPercent?.div(hardware.threadLimit),mem.totalPss/1024.0,rows.length())
                        resources.put(point.json());telemetry(point);lastCpu=cpu;lastWall=now
                    }
                    val wave=if(activeStart==null)null else latest
                    if(activeStart==null)preparing() else observe(StreamSnapshot("Pengamatan aktif",elapsed,rows.length(),activeSamples,buffer.gaps-preparationGaps,skipped,prediction,confidence,wave,distribution.toMap()))
                    raw.flush();while(true){val e=events.poll()?:break;log.appendLine(e)};log.flush()
                }
                if(frame==null)delay(10)
            }
           }
          } catch(e:CancellationException) {
              throw e
          } catch(e:Exception) {
              failure = e.message ?: e.javaClass.simpleName
              controller.stop("ERROR: $failure")
          } finally {
              withContext(NonCancellable+Dispatchers.Main) { sensor.stopStream() }
              frames.close()
              while(true) {
                  val e=events.poll() ?: break
                  log.appendLine(e)
              }
          }
         }
        }
        if(failure==null && controller.stopReason==null)skipped=maxOf(skipped,150-rows.length())
        val duration=activeStart?.let{(activeEnd ?: SystemClock.elapsedRealtime())-it} ?: 0L
        val cpu=(0 until resources.length()).mapNotNull{resources.getJSONObject(it).let{r->if(r.isNull("process_cpu_percent"))null else r.getDouble("process_cpu_percent")}}
        val ram=(0 until resources.length()).map{resources.getJSONObject(it).getDouble("pss_mib")}
        val p=JSONObject().put("n_inferences",rows.length()).put("active_duration_ms",duration).put("preparation_ms",preparationMs)
            .put("session_rate_per_sec",if(duration>0)rows.length()*1000.0/duration else JSONObject.NULL)
            .put("throughput_per_sec",if(latency.isNotEmpty())rows.length()*1000.0/latency.sum() else JSONObject.NULL)
            .put("invoke_throughput_per_sec",if(invoke.isEmpty())JSONObject.NULL else rows.length()*1000.0/invoke.sum())
            .put("model_size_bytes",File(model.folder,"model.tflite").length())
        fun metric(key:String,values:List<Double>,stat:(List<Double>)->Double){p.put(key,if(values.isEmpty())JSONObject.NULL else stat(values))}
        metric("mean_latency_ms",latency){it.average()};metric("median_latency_ms",latency){Metrics.percentile(it,.5)};metric("p95_latency_ms",latency){Metrics.percentile(it,.95)}
        metric("native_median_latency_ms",native){Metrics.percentile(it,.5)};metric("native_p95_latency_ms",native){Metrics.percentile(it,.95)}
        metric("mean_cpu_percent",cpu){it.average()};metric("mean_cpu_capacity_percent",cpu){it.average()/hardware.threadLimit}
        metric("mean_ram_mb",ram){it.average()};metric("peak_ram_mb",ram){it.max()}
        val json=JSONObject().put("run_id",id).put("mode","STREAM").put("status",if(failure!=null)"FAILED" else if(controller.stopReason==null)"COMPLETED" else "INTERRUPTED")
            .put("stop_reason",controller.stopReason ?: JSONObject.NULL).put("started_at",started).put("finished_at",Instant.now().toString())
            .put("model_id",model.id).put("dataset_id","Polar H10").put("model_metadata",JSONObject(model.metadata.toString()))
            .put("dataset_metadata",JSONObject().put("class_labels_ordered",JSONArray(model.classes)))
            .put("config",JSONObject().put("threads",threads).put("delegate",backend))
            .put("device_metadata",JSONObject().put("model",Build.MODEL).put("hardware",hardware.json()))
            .put("performance",p).put("windows",rows).put("stream",JSONObject().put("profile",prep.profile).put("normalization_mean_mV",prep.mean).put("normalization_population_sd_mV",prep.sd).put("sensor_id",sensor.deviceId).put("sensor_battery",sensor.sensorBattery ?: JSONObject.NULL).put("heart_rate_bpm",sensor.heartRate ?: JSONObject.NULL).put("heart_rate_source","Polar HR service").put("sdk_version",PolarConnectionManager.version())
                .put("condition",condition).put("target_active_ms",300000).put("stabilization_ms",0).put("preparation_total_ms",activeStart?.minus(preparationStart) ?: (SystemClock.elapsedRealtime()-preparationStart)).put("standby_min_ms",StreamPreparationPolicy.MIN_MS).put("standby_max_ms",StreamPreparationPolicy.MAX_MS).put("context_samples",contextSamples).put("context_file","context_ecg.csv").put("context_excluded_from_active",true).put("frame_freshness_ms",StreamPreparationPolicy.FRESH_MS).put("window_ms",10000).put("stride_ms",2000)
                .put("sample_count",activeSamples).put("gaps",buffer.gaps-preparationGaps).put("preparation_gaps",preparationGaps).put("skipped_slots",skipped).put("distribution",JSONObject(distribution as Map<*,*>)).put("mean_confidence",if(rows.length()==0)JSONObject.NULL else (0 until rows.length()).map{rows.getJSONObject(it).getDouble("confidence")}.average())
                .put("lead_note","Chest ECG, not validated as Lead I; no ground truth"))
            .put("measurement_details",JSONObject().put("build_revision",if(e04)"stream_e04_v17" else if(prep.profile==StreamPreprocessor.E35_PROFILE)"e35_stream_20261109_v12" else "standby_ui_20261027_v6").put("measurement_protocol",if(e04)"stream_session_e04_v1" else if(prep.profile==StreamPreprocessor.E35_PROFILE)"stream_session_e35_v1" else "stream_session_ui_v6").put("native_runtime_version",TensorFlowLite.runtimeVersion())
                .put("warmup_inferences",warmups).put("completed_interpreter_run_calls",warmups+rows.length()).put("ram_sampling_interval_ms",1000).put("resource_samples",resources)
                .put("latencies_ms",JSONArray(latency)).put("invoke_only_ms",JSONArray(invoke)).put("native_latencies_ms",JSONArray(native)).put("cpu_capacity_denominator",hardware.threadLimit))
        if(e04){
            json.getJSONObject("performance").put("warmup_duration_ms",warmupMs)
            json.getJSONObject("stream").put("signal_preparation_ms",
                signalStart?.let{(activeStart ?: SystemClock.elapsedRealtime())-it} ?: JSONObject.NULL)
                .put("scheduled_slots",150)
        }
        File(folder,"run_result.json").writeText(json.toString(2))
        File(folder,"predictions.csv").bufferedWriter().use{out->out.appendLine("window_id,slot,elapsed_ms,pred_label,confidence,prob_0,prob_1,prob_2");for(i in 0 until rows.length()){val r=rows.getJSONObject(i);out.appendLine(listOf("window_id","slot","elapsed_ms","pred_label","confidence").joinToString(","){Csv.escape(r.get(it).toString())}+","+r.getJSONArray("probabilities").let{a->(0 until a.length()).joinToString(","){a.getDouble(it).toString()}})}}
        RunItem(folder,json)
    }
}
