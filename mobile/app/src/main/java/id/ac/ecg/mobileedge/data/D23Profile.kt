package id.ac.ecg.mobileedge.data

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.app.ActivityManager
import android.os.*
import kotlinx.coroutines.*
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.TensorFlowLite
import java.io.File
import java.time.Instant
import java.util.UUID
import kotlin.math.abs

/** Explicit opt-in: old fixed/full-record packages retain their existing semantics. */
object D23Profile {
    const val ID="d23_window1000_mean_softmax_v1"
    fun selected(model:ModelItem)=model.metadata.optString("inference_profile")==ID
    fun starts(length:Int):List<Int> {
        require(length>=1000){"D23 record must contain at least1000 samples"}
        val out=(0..length-1000 step 1000).toMutableList()
        if(out.last()+1000<length)out.add(length-1000)
        return out
    }
    fun rejection(model:ModelItem,dataset:DatasetItem):String? {
        if(model.metadata.optString("inference_profile")!=ID || dataset.metadata.optString("inference_profile")!=ID)return "Profil model/dataset D23 tidak cocok"
        if(model.variable || !dataset.variable || model.inputShape!=listOf(1,1000,1) || dataset.shape!=listOf(-1,1))return "Kontrak window1000 D23 tidak cocok"
        if(model.classes!=listOf("Normal","LBBB","RBBB") || model.classes!=dataset.classes || model.outputShape!=listOf(1,3))return "Kelas D23 tidak cocok"
        if(model.metadata.optString("quantization")!="float32")return "D23 memerlukan FP32"
        val prep=model.metadata.getJSONObject("preprocessing_required")
        for(k in listOf("pipeline_sha256","statistics_sha256"))if(prep.optString(k).length!=64 || prep.optString(k)!=dataset.metadata.optString(k))return "Identitas source preprocessing D23 berbeda"
        if(prep.optInt("sampling_rate_hz")!=100 || dataset.metadata.optInt("sampling_rate_hz")!=100 || prep.optString("lead")!="I" || dataset.metadata.optString("lead")!="I" || dataset.metadata.optString("normalization")!="source_train_mean_population_sd")return "Lead/normalisasi/frekuensi D23 berbeda"
        return null
    }
}

object D23Classification {
    fun compute(labels:List<LabelRow>,p:List<DoubleArray>,classes:List<String>):JSONObject {
        val j=Metrics.classification(labels,p,classes);val n=p.size
        if(n==0)return j.put("coverage",0).put("balanced_accuracy",JSONObject.NULL).put("macro_AUROC",JSONObject.NULL).put("ECE",JSONObject.NULL)
        val rows=j.getJSONArray("per_class");var aucSum=0.0;var aucCount=0
        for(c in classes.indices){
            val positives=labels.count{it.index==c};val negatives=n-positives
            val sorted=p.indices.sortedBy{p[it][c]};var i=0;var rankSum=0.0
            while(i<n){var end=i+1;while(end<n && p[sorted[end]][c]==p[sorted[i]][c])end++;val rank=(i+1+end)/2.0
                for(k in i until end)if(labels[sorted[k]].index==c)rankSum+=rank;i=end}
            val r=rows.getJSONObject(c);val matrix=j.getJSONArray("confusion_matrix");var fp=0
            for(k in classes.indices)if(k!=c)fp+=matrix.getJSONArray(k).getInt(c)
            r.put("FPR",if(negatives==0)JSONObject.NULL else fp.toDouble()/negatives)
            if(positives>0 && negatives>0){val auc=(rankSum-positives.toDouble()*(positives+1)/2)/(positives.toDouble()*negatives);r.put("AUROC",auc);aucSum+=auc;aucCount++}else r.put("AUROC",JSONObject.NULL)
        }
        var ece=0.0
        for(bin in 0..14){val ix=p.indices.filter{minOf(14,(p[it].maxOrNull()!!*15).toInt())==bin};if(ix.isEmpty())continue
            val confidence=ix.map{p[it].maxOrNull()!!}.average();val acc=ix.count{k->p[k].indices.maxBy{p[k][it]}==labels[k].index}.toDouble()/ix.size;ece+=ix.size.toDouble()/n*abs(confidence-acc)}
        return j.put("balanced_accuracy",j.getDouble("macro_recall")).put("macro_AUROC",if(aucCount==classes.size)aucSum/aucCount else JSONObject.NULL).put("ECE",ece).put("ECE_bins",15)
    }
}

/** Production D23 engine used by visible Batch and isolated thread profiling. */
class D23BatchEvaluator(private val context:Context,private val telemetry:((ResourceSample)->Unit)?,private val hardware:HardwareProfile?,private val observation:((BatchObservation)->Unit)?,private val controller:EvaluationSessionController?) {
    suspend fun evaluate(model:ModelItem,dataset:DatasetItem,threads:Int,delegate:String,battery:Int,onProgress:(Int,Int,String)->Unit):JSONObject=coroutineScope {
        require(D23Profile.rejection(model,dataset)==null){D23Profile.rejection(model,dataset)!!};require(BatchExecutionPolicy.rejection(true,threads,delegate,hardware?.threadLimit ?: Runtime.getRuntime().availableProcessors())==null) {
            BatchExecutionPolicy.rejection(true,threads,delegate,hardware?.threadLimit ?: Runtime.getRuntime().availableProcessors())!!
        }
        verifyHash(model.metadata.getString("sha256"),sha256(File(model.folder,"model.tflite")));verifyHash(dataset.metadata.getString("sha256"),dataset.actualHash())
        val pm=context.getSystemService(PowerManager::class.java);val ext=File(context.getExternalFilesDir(null),"d23_phone_targets_20261105")
        fun guard():String? {
            val b=context.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))?:return "battery_telemetry_missing"
            if(b.getIntExtra("temperature",Int.MAX_VALUE)>=400)return "temperature_at_least40C"
            if(Build.VERSION.SDK_INT>=29){if(pm.currentThermalStatus>=PowerManager.THERMAL_STATUS_MODERATE)return "thermal_moderate"}else return "thermal_API_unavailable"
            if(!pm.isInteractive)return "screen_not_interactive"
            val process=ActivityManager.RunningAppProcessInfo();ActivityManager.getMyMemoryState(process)
            if(process.importance!=ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND)return "app_not_foreground"
            val active=File(ext,"campaign_active.json")
            if(active.exists() && JSONObject(active.readText()).optBoolean("active")){
                val heartbeat=File(ext,"heartbeat.txt");val stamp=heartbeat.takeIf{it.exists()}?.readText()?.trim()?.toLongOrNull()?:0
                if(System.currentTimeMillis()-stamp>30000)return "ADB_heartbeat_stale"
            }
            return null
        }
        fun safe():Boolean {val reason=guard();if(reason!=null)controller?.stop(reason);return reason==null && controller?.stopReason==null}
        val label=Csv.labels(File(dataset.folder,"labels.csv"),dataset.classes,dataset.count)
        val predicted=mutableListOf<DoubleArray>();val counts=mutableListOf<Int>();val readMs=mutableListOf<Double>();val recordMs=mutableListOf<Double>();val windowMs=mutableListOf<Double>();val invokeMs=mutableListOf<Double>();val aggregateMs=mutableListOf<Double>();val timings=JSONArray();val samples=JSONArray()
        val cpuCapacity=hardware?.threadLimit?:Runtime.getRuntime().availableProcessors();val startText=Instant.now().toString();val prepStart=SystemClock.elapsedRealtime();var previousCpu=Process.getElapsedCpuTime();var previousWall=SystemClock.elapsedRealtimeNanos();var activeCpuStart=previousCpu;var activeStart=prepStart;var warmups=0;val acc=MetricsAccumulator(3);var lastProgress=0L
        fun sample(){val wall=SystemClock.elapsedRealtimeNanos();val cpu=Process.getElapsedCpuTime();val info=Debug.MemoryInfo();Debug.getMemoryInfo(info)
            val percent=if(wall>previousWall)(cpu-previousCpu)*1e6/(wall-previousWall)*100 else 0.0
            val point=ResourceSample((SystemClock.elapsedRealtime()-activeStart).toDouble(),percent,percent/cpuCapacity,info.totalPss/1024.0,predicted.size);telemetry?.invoke(point)
            val b=context.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED));samples.put(point.json().put("temperature_C",(b?.getIntExtra("temperature",0)?:0)/10.0).put("battery_pct",b?.getIntExtra("level",-1)).put("plugged",b?.getIntExtra("plugged",-1)).put("thermal_status",if(Build.VERSION.SDK_INT>=29)pm.currentThermalStatus else JSONObject.NULL));previousCpu=cpu;previousWall=wall}
        var prepMs=0L;var activeMs=0L;var activeCpuMs=0L
        TfliteSession(File(model.folder,"model.tflite"),model.metadata,threads,"cpu").use{session->
            session.verifyShapeAndType();dataset.openReader().use{reader->
                val first=reader.sample(0).copyOfRange(0,1000)
                repeat(50){ensureActive();if(safe()){session.invoke(first);warmups++}}
                prepMs=SystemClock.elapsedRealtime()-prepStart;activeStart=SystemClock.elapsedRealtime();previousCpu=Process.getElapsedCpuTime();activeCpuStart=previousCpu;previousWall=SystemClock.elapsedRealtimeNanos();controller?.running();sample()
                val sampler=launch(Dispatchers.Default){while(isActive){delay(1000);sample()}}
                try{
                    for(index in 0 until reader.count){ensureActive();if(!safe())break
                        val begin=SystemClock.elapsedRealtimeNanos();val x=reader.sample(index);val afterRead=SystemClock.elapsedRealtimeNanos();val starts=D23Profile.starts(x.size);val probs=mutableListOf<DoubleArray>();val local=JSONArray();var interrupted=false
                        for(s in starts){if(!safe()){interrupted=true;break};val a=SystemClock.elapsedRealtimeNanos();var timing:TfliteSession.InvocationTiming?=null
                            val p=session.invoke(x.copyOfRange(s,s+1000),timing={timing=it});val elapsed=(SystemClock.elapsedRealtimeNanos()-a)/1e6;probs.add(p);windowMs.add(elapsed);invokeMs.add(timing!!.pureRunMs);local.put(JSONObject().put("start",s).put("window_wall_ms",elapsed).put("invoke_only_ms",timing!!.pureRunMs).put("native_ms",timing!!.nativeMs?:JSONObject.NULL))}
                        if(interrupted)break
                        val aggStart=SystemClock.elapsedRealtimeNanos();val output=DoubleArray(3){c->probs.sumOf{it[c]}/probs.size};val end=SystemClock.elapsedRealtimeNanos();predicted.add(output);counts.add(starts.size);readMs.add((afterRead-begin)/1e6);recordMs.add((end-begin)/1e6);aggregateMs.add((end-aggStart)/1e6);timings.put(local)
                        val best=output.indices.maxBy{output[it]};acc.add(label[index].index,best);val now=SystemClock.elapsedRealtime()
                        if(now-lastProgress>=1000 || index==reader.count-1){lastProgress=now;onProgress(index+1,reader.count,"D23 rekaman ${index+1}/${reader.count}");observation?.invoke(BatchObservation(index,label[index].id,label[index].name,dataset.classes[best],x,acc.correct,index+1,now-activeStart,acc.macroF1,output[best]))}
                    }
                }finally{sampler.cancelAndJoin();sample();activeMs=SystemClock.elapsedRealtime()-activeStart;activeCpuMs=Process.getElapsedCpuTime()-activeCpuStart}
            }
        }
        val n=predicted.size;val classification=D23Classification.compute(label.take(n),predicted,dataset.classes).put("coverage",n.toDouble()/dataset.count).put("records",n)
        val rows=classification.getJSONArray("predictions");for(i in 0 until rows.length())rows.getJSONObject(i).put("window_count",counts[i])
        fun metric(v:List<Double>,q:Double):Any=if(v.isEmpty())JSONObject.NULL else Metrics.percentile(v,q)
        val cpuValues=(0 until samples.length()).map{samples.getJSONObject(it).optDouble("process_cpu_percent",Double.NaN)}.filter{it.isFinite()};val ram=(0 until samples.length()).map{samples.getJSONObject(it).getDouble("pss_mib")}
        val perf=JSONObject().put("n_inferences",n).put("n_records",n).put("n_windows",counts.sum()).put("active_duration_ms",activeMs).put("preparation_ms",prepMs).put("median_latency_ms",metric(recordMs,.5)).put("p90_latency_ms",metric(recordMs,.9)).put("p95_latency_ms",metric(recordMs,.95)).put("mean_latency_ms",if(recordMs.isEmpty())JSONObject.NULL else recordMs.average()).put("window_invoke_median_ms",metric(invokeMs,.5)).put("window_invoke_p95_ms",metric(invokeMs,.95)).put("throughput_per_sec",if(recordMs.sum()>0)n*1000.0/recordMs.sum() else JSONObject.NULL).put("invoke_throughput_per_sec",if(invokeMs.sum()>0)counts.sum()*1000.0/invokeMs.sum() else JSONObject.NULL).put("session_rate_per_sec",if(activeMs>0)n*1000.0/activeMs else JSONObject.NULL).put("mean_cpu_percent",if(activeMs<=0)JSONObject.NULL else activeCpuMs*100.0/activeMs).put("mean_cpu_capacity_percent",if(activeMs<=0)JSONObject.NULL else activeCpuMs*100.0/activeMs/cpuCapacity).put("mean_ram_mb",ram.average()).put("peak_ram_mb",ram.maxOrNull()).put("model_size_bytes",File(model.folder,"model.tflite").length())
        val detail=JSONObject().put("measurement_protocol",if(observation==null)"d23_thread_profile_v1" else "d23_batch_session_ui_v1").put("inference_profile",D23Profile.ID).put("warmup_inferences",warmups).put("completed_interpreter_run_calls",warmups+windowMs.size).put("window_count_per_record",JSONArray(counts)).put("read_ms",JSONArray(readMs)).put("record_processing_ms",JSONArray(recordMs)).put("aggregate_ms",JSONArray(aggregateMs)).put("window_wall_ms",JSONArray(windowMs)).put("invoke_only_ms",JSONArray(invokeMs)).put("per_record_window_timing",timings).put("resource_samples",samples).put("native_runtime_version",TensorFlowLite.runtimeVersion()).put("actual_delegate","cpu_xnnpack_requested_execution_unverified").put("cpu_capacity_denominator",cpuCapacity).put("ram_sampling_interval_ms",1000).put("scope","N1 preprocessed input; record timer includes read/window/copy/reset/invoke/decode/mean softmax; offline resampling and N1 excluded; UI/telemetry reflected in active session")
        JSONObject().put("run_id",UUID.randomUUID().toString()).put("model_id",model.id).put("dataset_id",dataset.id).put("model_metadata",JSONObject(model.metadata.toString())).put("dataset_metadata",JSONObject(dataset.metadata.toString())).put("mode","BATCH").put("status",if(n==dataset.count && warmups==50 && controller?.stopReason==null)"COMPLETED" else "INTERRUPTED").put("stop_reason",controller?.stopReason?:JSONObject.NULL).put("started_at",startText).put("finished_at",Instant.now().toString()).put("config",JSONObject().put("threads",threads).put("delegate","cpu").put("cpu_threads_selected",threads)).put("classification",classification).put("performance",perf).put("measurement_details",detail).put("device_metadata",JSONObject().put("model",Build.MODEL).put("android_version",Build.VERSION.RELEASE).put("battery_pct",battery).put("hardware",hardware?.json()?:JSONObject.NULL))
    }
}
