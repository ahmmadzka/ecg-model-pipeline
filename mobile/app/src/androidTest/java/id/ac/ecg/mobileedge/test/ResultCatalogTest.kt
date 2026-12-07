package id.ac.ecg.mobileedge.test

import android.content.Context
import android.content.ContextWrapper
import android.os.SystemClock
import androidx.test.platform.app.InstrumentationRegistry
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.ui.ComparisonDialog
import kotlinx.coroutines.runBlocking
import org.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.security.MessageDigest

class ResultCatalogTest {
 @Test fun headersCacheSelectedReadsAndLegacyCompatibility(){
  val ctx=InstrumentationRegistry.getInstrumentation().targetContext
  val base=java.nio.file.Files.createTempDirectory(ctx.cacheDir.toPath(),"lazy_catalog_test_").toFile()
  try{
   val files=File(base,"files").apply{mkdirs()};val cache=File(base,"cache").apply{mkdirs()}
   val runs=File(files,"runs").apply{mkdirs()};val headers=File(cache,"result_headers_v1")
   val predictions=JSONArray();repeat(2812){predictions.put(JSONObject().put("record_id","r$it").put("true_label","Normal").put("pred_label","Normal").put("probabilities",JSONArray(listOf(.8,.1,.1))))}
   val samples=JSONArray();repeat(300){samples.put(JSONObject().put("elapsed_ms",it*1000).put("pss_mib",100).put("cpu_capacity_percent",3.0))}
   for(i in 0 until 15){
    val id="run%02d".format(i);val folder=File(runs,id).apply{mkdirs()}
    val j=JSONObject().put("run_id",id).put("started_at","2026-01-01T00:%02d:00Z".format(i))
     .put("model_id","model$i").put("dataset_id","same-dataset")
     .put("dataset_metadata",JSONObject().put("sha256","a".repeat(64)).put("class_labels_ordered",JSONArray(listOf("Normal","LBBB","RBBB"))))
     .put("config",JSONObject().put("threads",4).put("delegate","cpu"))
     .put("device_metadata",JSONObject().put("model","fixture-phone"))
     .put("classification",JSONObject().put("accuracy",if(i==0)JSONObject.NULL else .8).put("macro_precision",.7).put("macro_recall",.6).put("macro_f1",.65).put("predictions",predictions).put("confusion_matrix",JSONArray().put(JSONArray(listOf(1,0,0)))))
     .put("performance",JSONObject().put("n_inferences",2812).put("median_latency_ms",12.0).put("p95_latency_ms",13.0).put("model_size_bytes",1000))
     .put("measurement_details",JSONObject().put("measurement_protocol","batch_session_ui_v5").put("native_runtime_version","fixture-runtime").put("resource_samples",samples).put("latencies_ms",JSONArray(List(2812){12.0})))
     .put("future",JSONObject().put("unknown_nested",JSONArray().put(JSONObject().put("escaped","quote \\\" \\ newline\n日本語"))))
    if(i>0)j.put("display_name","H%02d".format(i+1)).put("mode","BATCH").put("status","COMPLETED")
    File(folder,"run_result.json").writeText(j.toString())
   }
   // A long ignored value exercises streaming skip, not a tiny-header-only fixture.
   File(runs,"run00/run_result.json").let{file->val j=JSONObject(file.readText()).put("unused_long_text","x".repeat(2*1024*1024));file.writeText(j.toString())}
   fun hash(file:File)=MessageDigest.getInstance("SHA-256").digest(file.readBytes()).joinToString(""){"%02x".format(it)}
   val before=runs.walkTopDown().filter{it.isFile}.associate{it.relativeTo(runs).path to hash(it)}
   val sourceBytes=before.keys.sumOf{File(runs,it).length()}
   val reads=mutableListOf<Pair<String,ResultReadKind>>()
   val catalog=ResultCatalog(runs,headers,observeRead={id,kind->reads.add(id to kind)})
   val start=SystemClock.elapsedRealtimeNanos();val rows=catalog.summaries();val coldMs=(SystemClock.elapsedRealtimeNanos()-start)/1e6
   assertEquals(15,rows.size);assertEquals("run14",rows.first().id);assertEquals(15,reads.count{it.second==ResultReadKind.HEADER});assertTrue(reads.none{it.second!=ResultReadKind.HEADER})
   val old=rows.first{it.id=="run00"};assertEquals("",old.displayName);assertEquals("BATCH",old.mode);assertEquals("COMPLETED",old.status);assertNull(old.accuracy)
   assertTrue(rows.all{it.json().toString().length<1024})
   reads.clear()
   val cacheOnly=ResultCatalog(runs,headers,sourceReader={error("Warm header list must not open a result file")})
   val warmStart=SystemClock.elapsedRealtimeNanos();assertEquals(rows,cacheOnly.summaries());val warmMs=(SystemClock.elapsedRealtimeNanos()-warmStart)/1e6
   val detail=catalog.detail("run07");assertEquals(2812,detail.json.getJSONObject("classification").getJSONArray("predictions").length());assertEquals(300,detail.json.getJSONObject("measurement_details").getJSONArray("resource_samples").length())
   assertEquals(listOf("run07" to ResultReadKind.DETAIL),reads)
   reads.clear();val chosen=catalog.comparisons(listOf("run00","run07","run14"))
   assertEquals(listOf("run00","run07","run14"),reads.map{it.first});assertTrue(reads.all{it.second==ResultReadKind.COMPARISON})
   assertNull(ComparisonDialog.rejection(chosen))
   chosen.forEach{run->assertFalse(run.json.getJSONObject("classification").has("predictions"));assertFalse(run.json.getJSONObject("measurement_details").has("resource_samples"));assertFalse(run.json.getJSONObject("measurement_details").has("latencies_ms"));assertFalse(run.json.has("future"))}
   assertEquals(before,runs.walkTopDown().filter{it.isFile}.associate{it.relativeTo(runs).path to hash(it)})
   val streamRuns=File(base,"stream_runs").apply{mkdirs()}
   for(i in 0..1){
    val id="stream$i";val folder=File(streamRuns,id).apply{mkdirs()}
    val streamJson=JSONObject(detail.json.toString()).put("run_id",id).put("mode","STREAM").put("status","COMPLETED").put("dataset_id","Polar H10")
     .put("dataset_metadata",JSONObject().put("class_labels_ordered",JSONArray(listOf("Normal","LBBB","RBBB"))))
     .put("stream",JSONObject().put("profile","h10_130_100_source_stats_v1").put("condition","Duduk").put("sensor_id","fixture-sensor").put("target_active_ms",300000).put("distribution",JSONObject().put("Normal",150)))
     .put("windows",JSONArray(List(150){JSONObject().put("window_id",it+1).put("confidence",.8)}))
    streamJson.remove("classification");streamJson.getJSONObject("performance").put("mean_cpu_capacity_percent",JSONObject.NULL)
    File(folder,"run_result.json").writeText(streamJson.toString())
   }
   val streamCatalog=ResultCatalog(streamRuns,File(base,"stream_cache"))
   assertTrue(streamCatalog.summaries().all{it.mode=="STREAM"&&it.accuracy==null})
   val streams=streamCatalog.comparisons(listOf("stream0","stream1"));assertNull(ComparisonDialog.rejection(streams))
   streams.forEach{assertFalse(it.json.has("windows"));assertFalse(it.json.has("classification"));assertTrue(it.json.getJSONObject("performance").isNull("mean_cpu_capacity_percent"))}
   assertEquals(150,streamCatalog.detail("stream0").json.getJSONArray("windows").length())
   // Source edits and damaged cache cannot leave a stale header or trigger a full-detail read.
   val source=File(runs,"run07/run_result.json");source.writeText(JSONObject(source.readText()).put("display_name","Renamed result").toString());source.setLastModified(source.lastModified()+2000)
   reads.clear();assertEquals("Renamed result",catalog.summaries().first{it.id=="run07"}.displayName);assertEquals(listOf("run07" to ResultReadKind.HEADER),reads)
   File(headers,"run05.json").writeText("{broken");reads.clear();assertEquals(15,catalog.summaries().size);assertEquals(listOf("run05" to ResultReadKind.HEADER),reads)
   File(runs,"broken").mkdirs();File(runs,"broken/run_result.json").writeText("{broken");assertEquals(15,catalog.summaries().size)
   File(runs,"run14/run_result.json").delete();assertFalse(catalog.summaries().any{it.id=="run14"})
   assertThrows(Exception::class.java){catalog.detail("run14")};assertThrows(IllegalArgumentException::class.java){catalog.detail("../run00")}
   assertThrows(IllegalArgumentException::class.java){catalog.comparisons(listOf("run00"))}
   // A saved run receives a header immediately; it does not need a later full reparse.
   val isolated=object:ContextWrapper(ctx){override fun getApplicationContext():Context=this;override fun getFilesDir():File=files;override fun getCacheDir():File=cache}
   val repo=EvaluationRepository(isolated);val folder=repo.temporaryFolder("saved-new")
   val saveJson=JSONObject(detail.json.toString()).put("run_id","saved-new")
   val saved=runBlocking{repo.save(RunItem(folder,saveJson),"New result")}
   assertEquals("New result",saved.json.getString("display_name"))
   assertEquals("New result",cacheOnly.summaries().first{it.id=="saved-new"}.displayName)
   val out=File(ctx.getExternalFilesDir(null),"lazy_results_20261109").apply{mkdirs()}
   File(out,"catalog_fixture.json").writeText(JSONObject().put("fixture_results",15).put("predictions_per_result",2812).put("resource_samples_per_result",300).put("source_bytes",sourceBytes).put("header_cache_bytes",headers.listFiles().orEmpty().sumOf{it.length()}).put("cold_header_ms",coldMs).put("warm_header_ms",warmMs).put("cold_header_source_reads",15).put("warm_header_source_reads",0).put("detail_source_ids",JSONArray(listOf("run07"))).put("comparison_source_ids",JSONArray(listOf("run00","run07","run14"))).put("original_files_preserved_before_mutation",true).put("new_save_header_cached",true).put("stream_compatibility",true).put("physical_sensor",false).toString(2))
  }finally{check(base.canonicalPath.startsWith(ctx.cacheDir.canonicalPath+File.separator));base.deleteRecursively()}
 }
}
