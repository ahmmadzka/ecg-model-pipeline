package id.ac.ecg.mobileedge.test

import androidx.test.platform.app.InstrumentationRegistry
import id.ac.ecg.mobileedge.EcgApplication
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.stream.*
import id.ac.ecg.mobileedge.ui.ComparisonDialog
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class StreamFixtureAndLegacyTest {
 @Test fun streamResultRenderingFixture(){
  val inst=InstrumentationRegistry.getInstrumentation();val ctx=inst.targetContext
  val device=androidx.test.uiautomator.UiDevice.getInstance(inst)
  androidx.test.core.app.ActivityScenario.launch(id.ac.ecg.mobileedge.MainActivity::class.java).use{scenario->
   lateinit var vm:id.ac.ecg.mobileedge.ui.EvaluationViewModel
   scenario.onActivity{vm=androidx.lifecycle.ViewModelProvider(it)[id.ac.ecg.mobileedge.ui.EvaluationViewModel::class.java]}
   val deadline=android.os.SystemClock.elapsedRealtime()+30000
   while(vm.state.value.run==null&&android.os.SystemClock.elapsedRealtime()<deadline)android.os.SystemClock.sleep(100)
   val j=JSONObject(vm.state.value.run!!.json.toString()).put("mode","STREAM").put("model_id","SYNTHETIC UI FIXTURE — bukan sesi sensor").put("status","SYNTHETIC_UI_ONLY")
   j.put("stream",JSONObject().put("condition","Fixture tampilan, tidak disimpan ke riwayat").put("sample_count",1300).put("gaps",1).put("skipped_slots",2).put("distribution",JSONObject().put("Normal",1)))
   j.put("windows",org.json.JSONArray().put(JSONObject().put("window_id",1).put("slot",0).put("elapsed_ms",2000).put("pred_label","Normal").put("confidence",.8).put("wall_inference_ms",10)))
   scenario.onActivity{a->(a.supportFragmentManager.findFragmentById(id.ac.ecg.mobileedge.R.id.nav_host) as androidx.navigation.fragment.NavHostFragment).navController.navigate(id.ac.ecg.mobileedge.R.id.resultsFragment)}
   device.waitForIdle()
   scenario.onActivity{a->
    val host=a.supportFragmentManager.findFragmentById(id.ac.ecg.mobileedge.R.id.nav_host) as androidx.navigation.fragment.NavHostFragment
    val fragment=host.childFragmentManager.primaryNavigationFragment!!
    val method=fragment.javaClass.getDeclaredMethod("renderStream",JSONObject::class.java);method.isAccessible=true;method.invoke(fragment,j)
    assertEquals(android.view.View.GONE,a.findViewById<android.view.View>(id.ac.ecg.mobileedge.R.id.confusionCard).visibility)
    assertEquals(android.view.View.GONE,a.findViewById<android.view.View>(id.ac.ecg.mobileedge.R.id.classificationScores).visibility)
   }
   device.waitForIdle()
   val out=File(ctx.getExternalFilesDir(null),"session4_evidence").apply{mkdirs()}
   device.takeScreenshot(File(out,"stream_result_SYNTHETIC_UI_ONLY.png"))
   File(out,"stream_result_ui.json").writeText(JSONObject().put("passed",true).put("synthetic_not_physical",true).put("classification_metrics_hidden",true).put("saved_to_history",false).toString(2))
  }
 }
 @Test fun collectRunArtifacts(){
  val ctx=InstrumentationRegistry.getInstrumentation().targetContext
  val repo=(ctx.applicationContext as EcgApplication).repository
  val out=File(ctx.getExternalFilesDir(null),"session4_evidence")
  val runs=File(out,"runs").apply{mkdirs()}
  for(name in listOf("campaign.json","final_smoke.json")){
   val rows=org.json.JSONArray(File(out,name).readText())
   for(i in 0 until rows.length()){
    val id=rows.getJSONObject(i).getString("run_id")
    val run=repo.savedRun(id);File(runs,"$id.json").writeText(run.json.toString(2))
   }
  }
 }
 @Test fun androidParityAndLegacyReadability(){
  val inst=InstrumentationRegistry.getInstrumentation();val ctx=inst.targetContext
  val repo=(ctx.applicationContext as EcgApplication).repository
  fun buffer(name:String)=ByteBuffer.wrap(inst.context.assets.open("stream4/$name").use{it.readBytes()}).order(ByteOrder.LITTLE_ENDIAN)
  val raw=buffer("raw_f64.bin");val ref=buffer("expected_f32.bin");var delta=0.0
  repeat(20){val out=StreamPreprocessor().transform(DoubleArray(1300){raw.double});out.forEach{delta=maxOf(delta,kotlin.math.abs(it-ref.float).toDouble())}}
  assertTrue("Android preprocessing delta $delta",delta<=1e-5)
  val active=repo.modelItems().filter{it.variable}
  assertEquals(3,active.count{StreamProfile.rejection(it)==null})
  val modified=active.first{StreamProfile.rejection(it)==null}.let{ModelItem(it.id,it.folder,JSONObject(it.metadata.toString()))}
  modified.metadata.getJSONObject("preprocessing_required").put("statistics_sha256","0".repeat(64));assertNotNull(StreamProfile.rejection(modified))
  val legacy=repo.modelItems().first{!it.variable&&repo.datasetItems().any{d->!d.variable&&compatibility(it,d)==null}}
  val d=repo.datasetItems().first{!it.variable&&compatibility(legacy,it)==null}
  d.openReader().use{reader->TfliteSession(File(legacy.folder,"model.tflite"),legacy.metadata).use{s->
   s.verifyShapeAndType();val a=reader.sample(0);val first=s.invoke(a);s.invoke(reader.sample(minOf(1,d.count-1)))
   val again=s.invoke(a);assertArrayEquals(first,again,1e-6);assertEquals(1.0,first.sum(),.02)
  }}
  val existing=repo.runHistory().first().let{repo.savedRun(it.first)}
  val fake=JSONObject(existing.json.toString()).put("mode","STREAM").put("status","COMPLETED")
  fake.getJSONObject("measurement_details").put("measurement_protocol","stream_session_ui_v4")
  fake.put("stream",JSONObject().put("profile",StreamPreprocessor.PROFILE).put("condition","synthetic_identity_fixture").put("sensor_id","TEST").put("target_active_ms",300000))
  val a=RunItem(existing.folder,fake);val b=RunItem(existing.folder,JSONObject(fake.toString()))
  assertNull(ComparisonDialog.rejection(listOf(a,b)))
  b.json.getJSONObject("stream").put("condition","other");assertNotNull(ComparisonDialog.rejection(listOf(a,b)))
  assertNotNull(ComparisonDialog.rejection(listOf(a,existing)))
  val out=File(ctx.getExternalFilesDir(null),"session4_evidence").apply{mkdirs()}
  File(out,"stream_fixture_legacy.json").writeText(JSONObject().put("synthetic_not_physical_sensor",true).put("windows",20).put("android_preprocess_max_abs",delta)
   .put("legacy_model",legacy.id).put("legacy_dataset",d.id).put("reset_ABA",true).put("supported_stream_models",3).put("profile_hash_rejection",true).put("stream_comparison_identity",true).toString(2))
 }
}
