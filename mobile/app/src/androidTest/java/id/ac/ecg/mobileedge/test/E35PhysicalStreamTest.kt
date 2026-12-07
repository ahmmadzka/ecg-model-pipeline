package id.ac.ecg.mobileedge.test

import android.content.Intent
import android.content.IntentFilter
import android.os.SystemClock
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.UiDevice
import id.ac.ecg.mobileedge.*
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.stream.*
import id.ac.ecg.mobileedge.ui.EvaluationViewModel
import id.ac.ecg.mobileedge.ui.ProcessingMode
import org.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Physical sessions require an explicit opt-in; fixture checks never start Bluetooth. */
class E35PhysicalStreamTest {
 private val inst get()=InstrumentationRegistry.getInstrumentation()
 private val ctx get()=inst.targetContext
 private val out get()=File(ctx.getExternalFilesDir(null),"e35_physical_20261109").apply{mkdirs()}
 private val ids=listOf("d23_e35_resnet18_1d_s20261215","d23_e35_mobilenetv2_1d_s20261215","d23_e35_lstm_2x64_s20261215")
 private fun await(ms:Long=30000,condition:()->Boolean){val end=SystemClock.elapsedRealtime()+ms;while(SystemClock.elapsedRealtime()<end){if(condition())return;SystemClock.sleep(100)};error("Wait timed out; see progress.json")}
 private fun snapshot()=JSONObject().apply{
  for(kind in listOf("models","datasets","runs"))File(ctx.filesDir,kind).walkTopDown().filter{it.isFile}.forEach{f->
   val digest=java.security.MessageDigest.getInstance("SHA-256")
   f.inputStream().use{input->val bytes=ByteArray(65536);while(true){val n=input.read(bytes);if(n<0)break;digest.update(bytes,0,n)}}
   put(f.relativeTo(ctx.filesDir).invariantSeparatorsPath,digest.digest().joinToString(""){"%02x".format(it)})
  }
 }
 @Test fun snapshotBeforeUpdate(){val file=File(out,"before.json");check(!file.exists()){"Baseline already exists"};file.writeText(snapshot().toString(2))}
 private fun checkPreserved(){val before=JSONObject(File(out,"before.json").readText());val after=snapshot();before.keys().forEach{assertEquals(it,before.getString(it),after.optString(it))};File(out,"preserved.json").writeText(JSONObject().put("old_files",before.length()).put("current_files",after.length()).put("exact_hashes_preserved",true).toString(2))}
 @Test fun verifyUpdateAndProfiles(){
  checkPreserved()
  val repo=(ctx.applicationContext as EcgApplication).repository
  val raw=ByteBuffer.wrap(inst.context.assets.open("stream4/raw_f64.bin").use{it.readBytes()}).order(ByteOrder.LITTLE_ENDIAN)
  val ref=ByteBuffer.wrap(inst.context.assets.open("stream4/expected_f32.bin").use{it.readBytes()}).order(ByteOrder.LITTLE_ENDIAN)
  var legacyDelta=0.0;var e35Delta=0.0
  repeat(20){
   val x=DoubleArray(1300){raw.double};val legacy=StreamPreprocessor().transform(x)
   val e35=StreamPreprocessor(StreamPreprocessor.E35_MEAN,StreamPreprocessor.E35_SD,StreamPreprocessor.E35_PROFILE).transform(x)
   repeat(1000){i->val old=ref.float;legacyDelta=maxOf(legacyDelta,kotlin.math.abs(legacy[i]-old).toDouble())
    val expected=(old*StreamPreprocessor.SD+StreamPreprocessor.MEAN-StreamPreprocessor.E35_MEAN)/StreamPreprocessor.E35_SD
    e35Delta=maxOf(e35Delta,kotlin.math.abs(e35[i]-expected))}
  }
  assertTrue(legacyDelta<=1e-5);assertTrue(e35Delta<=1e-5)
  val checked=JSONArray()
  for(id in ids){
   val model=repo.modelItems().first{it.id==id};assertNull(StreamProfile.rejection(model))
   assertEquals(StreamPreprocessor.E35_PROFILE,StreamProfile.preprocessor(model).profile)
   assertEquals(model.metadata.getString("sha256"),sha256(File(model.folder,"model.tflite")))
   val modified=ModelItem(id,model.folder,JSONObject(model.metadata.toString()))
   modified.metadata.getJSONObject("preprocessing_required").put("statistics_sha256","0".repeat(64));assertNotNull(StreamProfile.rejection(modified))
   TfliteSession(File(model.folder,"model.tflite"),model.metadata,4,"cpu").use{s->s.verifyShapeAndType()
    val a=FloatArray(1000){kotlin.math.sin(it*.035).toFloat()};val p=s.invoke(a);s.invoke(FloatArray(1000){.1f});assertArrayEquals(p,s.invoke(a),1e-6)
   };checked.put(id)
  }
  File(out,"acceptance.json").writeText(JSONObject().put("synthetic_not_physical",true).put("passed",true).put("legacy_max_abs",legacyDelta).put("e35_reference_max_abs",e35Delta).put("reset_ABA",true).put("models",checked).toString(2))
 }
 @Test fun physicalSessions(){
  org.junit.Assume.assumeTrue("Requires an explicitly authorized worn physical sensor",InstrumentationRegistry.getArguments().getString("physicalH10")=="true")
  check(File(out,"acceptance.json").exists())
  check(!File(out,"completed.json").exists()){"Physical campaign already completed; do not duplicate"}
  val device=UiDevice.getInstance(inst);device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  val summaries=JSONArray();val progress=File(out,"progress.json")
  fun battery()=ctx.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))?.let{JSONObject().put("level",it.getIntExtra("level",-1)).put("temperature_tenths_C",it.getIntExtra("temperature",-1)).put("plugged",it.getIntExtra("plugged",0))} ?: JSONObject()
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel;scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
   await{vm.state.value.hardware!=null&&vm.state.value.models.size>=ids.size}
   scenario.onActivity{vm.chooseMode(ProcessingMode.STREAM);vm.scanPolar()}
   await(20000){vm.state.value.sensors.isNotEmpty()}
   SystemClock.sleep(2000)
   val observed=vm.state.value.sensors
   val specified=InstrumentationRegistry.getArguments().getString("sensorId")
   val sensor=if(specified!=null)observed.first{it.first==specified}.first else observed.single().first
   File(out,"sensor_scan.json").writeText(JSONObject().put("physical",true).put("selected",sensor).put("observed",JSONArray(observed.map{JSONObject().put("id",it.first).put("name",it.second)})).toString(2))
   scenario.onActivity{vm.connectPolar(sensor)}
   await(45000){vm.state.value.sensorReady}
   scenario.onActivity{(it.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(R.id.streamFragment)}
   for(id in ids){
    val before=battery();check(before.optInt("temperature_tenths_C",0)<400){"Phone battery temperature >=40 C; stop before next admission"}
    check(!File(out,id).exists()){"Existing physical output for $id; inspect before any retry"}
    scenario.onActivity{vm.chooseModel(id);vm.configure(4,"cpu");vm.streamCondition="Duduk"}
    assertEquals(id,vm.state.value.modelId);assertNull(StreamProfile.rejection(vm.state.value.model))
    progress.writeText(JSONObject().put("model",id).put("phase","STARTING").put("completed",summaries.length()).toString(2))
    scenario.onActivity{vm.startStream("Duduk")}
    await(5000){vm.state.value.busy}
    val start=SystemClock.elapsedRealtime();var shot=false
    while(vm.state.value.busy&&SystemClock.elapsedRealtime()-start<370000){
     val s=vm.state.value
     progress.writeText(JSONObject().put("model",id).put("phase",s.phase.name).put("active_ms",s.elapsedMs).put("windows",s.done).put("samples",s.streamSnapshot?.samples ?: 0).put("sensor_status",s.sensorStatus).put("completed",summaries.length()).put("battery",battery()).toString(2))
     if(!shot&&s.phase==SessionPhase.RUNNING&&s.done>=3){device.takeScreenshot(File(out,"${id}_active.png"));shot=true}
     SystemClock.sleep(5000)
    }
    if(vm.state.value.busy)scenario.onActivity{vm.stop("Physical campaign timeout; retain partial data")}
    await{!vm.state.value.busy}
    val run=vm.state.value.temporary ?: error("No result: ${vm.state.value.error}")
    run.folder.copyRecursively(File(out,id),overwrite=false)
    scenario.onActivity{vm.saveResult("H10 duduk · ${id.removePrefix("d23_e35_")}") {}}
    await{vm.controller.phase==SessionPhase.SAVED&&vm.state.value.run?.id==run.id}
    val summary=JSONObject().put("model_id",id).put("run_id",run.id).put("status",run.json.getString("status")).put("before_battery",before).put("after_battery",battery()).put("performance",run.json.getJSONObject("performance")).put("stream",run.json.getJSONObject("stream"))
    summaries.put(summary);File(out,"sessions.json").writeText(summaries.toString(2))
    assertEquals(run.json.optString("stop_reason"),"COMPLETED",run.json.getString("status"))
    assertEquals(StreamPreprocessor.E35_PROFILE,run.json.getJSONObject("stream").getString("profile"))
    assertEquals(1300,run.json.getJSONObject("stream").getInt("context_samples"))
    assertTrue(run.json.getJSONObject("performance").getLong("active_duration_ms")>=300000)
    SystemClock.sleep(3000)
   }
   checkPreserved();File(out,"completed.json").writeText(JSONObject().put("physical_sensor",true).put("sessions",summaries.length()).put("seed",20261215).put("condition","Duduk tenang").put("ground_truth",JSONObject.NULL).put("order",JSONArray(ids)).toString(2))
  }
 }
}
