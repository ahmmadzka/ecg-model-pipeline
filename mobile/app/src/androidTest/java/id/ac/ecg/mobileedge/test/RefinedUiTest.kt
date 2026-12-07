package id.ac.ecg.mobileedge.test

import android.os.SystemClock
import android.view.*
import android.widget.*
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.*
import id.ac.ecg.mobileedge.*
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.ui.*
import org.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.security.MessageDigest

class RefinedUiTest {
 private val inst=InstrumentationRegistry.getInstrumentation();private val ctx get()=inst.targetContext
 private val device=UiDevice.getInstance(inst)
 private val out get()=File(ctx.getExternalFilesDir(null),"refined5_evidence").apply{mkdirs()}
 private fun hash(f:File)=MessageDigest.getInstance("SHA-256").let{d->f.inputStream().use{input->val b=ByteArray(65536);while(true){val n=input.read(b);if(n<0)break;d.update(b,0,n)}};d.digest().joinToString(""){"%02x".format(it)}}
 private fun await(timeout:Long=30000,condition:()->Boolean){val end=SystemClock.elapsedRealtime()+timeout;while(SystemClock.elapsedRealtime()<end){if(condition())return;SystemClock.sleep(100)};error("Timed out")}
 private fun views(v:View):List<View> = listOf(v)+(if(v is ViewGroup)(0 until v.childCount).flatMap{views(v.getChildAt(it))}else emptyList())
 private fun nav(s:ActivityScenario<MainActivity>,id:Int){s.onActivity{(it.supportFragmentManager.findFragmentById(R.id.nav_host)as NavHostFragment).navController.navigate(id)};device.waitForIdle()}
 private fun shot(name:String){device.takeScreenshot(File(out,"$name.png"))}
 @Test fun snapshotBefore(){
  val f=File(out,"before.json");check(!f.exists()){"Baseline already exists"};val j=JSONObject()
  for(kind in listOf("models","datasets","runs"))File(ctx.filesDir,kind).walkTopDown().filter{it.isFile}.forEach{j.put(it.relativeTo(ctx.filesDir).invariantSeparatorsPath,hash(it))}
  check(j.length()>0);f.writeText(j.toString(2))
 }
 private fun verifyBefore():Int {
  val j=JSONObject(File(out,"before.json").readText());j.keys().forEach{k->assertEquals(k,j.getString(k),hash(File(ctx.filesDir,k)))};return j.length()
 }
 @Test fun streamPreprocessingParity(){
  val raw=java.nio.ByteBuffer.wrap(inst.context.assets.open("stream4/raw_f64.bin").use{it.readBytes()}).order(java.nio.ByteOrder.LITTLE_ENDIAN)
  val ref=java.nio.ByteBuffer.wrap(inst.context.assets.open("stream4/expected_f32.bin").use{it.readBytes()}).order(java.nio.ByteOrder.LITTLE_ENDIAN)
  var delta=0.0
  repeat(20){val output=id.ac.ecg.mobileedge.stream.StreamPreprocessor().transform(DoubleArray(1300){raw.double});output.forEach{delta=maxOf(delta,kotlin.math.abs(it-ref.float).toDouble())}}
  assertTrue(delta<=1e-5);File(out,"stream_parity.json").writeText(JSONObject().put("synthetic_windows",20).put("max_abs_delta",delta).put("physical_sensor",false).toString(2))
 }
 @Test fun finalPolishSmoke(){
  val repo=(ctx.applicationContext as EcgApplication).repository;val beforeIds=repo.runHistory().map{it.first}.toSet()
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel;scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]};await{vm.state.value.hardware!=null}
   scenario.onActivity{vm.chooseMode(ProcessingMode.BATCH);vm.chooseModel("record3_resnet18_1d_seed42");vm.chooseDataset("record3_benchmark200");vm.configure(4,"cpu")}
   nav(scenario,R.id.evaluateFragment);scenario.onActivity{it.findViewById<View>(R.id.start).performClick()}
   await(90000){!vm.state.value.busy&&vm.state.value.temporary!=null};val result=vm.state.value.temporary!!
   val rows=result.json.getJSONObject("classification").getJSONArray("predictions")
   val reference=JSONObject(inst.context.assets.open("record3/resnet18_1d_source_reference.json").bufferedReader().readText()).getJSONArray("predictions")
   val expected=(0 until reference.length()).map{reference.getJSONObject(it)}.associateBy{it.getString("record_id")}
   assertEquals(200,rows.length());for(i in 0 until rows.length())assertEquals(expected.getValue(rows.getJSONObject(i).getString("record_id")).getString("pred_label"),rows.getJSONObject(i).getString("pred_label"))
   File(out,"runs/${result.id}.json").apply{parentFile!!.mkdirs();writeText(result.json.toString(2))}
   File(out,"final_smoke.json").writeText(JSONArray().put(JSONObject().put("run_id",result.id).put("records",200).put("argmax_flips",0).put("saved_to_history",false)).toString(2))
   scenario.onActivity{a->views(a.window.decorView).filterIsInstance<ScrollView>().first{it.isShown}.fullScroll(View.FOCUS_DOWN)};SystemClock.sleep(400);shot("process_metrics_final")
   scenario.onActivity{a->views(a.window.decorView).filterIsInstance<android.widget.Button>().first{it.text.toString()=="Simpan Hasil"}.performClick()}
   assertTrue(device.wait(Until.hasObject(By.desc("Nama hasil")),10000));SystemClock.sleep(400);shot("save_name_final")
   device.wait(Until.findObject(By.text("Batal")),10000)!!.click()
   scenario.onActivity{a->views(a.window.decorView).filterIsInstance<android.widget.Button>().first{it.text.toString()=="Buang hasil"}.performClick()}
   assertTrue(device.wait(Until.hasObject(By.text("Buang hasil ini?")),10000));SystemClock.sleep(300);shot("confirmation_final");device.wait(Until.findObject(By.text("Ya")),10000)!!.click()
   await{vm.state.value.temporary==null&&!vm.state.value.busy};assertEquals(beforeIds,repo.runHistory().map{it.first}.toSet())
   val campaign=JSONArray(File(out,"campaign.json").readText());val selected=(0 until campaign.length()).map{repo.savedRun(campaign.getJSONObject(it).getString("run_id"))}
   nav(scenario,R.id.comparisonFragment);await{var n=0;scenario.onActivity{a->n=views(a.window.decorView).filterIsInstance<CheckBox>().size};n>=selected.size}
   fun select(runs:List<RunItem>){scenario.onActivity{a->val boxes=views(a.window.decorView).filterIsInstance<CheckBox>();runs.forEach{r->boxes.first{it.text.toString()==r.json.getString("display_name")}.isChecked=true};views(a.window.decorView).filterIsInstance<android.widget.Button>().first{it.text.toString()=="Bandingkan"}.performClick()};assertTrue(device.wait(Until.hasObject(By.text("Klasifikasi")),10000));SystemClock.sleep(300)}
   select(selected.take(2));shot("comparison_two_final")
   device.findObject(By.text("Pilih hasil lain"))!!.click();SystemClock.sleep(200);select(selected);shot("comparison_three_final")
   scenario.onActivity{vm.openSaved(selected.first().id)};await{vm.state.value.run?.id==selected.first().id};nav(scenario,R.id.resultsFragment);SystemClock.sleep(500);shot("result_detail_final")
   scenario.onActivity{a->val card=a.findViewById<View>(R.id.confusionCard);views(a.window.decorView).filterIsInstance<androidx.core.widget.NestedScrollView>().first{it.isShown}.scrollTo(0,card.top-a.resources.displayMetrics.density.toInt()*12)};SystemClock.sleep(300);shot("confusion_final")
   scenario.onActivity{a->val grid=a.findViewById<View>(R.id.performanceGrid);val card=(grid.parent as View).parent as View;views(a.window.decorView).filterIsInstance<androidx.core.widget.NestedScrollView>().first{it.isShown}.scrollTo(0,card.top)};SystemClock.sleep(300);shot("performance_final")
   nav(scenario,R.id.streamFragment);SystemClock.sleep(400);shot("stream_configuration_final")
   scenario.onActivity{it.findViewById<View>(R.id.pairPolar).performClick()};assertTrue(device.wait(Until.hasObject(By.text("Scan ulang")),10000));SystemClock.sleep(400);shot("pairing_final");device.findObject(By.text("Selesai"))!!.click()
  }
  File(out,"final_polish.json").writeText(JSONObject().put("preserved_files",verifyBefore()).put("final_candidate_records",200).put("argmax_flips",0).put("comparison_two",true).put("comparison_three",true).put("temporary_result_discarded",true).put("new_saved_results",0).toString(2))
 }
 @Test fun refinedFlows(){
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  val repo=(ctx.applicationContext as EcgApplication).repository
  val beforeIds=repo.runHistory().map{it.first}.toSet();val expectedDefault=repo.nextResultName();val created=mutableListOf<RunItem>();val campaign=JSONArray()
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel;scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
   await{vm.state.value.hardware!=null&&vm.state.value.models.size>=3}
   shot("mode")
   for((index,family)in listOf("resnet18_1d","mobilenetv2_1d","lstm_2x64").withIndex()){
    scenario.onActivity{vm.chooseMode(ProcessingMode.BATCH);vm.chooseModel("record3_${family}_seed42");vm.chooseDataset("record3_benchmark200");vm.configure(4,"cpu")}
    nav(scenario,R.id.evaluateFragment)
    scenario.onActivity{a->assertEquals(a.getColor(R.color.batch),(a.findViewById<com.google.android.material.button.MaterialButton>(R.id.start)).backgroundTintList!!.defaultColor);assertEquals(View.VISIBLE,a.findViewById<View>(R.id.datasetBlock).visibility)}
    if(index==0)shot("batch_configuration")
    scenario.onActivity{it.findViewById<View>(R.id.start).performClick()}
    await{vm.controller.active};await(60000){vm.state.value.observedProcessed>0||!vm.state.value.busy};shot("${family}_live")
    if(index==0){scenario.recreate();scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]};assertTrue(vm.controller.unresolved)}
    await(240000){!vm.state.value.busy}
    val temporary=vm.state.value.temporary?:error(vm.state.value.status)
    assertEquals("COMPLETED",temporary.json.getString("status"));assertEquals(beforeIds.size+created.size,repo.runHistory().size)
    val rows=temporary.json.getJSONObject("classification").getJSONArray("predictions")
    val reference=JSONObject(inst.context.assets.open("record3/${family}_source_reference.json").bufferedReader().readText()).getJSONArray("predictions")
    val referenceById=(0 until reference.length()).map{reference.getJSONObject(it)}.associateBy{it.getString("record_id")}
    var flips=0;var delta=0.0
    for(i in 0 until rows.length()){
     val actual=rows.getJSONObject(i);val expected=referenceById.getValue(actual.getString("record_id"));assertEquals(expected.getString("true_label"),actual.getString("true_label"))
     if(actual.getString("pred_label")!=expected.getString("pred_label"))flips++
     val ap=actual.getJSONArray("probabilities");val ep=expected.getJSONArray("probabilities")
     for(k in 0 until ap.length())delta=maxOf(delta,kotlin.math.abs(ap.getDouble(k)-ep.getDouble(k)))
    }
    assertEquals(200,rows.length());assertEquals(0,flips)
    scenario.onActivity{a->val texts=views(a.window.decorView).filterIsInstance<TextView>().map{it.text.toString()};assertFalse(texts.any{it in listOf("Reset grafik","Pilih rekaman","Perbesar layar")})}
    if(index==0){
     scenario.onActivity{a->views(a.window.decorView).filterIsInstance<android.widget.Button>().first{it.contentDescription=="Rekaman sebelumnya"}.performClick()}
     await{vm.state.value.wave?.index==198}
     val dataset=vm.state.value.dataset!!;assertArrayEquals(dataset.openReader().use{it.sample(198)},vm.state.value.wave!!.values,0f)
     assertEquals(rows.getJSONObject(198).getString("pred_label"),vm.state.value.wave!!.predicted)
     shot("batch_completed")
    }
    scenario.onActivity{a->views(a.window.decorView).filterIsInstance<android.widget.Button>().first{it.text.toString()=="Simpan Hasil"}.performClick()}
    assertTrue(device.wait(Until.hasObject(By.text("Simpan hasil")),10000))
    val name=if(index==0)expectedDefault else if(index==1)"Uji UI · MobileNetV2" else "Uji UI · LSTM"
    if(index!=0)device.wait(Until.findObject(By.desc("Nama hasil")),10000)!!.text=name
    if(index==0)shot("save_name_dialog")
    device.wait(Until.findObject(By.text("Simpan")),10000)!!.click()
    await{vm.state.value.temporary==null&&!vm.state.value.busy};val saved=vm.state.value.run!!;created.add(saved)
    assertEquals(name,saved.json.getString("display_name"));assertEquals(name,JSONObject(File(saved.folder,"run_result.json").readText()).getString("display_name"))
    campaign.put(JSONObject().put("model",family).put("run_id",saved.id).put("display_name",name).put("records",rows.length()).put("argmax_flips",flips).put("max_abs_delta",delta))
   }
   nav(scenario,R.id.historyFragment);assertTrue(device.wait(Until.hasObject(By.text(expectedDefault)),10000));shot("history_named")
   nav(scenario,R.id.comparisonFragment)
   await{var count=0;scenario.onActivity{a->count=views(a.window.decorView).filterIsInstance<CheckBox>().size};count>=created.size}
   scenario.onActivity{a->val checkboxes=views(a.window.decorView).filterIsInstance<CheckBox>();created.forEach{run->checkboxes.first{it.text.toString()==run.json.getString("display_name")}.isChecked=true};views(a.window.decorView).filterIsInstance<android.widget.Button>().first{it.text.toString()=="Bandingkan"}.performClick()}
   assertTrue(device.wait(Until.hasObject(By.text("Klasifikasi")),10000));shot("comparison_three")
   scenario.onActivity{a->assertFalse(views(a.window.decorView).filterIsInstance<HorizontalScrollView>().any{it.isShown});assertFalse(views(a.window.decorView).filterIsInstance<TextView>().any{it.isShown&&it.text.contains("SHA256")})}
   scenario.recreate();scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]};assertTrue(device.wait(Until.hasObject(By.text("Klasifikasi")),10000))
   scenario.onActivity{vm.openSaved(created.first().id)};await{vm.state.value.run?.id==created.first().id};nav(scenario,R.id.resultsFragment)
   assertTrue(device.wait(Until.hasObject(By.text("Klasifikasi")),10000));shot("result_detail")
   scenario.onActivity{a->assertEquals(View.GONE,a.findViewById<View>(R.id.performanceDetails).visibility);assertTrue(a.findViewById<TableLayout>(R.id.perClassTable).width<=a.window.decorView.width);a.findViewById<View>(R.id.togglePerformance).performClick();assertEquals(View.VISIBLE,a.findViewById<View>(R.id.performanceDetails).visibility)}
   // Legacy JSON remains readable with a fallback title; neither field nor UUID is rewritten.
   beforeIds.firstOrNull()?.let{id->scenario.onActivity{vm.openSaved(id)};await{vm.state.value.run?.id==id};nav(scenario,R.id.resultsFragment);assertTrue(device.wait(Until.hasObject(By.text("Klasifikasi")),10000))}
   nav(scenario,R.id.streamFragment)
   scenario.onActivity{a->assertEquals(View.GONE,a.findViewById<View>(R.id.datasetBlock).visibility);assertEquals(View.VISIBLE,a.findViewById<View>(R.id.streamBlock).visibility);assertFalse(a.findViewById<View>(R.id.start).isEnabled);assertEquals(a.getColor(R.color.stream),a.findViewById<com.google.android.material.button.MaterialButton>(R.id.start).backgroundTintList!!.defaultColor)}
   shot("stream_configuration")
   scenario.onActivity{it.findViewById<View>(R.id.pairPolar).performClick()}
   assertTrue(device.wait(Until.hasObject(By.text("Scan ulang")),10000));shot("polar_pairing")
   device.wait(Until.findObject(By.text("Selesai")),10000)!!.click()
   assertFalse(vm.controller.active)
  }
  val preserved=verifyBefore()
  created.forEach{run->val target=File(out,"runs/${run.id}.json");target.parentFile!!.mkdirs();target.writeText(run.json.toString(2))}
  File(out,"campaign.json").writeText(campaign.toString(2))
  File(out,"verification.json").writeText(JSONObject().put("preserved_files",preserved).put("preserved_old_results",beforeIds.size).put("named_save_default",expectedDefault).put("named_save_custom",true).put("wave_record_labels_and_previous",true).put("comparison_three_without_horizontal_scroll",true).put("comparison_rotation",true).put("shared_configuration",true).put("pairing_dialog_only_not_physical_session",true).put("created_ui_test_results",created.size).toString(2))
 }
}
