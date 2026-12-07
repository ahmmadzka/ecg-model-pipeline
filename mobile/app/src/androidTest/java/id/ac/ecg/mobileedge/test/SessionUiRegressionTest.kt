package id.ac.ecg.mobileedge.test

import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.*
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import id.ac.ecg.mobileedge.*
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.ui.*
import id.ac.ecg.mobileedge.data.*
import android.os.SystemClock
import org.json.*
import org.junit.Test
import org.junit.Assert.*
import java.io.File

class SessionUiRegressionTest {
 private val inst=InstrumentationRegistry.getInstrumentation()
 private val device=UiDevice.getInstance(inst)
 private val ctx get()=inst.targetContext
 private val evidence get()=File(ctx.getExternalFilesDir(null),"session4_evidence").apply{mkdirs()}
 private fun await(timeout:Long=30000,ready:()->Boolean){val end=SystemClock.elapsedRealtime()+timeout;while(SystemClock.elapsedRealtime()<end){if(ready())return;SystemClock.sleep(100)};error("Timeout")}
 private fun click(text:String){(device.wait(Until.findObject(By.text(text)),20000)?:error("Missing $text")).click();device.waitForIdle()}
 private fun nav(scenario:ActivityScenario<MainActivity>,id:Int){scenario.onActivity{(it.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(id)}}
 private fun top(scenario:ActivityScenario<MainActivity>,id:Int){scenario.onActivity{it.findViewById<com.google.android.material.bottomnavigation.BottomNavigationView>(R.id.bottomNav).selectedItemId=id}}
 private fun selectFixture(name:String){
  device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),15000)
  val roots=By.res("com.google.android.documentsui","roots_list")
  if(!device.hasObject(roots))(device.findObject(By.desc("Show roots"))?:device.findObject(By.desc("Tampilkan root"))?:device.findObject(By.res("android","home")))!!.click()
  device.wait(Until.hasObject(roots),10000)
  UiScrollable(UiSelector().resourceId("com.google.android.documentsui:id/roots_list")).scrollTextIntoView("ECG Full Record Tests")
  device.findObjects(By.text("ECG Full Record Tests")).last().click();device.waitForIdle()
  if(!device.hasObject(By.text(name)))UiScrollable(UiSelector().resourceId("com.google.android.documentsui:id/dir_list")).setAsVerticalList().scrollTextIntoView(name)
  click(name)
 }
 @Test fun catalogueAndSavedResults(){
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel;scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
   await{vm.state.value.hardware!=null&&vm.state.value.datasets.isNotEmpty()}
   top(scenario,R.id.modelsFragment)
   val n=vm.state.value.models.size
   scenario.onActivity{it.findViewById<android.view.View>(R.id.upload).performClick()};device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),10000);device.pressBack()
   await{!vm.state.value.busy};assertEquals(n,vm.state.value.models.size)
   scenario.onActivity{it.findViewById<android.view.View>(R.id.upload).performClick()};selectFixture("resnet18_1d.zip");await(120000){!vm.state.value.busy&&vm.state.value.status.contains("diterima:")};assertEquals(n,vm.state.value.models.size)
   top(scenario,R.id.datasetsFragment)
   scenario.onActivity{it.findViewById<android.view.View>(R.id.upload).performClick()};selectFixture("benchmark200.zip");await(120000){!vm.state.value.busy&&vm.state.value.status.contains("Dataset diterima:")}
   for(name in listOf("negative_offset.zip","negative_duplicate.zip","negative_truncated.zip","negative_nonfinite.zip","negative_label.zip")){
    scenario.onActivity{it.findViewById<android.view.View>(R.id.upload).performClick()};selectFixture(name)
    assertTrue(device.wait(Until.hasObject(By.text("Paket ditolak")),30000));click("OK")
   }
   val repo=(ctx.applicationContext as EcgApplication).repository
   val run=repo.runHistory().asSequence().map{repo.savedRun(it.first)}.first{it.json.optString("dataset_id")=="record3_external_target"}
   val prediction=run.json.getJSONObject("classification").getJSONArray("predictions").getJSONObject(0)
   var loaded=false;var wave:WaveRecord?=null;var message:String?=null
   scenario.onActivity{vm.savedWave(run,prediction.getString("record_id")){w,m->wave=w;message=m;loaded=true}}
   await{loaded};assertNotNull(message,wave)
   val dataset=repo.datasetItems().first{it.id==run.json.getString("dataset_id")}
   assertArrayEquals(dataset.openReader().use{it.sample(0)},wave!!.values,0f)
   val hidden=File(ctx.cacheDir,"missing_graph_source_test")
   assertFalse(hidden.exists());assertTrue(dataset.folder.renameTo(hidden))
   try{loaded=false;scenario.onActivity{vm.savedWave(run,prediction.getString("record_id")){w,m->wave=w;message=m;loaded=true}};await{loaded};assertNull(wave);assertTrue(message!!.contains("tidak tersedia"))}
   finally{assertTrue(hidden.renameTo(dataset.folder))}
   val m=repo.modelItems().first{it.id==run.json.getString("model_id")}
   val wrongShape=ModelItem(m.id,m.folder,JSONObject(m.metadata.toString()).put("input_shape",JSONArray(listOf(1,-1,2))))
   assertNotNull(compatibility(wrongShape,dataset))
   val wrongClasses=ModelItem(m.id,m.folder,JSONObject(m.metadata.toString()).put("class_labels_ordered",JSONArray(m.classes.reversed())))
   assertNotNull(compatibility(wrongClasses,dataset))
   val another=RunItem(run.folder,JSONObject(run.json.toString()))
   assertNull(ComparisonDialog.rejection(listOf(run,another)))
   another.json.getJSONObject("config").put("threads",999)
   assertTrue(ComparisonDialog.rejection(listOf(run,another))!!.contains("thread"))
   nav(scenario,R.id.comparisonFragment)
   assertTrue(device.wait(Until.hasObject(By.textContains("record3_external_target")),20000))
   device.waitForIdle()
   scenario.onActivity{activity->
    fun views(v:android.view.View):List<android.view.View> = listOf(v)+(if(v is android.view.ViewGroup)(0 until v.childCount).flatMap{views(v.getChildAt(it))}else emptyList())
    val campaign=JSONArray(File(evidence,"campaign.json").readText())
    val ids=(0 until campaign.length()).map{campaign.getJSONObject(it)}.filter{it.getString("dataset")=="external_target"}.map{it.getString("run_id")}
    val titles=ids.map{repo.savedRun(it).json.getString("started_at")}
    val boxes=views(activity.window.decorView).filterIsInstance<android.widget.CheckBox>().filter{box->titles.any{box.text.startsWith(it)}}
    assertTrue(boxes.size>=3);boxes.take(3).forEach{it.isChecked=true}
    views(activity.window.decorView).filterIsInstance<android.widget.Button>().first{it.text.toString()=="Bandingkan"}.performClick()
   }
   device.waitForIdle();assertTrue("Comparison table not visible",device.wait(Until.hasObject(By.text("Accuracy")),10000));device.takeScreenshot(File(evidence,"comparison_three.png"))
   scenario.onActivity{vm.openSaved(run.id)};await{vm.state.value.run?.id==run.id};nav(scenario,R.id.resultsFragment)
   await{vm.state.value.run?.id==run.id}
   device.waitForIdle()
   scenario.onActivity{activity->
    val list=activity.findViewById<androidx.recyclerview.widget.RecyclerView>(R.id.predictions)
    assertNotNull(list.findViewHolderForAdapterPosition(0));list.findViewHolderForAdapterPosition(0)!!.itemView.performClick()
   }
   assertTrue(device.wait(Until.hasObject(By.descContains("amplitudo ternormalisasi")),10000))
   val graph=UiObject(UiSelector().descriptionContains("amplitudo ternormalisasi"))
   assertTrue(graph.pinchOut(60,20));graph.swipeLeft(20)
   (device.findObject(By.text("RESET GRAFIK"))?:device.findObject(By.text("Reset grafik")))!!.click()
   device.takeScreenshot(File(evidence,"saved_wave_blur.png"))
   (device.findObject(By.text("PERBESAR LAYAR"))?:device.findObject(By.text("Perbesar layar")))!!.click()
   await{try{device.findObject(By.descContains("amplitudo ternormalisasi"))?.visibleBounds?.height()?.let{it>device.displayHeight/2}==true}catch(e:StaleObjectException){false}}
   device.waitForIdle();device.takeScreenshot(File(evidence,"expanded_wave.png"))
   device.pressBack();device.pressBack()
   check(run.id.matches(Regex("[0-9a-f-]{36}")))
   listOf("${run.id}_run_result.json","${run.id}_predictions.csv","${run.id}_archive.zip").forEach{
    device.executeShellCommand("rm -f /sdcard/Android/data/id.ac.ecg.mobileedge.test/files/record3_saf/$it")
   }
   val events=File(ctx.filesDir,"export_events.jsonl")
   val exportsBefore=if(events.exists())events.readLines().map{JSONObject(it)}.count{it.optString("run_id")==run.id}else 0
   scenario.onActivity{it.findViewById<android.view.View>(R.id.export).performClick()}
   repeat(2){
    assertTrue(device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),15000))
    if(!device.hasObject(By.text("ECG Full Record Tests")))(device.findObject(By.desc("Show roots"))?:device.findObject(By.desc("Tampilkan root"))?:device.findObject(By.res("android","home")))?.click()
    device.wait(Until.findObject(By.text("ECG Full Record Tests")),10000)?.click()
    val save=device.wait(Until.findObject(By.res("com.google.android.documentsui","action_menu_save")),10000)?:device.findObject(By.text("SIMPAN"))?:device.findObject(By.text("SAVE"))?:error("Save unavailable")
    save.click();device.waitForIdle()
   }
   await{events.readLines().map{JSONObject(it)}.count{it.optString("run_id")==run.id}>=exportsBefore+2}
   val exports=events.readLines().map{JSONObject(it)}.filter{it.optString("run_id")==run.id}.takeLast(2)
   exports.forEach{e->assertArrayEquals(File(run.folder,e.getString("file")).readBytes(),ctx.contentResolver.openInputStream(android.net.Uri.parse(e.getString("uri")))!!.use{it.readBytes()})}
   scenario.onActivity{activity->
    fun buttons(v:android.view.View):List<android.widget.Button> = (if(v is android.widget.Button)listOf(v)else emptyList())+(if(v is android.view.ViewGroup)(0 until v.childCount).flatMap{buttons(v.getChildAt(it))}else emptyList())
    buttons(activity.window.decorView).first{it.text.toString()=="Ekspor arsip lengkap ZIP"}.performClick()
   }
   assertTrue(device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),15000))
   if(!device.hasObject(By.text("ECG Full Record Tests")))(device.findObject(By.desc("Show roots"))?:device.findObject(By.desc("Tampilkan root"))?:device.findObject(By.res("android","home")))?.click()
   device.wait(Until.findObject(By.text("ECG Full Record Tests")),10000)?.click()
   (device.wait(Until.findObject(By.res("com.google.android.documentsui","action_menu_save")),10000)?:device.findObject(By.text("SIMPAN"))?:device.findObject(By.text("SAVE"))?:error("ZIP save unavailable")).click()
   await{!vm.state.value.busy&&vm.state.value.status=="Arsip hasil berhasil diekspor"}
   val archiveUri=android.provider.DocumentsContract.buildDocumentUri("id.ac.ecg.mobileedge.test.record3files","${run.id}_archive.zip")
   var entries=0
   java.util.zip.ZipInputStream(ctx.contentResolver.openInputStream(archiveUri)).use{zip->while(true){val entry=zip.nextEntry ?: break;assertArrayEquals(File(run.folder,entry.name).readBytes(),zip.readBytes());entries++}}
   assertEquals(2,entries)
   File(evidence,"features.json").writeText(JSONObject().put("cancel_picker",true).put("valid_imports",2).put("negative_packages",5).put("tensor_class_mismatch_rejected",true).put("waveform_source_exact",true).put("missing_dataset_handled",true).put("wave_zoom_pan_expanded",true).put("comparison_three_ui",true).put("comparison_compatible",true).put("comparison_mismatch_rejected",true).put("export_archive_entries",entries).put("export_byte_identical",exports.size).toString(2))
  }
 }
 @Test fun batchCampaign(){
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  val report=JSONArray()
  val smoke=InstrumentationRegistry.getArguments().getString("smokeOnly")=="true"
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel;scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
   await{vm.state.value.hardware!=null&&vm.state.value.datasets.any{it.id=="record3_external_target"}}
   val repo=(ctx.applicationContext as EcgApplication).repository
   val families=listOf("resnet18_1d","mobilenetv2_1d","lstm_2x64")
   for(family in families)for(dataset in if(smoke)listOf("benchmark200") else listOf("benchmark200","source_validation","external_target")){
    val modelId="record3_${family}_seed42";val datasetId="record3_$dataset"
    val baseline=if(dataset=="benchmark200")null else repo.runHistory().asSequence().map{repo.savedRun(it.first)}.firstOrNull{it.json.optString("model_id")==modelId&&it.json.optString("dataset_id")==datasetId&&it.json.optJSONObject("measurement_details")?.optString("measurement_protocol")=="record_variable_v2"}
    val before=repo.runHistory().size
    scenario.onActivity{vm.chooseMode(ProcessingMode.BATCH);vm.chooseModel(modelId);vm.chooseDataset(datasetId);vm.configure(4,"cpu")}
    nav(scenario,R.id.evaluateFragment)
    scenario.onActivity{activity->check(activity.findViewById<android.view.View>(R.id.start).isEnabled);activity.findViewById<android.view.View>(R.id.start).performClick()}
    await{vm.controller.active}
    if(dataset=="benchmark200"){
     top(scenario,R.id.modelsFragment);SystemClock.sleep(500);assertTrue(vm.controller.unresolved);assertTrue(device.wait(Until.hasObject(By.text("Kelola Model")),10000))
     top(scenario,R.id.modeFragment)
     await{device.hasObject(By.text("Proses evaluasi"))}
     scenario.onActivity{it.requestedOrientation=android.content.pm.ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE};device.waitForIdle()
     scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java];assertTrue(vm.controller.unresolved);it.requestedOrientation=android.content.pm.ActivityInfo.SCREEN_ORIENTATION_PORTRAIT};device.waitForIdle()
     scenario.recreate();scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
    }
    await(3600000){!vm.state.value.busy}
    val result=vm.state.value.temporary ?: error(vm.state.value.status)
    assertEquals("COMPLETED",result.json.getString("status"));assertEquals(before,repo.runHistory().size)
    val rows=result.json.getJSONObject("classification").getJSONArray("predictions")
    val c=result.json.getJSONObject("classification")
    assertEquals(c.getDouble("macro_f1"),vm.state.value.macroF1!!,1e-12)
    var delta=0.0;var flips=0
    val ref=baseline?.json?.getJSONObject("classification")?.getJSONArray("predictions") ?: if(dataset!="external_target")JSONObject(inst.context.assets.open("record3/${family}_source_reference.json").bufferedReader().readText()).getJSONArray("predictions") else error("Missing target reference")
    val expected=(0 until ref.length()).associate{ref.getJSONObject(it).let{r->r.getString("record_id") to r}}
    for(i in 0 until rows.length()){
      val a=rows.getJSONObject(i);val b=expected.getValue(a.getString("record_id"))
      assertEquals(b.getString("true_label"),a.getString("true_label"))
      if(a.getString("pred_label")!=b.getString("pred_label"))flips++
      val p=a.getJSONArray("probabilities");val q=b.getJSONArray("probabilities");for(k in 0 until p.length())delta=maxOf(delta,kotlin.math.abs(p.getDouble(k)-q.getDouble(k)))
    }
    assertEquals(0,flips);assertTrue("delta=$delta",delta<=.005)
    report.put(JSONObject().put("model",family).put("dataset",dataset).put("records",rows.length()).put("argmax_flips",flips).put("max_abs_delta",delta).put("run_id",result.id))
    File(evidence,if(smoke)"final_smoke.json" else "campaign.json").writeText(report.toString(2))
    device.takeScreenshot(File(evidence,"${family}_${dataset}_process.png"))
    scenario.onActivity{vm.saveResult{}}
    await{!vm.state.value.busy&&vm.state.value.temporary==null}
    assertTrue(repo.runHistory().any{it.first==result.id})
    top(scenario,R.id.historyFragment);device.waitForIdle();top(scenario,R.id.modeFragment)
   }
  }
 }
 @Test fun navigationStopDiscardAndPairing(){
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel;scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
   await{vm.state.value.hardware!=null&&vm.state.value.models.isNotEmpty()}
   click("Buka Stream Processing")
   assertTrue(device.wait(Until.hasObject(By.text("Pairing Polar H10")),10000));device.takeScreenshot(File(evidence,"stream_preparation.png"))
   click("Pairing Polar H10")
   assertTrue(device.wait(Until.hasObject(By.text("Scan ulang")),10000));device.waitForIdle();device.takeScreenshot(File(evidence,"pairing_permission_or_panel.png"));device.pressBack();device.pressBack()
   top(scenario,R.id.modeFragment)
   scenario.onActivity{vm.chooseMode(ProcessingMode.BATCH);vm.chooseModel("record3_lstm_2x64_seed42");vm.chooseDataset("record3_external_target");vm.configure(4,"cpu")}
   nav(scenario,R.id.evaluateFragment);scenario.onActivity{it.findViewById<android.view.View>(R.id.start).performClick()}
   await{vm.state.value.done>=2}
   device.pressHome();await(30000){!vm.state.value.busy}
   assertEquals("INTERRUPTED",vm.state.value.temporary!!.json.getString("status"))
   assertTrue(vm.controller.unresolved)
   scenario.onActivity{vm.discardResult{}}
   await{!vm.state.value.busy&&!vm.controller.unresolved}
   scenario.onActivity{vm.chooseMode(ProcessingMode.BATCH);vm.chooseDataset("record3_benchmark200");vm.start();vm.stop("TEST_STOP_BEFORE_WARMUP")}
   await{!vm.state.value.busy}
   val zero=vm.state.value.temporary ?: error(vm.state.value.status)
   assertEquals(0,zero.json.getJSONObject("performance").getInt("n_inferences"))
   assertTrue(zero.json.getJSONObject("classification").isNull("accuracy"));assertTrue(zero.json.getJSONObject("classification").isNull("macro_f1"))
   scenario.onActivity{vm.discardResult{}};await{!vm.state.value.busy&&!vm.controller.unresolved}
   File(evidence,"navigation.json").writeText(JSONObject().put("background_stop",true).put("stop_before_first_prediction",true).put("discard",true).put("pairing_screen_opened",true).toString(2))
  }
 }
}
