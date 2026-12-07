package id.ac.ecg.mobileedge.test

import android.widget.Button
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.*
import id.ac.ecg.mobileedge.MainActivity
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.ui.*
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.Before
import java.io.File
import kotlin.math.abs

@org.junit.Ignore("Historical v2 UI campaign; superseded by SessionUiRegressionTest")
class BatchRegressionTest {
    private val inst=InstrumentationRegistry.getInstrumentation()
    private val device=UiDevice.getInstance(inst)
    private val app="id.ac.ecg.mobileedge"
    @Before fun wakeScreen(){device.wakeUp();device.executeShellCommand("wm dismiss-keyguard");device.waitForIdle()}
    private val evidence get()=File(inst.targetContext.getExternalFilesDir(null),"mobile_v2210_regression_20261024").apply{mkdirs()}
    private fun waitFor(message:String, timeout:Long=30000, condition:()->Boolean) {
        val deadline=android.os.SystemClock.elapsedRealtime()+timeout
        while(android.os.SystemClock.elapsedRealtime()<deadline){if(condition())return;android.os.SystemClock.sleep(150)}
        error("Timeout: $message")
    }
    private fun click(id:String) { (device.wait(Until.findObject(By.res(app,id)),20000)?:error("Missing $id")).click();device.waitForIdle() }
    private fun screenshot(name:String){device.waitForIdle();device.takeScreenshot(File(evidence,"$name.png"))}
    private fun root() {
        device.waitForIdle()
        if(device.hasObject(By.text("full.zip")) || device.hasObject(By.text("resnet.zip")))return
        val toggle=device.findObject(By.desc("Show roots"))?:device.findObject(By.desc("Tampilkan root"))?:device.findObject(By.res("android","home"))
        if(!device.hasObject(By.text("ECG V2210 Tests")))toggle?.click()
        if(!device.hasObject(By.text("ECG V2210 Tests")))UiScrollable(UiSelector().resourceId("com.google.android.documentsui:id/roots_list")).scrollTextIntoView("ECG V2210 Tests")
        (device.wait(Until.findObject(By.text("ECG V2210 Tests")),15000)?:error("Test SAF root missing")).click()
        device.waitForIdle()
    }
    private fun import(name:String) {
        click("upload");device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),10000);root()
        if(!device.hasObject(By.text(name)))UiScrollable(UiSelector().resourceId("com.google.android.documentsui:id/dir_list")).scrollTextIntoView(name)
        (device.wait(Until.findObject(By.text(name)),10000)?:error("Missing $name")).click();device.waitForIdle()
    }
    @Test fun importThroughSafAndRejectMalformedPackages() {
        ActivityScenario.launch(MainActivity::class.java).use {
            click("modelsFragment")
            for(name in listOf("resnet.zip","mobilenet.zip","lstm.zip")) {
                import(name)
                assertTrue(device.wait(Until.hasObject(By.textContains("Model diterima:")),60000))
            }
            for(name in listOf("negative_bad_hash.zip","negative_subfolder.zip")) {
                import(name);assertTrue(device.wait(Until.hasObject(By.text("Paket ditolak")),30000))
                device.findObject(By.text("OK")).click()
            }
            // Cancellation must return to the catalogue without changing it.
            val repository=EvaluationRepository(inst.targetContext);val before=repository.modelItems().size
            click("upload");device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),10000);device.pressBack();device.waitForIdle()
            assertEquals(before,repository.modelItems().size)
            click("datasetsFragment")
            for(name in listOf("subset.zip","full.zip")) {
                import(name);assertTrue(device.wait(Until.hasObject(By.textContains("Dataset diterima:")),60000))
            }
            screenshot("catalogue_imported")
        }
    }
    @Test fun subsetAndFullThroughEvaluationScreen() {
        val report=JSONArray()
        val smoke=InstrumentationRegistry.getArguments().getString("subsetOnly")=="true"
        val suffix=if(smoke)"_smoke" else ""
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm:EvaluationViewModel
            scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
            waitFor("hardware and catalogue"){vm.state.value.hardware!=null && vm.state.value.models.isNotEmpty()}
            for(count in (if(smoke)listOf(100) else listOf(100,4151)))for(key in listOf("resnet","mobilenet","lstm")) {
                val dataset=vm.state.value.datasets.firstOrNull{it.count==count}?:error("Dataset $count missing")
                val reference=JSONObject(inst.context.assets.open("v2210/${key}_reference.json").bufferedReader().use{it.readText()})
                val hash=if(key=="lstm")"8e75174cd0638ef265e17f9618efa4f65357c96d4fa7fb23cfc094fd11505b4c" else reference.getString("model_sha256")
                val model=vm.state.value.models.firstOrNull{it.metadata.getString("sha256")==hash}?:error("Model $key missing")
                val prior=vm.state.value.run?.id
                scenario.onActivity{activity ->
                    val nav=(activity.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController
                    nav.navigate(R.id.evaluateFragment)
                    vm.chooseMode(ProcessingMode.BATCH);vm.step(PreparationStep.DATASET);vm.chooseDataset(dataset.id);vm.chooseModel(model.id);vm.configure(1,"cpu");vm.preview(0)
                }
                waitFor("waveform loaded"){vm.state.value.wave?.index==0 && vm.state.value.wave?.values?.size==2500 && vm.state.value.datasetId==dataset.id}
                val first=NpyReader(File(dataset.folder,"samples.npy")).use{it.sample(0)}
                assertArrayEquals(first,vm.state.value.wave!!.values,0f)
                scenario.recreate()
                scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
                assertEquals(dataset.id,vm.state.value.datasetId)
                scenario.onActivity{activity ->
                    activity.findViewById<Button>(R.id.nextStep).performClick()
                    activity.findViewById<Button>(R.id.nextStep).performClick()
                }
                waitFor("start enabled"){vm.state.value.step==PreparationStep.CONFIGURATION}
                scenario.onActivity{activity->assertTrue(activity.findViewById<Button>(R.id.start).isEnabled);activity.findViewById<Button>(R.id.start).performClick()}
                waitFor("run started"){vm.state.value.busy}
                if(count==4151){android.os.SystemClock.sleep(2000);screenshot("${key}_running")}
                waitFor("$key $count completed",600000){!vm.state.value.busy}
                val result=vm.state.value.run?:error(vm.state.value.status)
                assertNotEquals("Run failed: ${vm.state.value.status} ${vm.state.value.error}",prior,result.id)
                val rows=result.json.getJSONObject("classification").getJSONArray("predictions")
                assertEquals(count,rows.length())
                assertEquals(50+count,result.json.getJSONObject("measurement_details").getInt("completed_interpreter_run_calls"))
                assertEquals(BatchComparison.protocol,result.json.getJSONObject("measurement_details").getString("measurement_protocol"))
                val ids=reference.getJSONArray("record_ids");val probabilities=reference.getJSONArray("probabilities")
                val positions=(0 until ids.length()).associate{ids.getString(it) to it}
                var maxDelta=0.0;var flips=0
                for(i in 0 until rows.length()) {
                    val row=rows.getJSONObject(i);val expected=probabilities.getJSONArray(positions.getValue(row.getString("record_id")))
                    val actual=row.getJSONArray("probabilities")
                    var aBest=0;var eBest=0
                    for(c in 0 until actual.length()) {
                        maxDelta=maxOf(maxDelta,abs(actual.getDouble(c)-expected.getDouble(c)))
                        if(actual.getDouble(c)>actual.getDouble(aBest))aBest=c
                        if(expected.getDouble(c)>expected.getDouble(eBest))eBest=c
                    }
                    if(aBest!=eBest)flips++
                }
                assertTrue("$key maxDelta=$maxDelta",maxDelta<=.005);assertEquals("$key flips",0,flips)
                val saved=JSONObject().put("model",key).put("count",count).put("max_abs_delta",maxDelta).put("argmax_flips",flips).put("run",result.json)
                File(evidence,"${key}_${count}${suffix}.json").writeText(saved.toString(2));report.put(saved)
                File(evidence,"regression_summary${suffix}.json").writeText(report.toString(2))
                screenshot("${key}_${count}_result")
            }
        }
    }
    @Test fun modeAndWaveInteractions() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            click("streamMode");assertTrue(device.wait(Until.hasObject(By.text("Belum diaktifkan — menunggu Polar H10")),10000));screenshot("stream_disabled")
            val labels=listOf("Cari Polar H10","Hubungkan sensor","Siapkan model","Preflight perangkat","Mulai sesi Stream")
            labels.forEach{label->assertFalse(device.findObject(By.text(label)).isEnabled)}
            click("modeFragment");click("batchMode")
            lateinit var vm:EvaluationViewModel
            scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
            waitFor("datasets"){vm.state.value.datasets.isNotEmpty()}
            val dataset=vm.state.value.datasets.first{it.count==100}
            scenario.onActivity{vm.chooseDataset(dataset.id);vm.preview(0)}
            waitFor("first wave"){vm.state.value.wave?.index==0}
            val panel=device.wait(Until.findObject(By.res(app,"wavePanel")),10000)!!
            panel.swipe(Direction.LEFT,.5f)
            val graph=UiObject(UiSelector().descriptionContains("amplitudo ternormalisasi"))
            assertTrue(graph.pinchOut(60,20));graph.swipeLeft(20);screenshot("batch_waveform_zoom")
            device.findObject(By.text("RESET GRAFIK")).let{button->(button?:device.findObject(By.text("Reset grafik")))?.click()}
            (device.findObject(By.text("PERBESAR LAYAR"))?:device.findObject(By.text("Perbesar layar")))!!.click()
            assertTrue(device.wait(Until.gone(By.text(java.util.regex.Pattern.compile("(?i)perbesar layar"))),5000))
            val expanded=device.wait(Until.findObject(By.descContains("amplitudo ternormalisasi")),5000)!!
            assertTrue("Expanded graph must occupy most of the screen",expanded.visibleBounds.height()>device.displayHeight/2)
            screenshot("waveform_expanded");device.pressBack();screenshot("batch_waveform")
            scenario.onActivity{vm.preview(1)};waitFor("second wave"){vm.state.value.wave?.index==1}
            assertArrayEquals(NpyReader(File(dataset.folder,"samples.npy")).use{it.sample(1)},vm.state.value.wave!!.values,0f)
            // A saved result can remain readable if its dataset is absent. Use a copied result identity, never delete user data.
            val run=vm.state.value.run
            if(run!=null) {
                val copied=JSONObject(run.json.toString()).put("dataset_id","missing_dataset_for_regression_test")
                var done=false
                scenario.onActivity{vm.savedWave(RunItem(run.folder,copied),"missing"){wave,message->assertNull(wave);assertTrue(message!!.contains("tidak tersedia"));done=true}}
                waitFor("missing dataset handled"){done}
            }
        }
    }
    @Test fun resultsComparisonAndExport() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm:EvaluationViewModel
            scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
            waitFor("saved run"){vm.state.value.run!=null}
            val run=vm.state.value.run!!
            scenario.onActivity{activity ->
                (activity.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(R.id.resultsFragment)
            }
            assertTrue(device.wait(Until.hasObject(By.text("Hasil Evaluasi")),15000))
            click("compareResults")
            val choices=device.wait(Until.findObjects(By.clazz("android.widget.CheckedTextView")),15000)!!
            assertTrue(choices.size>=2);choices[0].click();choices[1].click()
            device.findObject(By.text("Bandingkan")).click()
            assertTrue(device.wait(Until.hasObject(By.text("Perbandingan hasil Batch")),10000));screenshot("comparison")
            device.findObject(By.text("Tutup")).click()
            // Exercise the existing SAF JSON/CSV export chain and compare bytes with saved output.
            scenario.onActivity{it.findViewById<Button>(R.id.export).performClick()}
            repeat(2) {
                assertTrue(device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),15000));root()
                val save=device.wait(Until.findObject(By.res("com.google.android.documentsui","action_menu_save")),10000)
                    ?:device.findObject(By.text("SIMPAN"))?:device.findObject(By.text("SAVE"))?:error("SAF save missing")
                save.click();device.waitForIdle()
            }
            val events=File(inst.targetContext.filesDir,"export_events.jsonl")
            waitFor("two exports"){events.isFile && events.readLines().count{JSONObject(it).optString("run_id")==run.id}>=2}
            val rows=events.readLines().map{JSONObject(it)}.filter{it.optString("run_id")==run.id}.takeLast(2)
            rows.forEach{event->
                val bytes=inst.targetContext.contentResolver.openInputStream(android.net.Uri.parse(event.getString("uri")))!!.use{it.readBytes()}
                assertArrayEquals(File(run.folder,event.getString("file")).readBytes(),bytes)
            }
            val dataset=vm.state.value.datasets.first{it.count==100};val model=vm.state.value.models.first()
            val mismatched=JSONObject(dataset.metadata.toString()).put("input_shape_per_sample",JSONArray(listOf(120,1)))
            assertNotNull(compatibility(model,DatasetItem(dataset.id,dataset.folder,mismatched)))
            val reversed=JSONObject(dataset.metadata.toString()).put("class_labels_ordered",JSONArray(dataset.classes.reversed()))
            assertNotNull(compatibility(model,DatasetItem(dataset.id,dataset.folder,reversed)))
            File(evidence,"results_export_verification.json").writeText(JSONObject().put("exports_byte_identical",rows.size).put("compatibility_rejections",2).put("comparison_ui","PASS").toString(2))
        }
    }
    @Test fun predictionDetailUsesSavedDataset() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm:EvaluationViewModel
            scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
            waitFor("saved result"){vm.state.value.run!=null}
            val run=vm.state.value.run!!
            val firstId=run.json.getJSONObject("classification").getJSONArray("predictions").getJSONObject(0).getString("record_id")
            val before=File(inst.targetContext.filesDir,"runs").listFiles()!!.size
            scenario.onActivity{activity ->
                (activity.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(R.id.resultsFragment)
            }
            device.waitForIdle()
            scenario.onActivity{activity ->
                val rows=activity.findViewById<androidx.recyclerview.widget.RecyclerView>(R.id.predictions)
                rows.scrollToPosition(0)
            }
            device.waitForIdle()
            scenario.onActivity{activity ->
                val rows=activity.findViewById<androidx.recyclerview.widget.RecyclerView>(R.id.predictions)
                assertTrue(rows.findViewHolderForAdapterPosition(0)!!.itemView.performClick())
            }
            assertTrue(device.wait(Until.hasObject(By.descContains("ECG $firstId,")),15000))
            screenshot("saved_prediction_waveform")
            assertEquals(before,File(inst.targetContext.filesDir,"runs").listFiles()!!.size)
            File(evidence,"saved_waveform_verification.json").writeText(JSONObject().put("record_id",firstId).put("saved_graph_ui","PASS").put("new_runs",0).toString(2))
        }
    }
}
