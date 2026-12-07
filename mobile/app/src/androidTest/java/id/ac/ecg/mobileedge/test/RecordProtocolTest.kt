package id.ac.ecg.mobileedge.test
import android.content.Intent
import android.content.IntentFilter
import android.os.*
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.*
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import id.ac.ecg.mobileedge.MainActivity
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.ui.*
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.json.JSONArray
import org.junit.Test
import org.junit.Assert.*
import java.io.File
import kotlin.math.*

class RecordProtocolTest {
    private val inst=InstrumentationRegistry.getInstrumentation()
    private val ctx get()=inst.targetContext
    private val device=UiDevice.getInstance(inst)
    private val app="id.ac.ecg.mobileedge"
    private val out get()=File(ctx.getExternalFilesDir(null),"record3_evidence_20261024").apply{mkdirs()}
    private val config get()=JSONObject(inst.context.assets.open("record3/config.json").bufferedReader().readText())
    private fun ids()=config.getJSONArray("families").let{a->(0 until a.length()).map{a.getString(it)}}
    private fun wake(){device.wakeUp();device.executeShellCommand("wm dismiss-keyguard");device.waitForIdle()}
    private fun click(id:String){(device.wait(Until.findObject(By.res(app,id)),20000)?:error("Missing $id")).click();device.waitForIdle()}
    private fun importFile(name:String) {
        click("upload");device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),10000)
        val roots=By.res("com.google.android.documentsui","roots_list")
        if(!device.hasObject(roots)) {
            (device.findObject(By.desc("Show roots"))?:device.findObject(By.desc("Tampilkan root"))?:device.findObject(By.res("android","home"))?:error("Root navigation missing")).click()
        }
        assertTrue(device.wait(Until.hasObject(roots),10000))
        UiScrollable(UiSelector().resourceId("com.google.android.documentsui:id/roots_list")).scrollTextIntoView("ECG Full Record Tests")
        device.findObjects(By.text("ECG Full Record Tests")).last().click();device.waitForIdle()
        if(!device.hasObject(By.text(name))) {
            val files=UiScrollable(UiSelector().resourceId("com.google.android.documentsui:id/dir_list")).setAsVerticalList()
            files.scrollToBeginning(30);files.scrollTextIntoView(name);device.waitForIdle()
        }
        (device.wait(Until.findObject(By.text(name)),15000)?:error("Missing fixture $name")).click();device.waitForIdle()
    }
    private fun accepted(name:String){importFile(name);assertTrue(device.wait(Until.hasObject(By.textContains("diterima:")),120000))}
    private fun model(f:String)=EvaluationRepository(ctx).modelItems().single{it.id=="record3_${f}_seed42"}
    private fun dataset(s:String)=EvaluationRepository(ctx).datasetItems().single{it.id=="record3_$s"}
    private fun reference(name:String)=JSONObject(inst.context.assets.open("record3/$name").bufferedReader().readText())
    private fun await(message:String, ready:()->Boolean) {
        val until=SystemClock.elapsedRealtime()+30000
        while(SystemClock.elapsedRealtime()<until){if(ready())return;SystemClock.sleep(100)}
        error("Timeout: $message")
    }
    @Test fun recordUiAndExport() {
        assertTrue(File(out,"PHONE_TARGET_COMPLETE.json").exists());wake()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm:EvaluationViewModel
            scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
            await("saved record result"){vm.state.value.run!=null && vm.state.value.hardware!=null}
            val d=dataset("external_target");val sizes=d.openReader().use{r->(0 until r.count).map{r.length(it)}}
            val indices=listOf(sizes.indices.minBy{sizes[it]},sizes.indices.maxBy{sizes[it]})
            for(i in indices) {
                scenario.onActivity { a ->
                    (a.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(R.id.evaluateFragment)
                    vm.chooseDataset(d.id);vm.step(PreparationStep.DATASET);vm.preview(i)
                }
                await("full waveform $i"){vm.state.value.wave?.index==i && vm.state.value.wave?.values?.size==sizes[i]}
                assertEquals(100.0,vm.state.value.wave!!.rate,0.0)
                assertArrayEquals(d.openReader().use{it.sample(i)},vm.state.value.wave!!.values,0f)
                scenario.recreate();scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
                assertEquals(sizes[i],vm.state.value.wave!!.values.size)
                device.waitForIdle();device.takeScreenshot(File(out,"record_${sizes[i]}_wave.png"))
            }
            scenario.onActivity { a -> (a.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(R.id.resultsFragment) }
            assertTrue(device.wait(Until.hasObject(By.text("Hasil Evaluasi")),15000));device.takeScreenshot(File(out,"record_saved_result.png"))
            val saved=vm.state.value.run!!;assertEquals("record_variable_v2",saved.json.getJSONObject("measurement_details").getString("measurement_protocol"))
            scenario.onActivity{it.findViewById<android.widget.Button>(R.id.export).performClick()}
            repeat(2) {
                assertTrue(device.wait(Until.hasObject(By.pkg("com.google.android.documentsui")),15000))
                if(!device.hasObject(By.text("ECG Full Record Tests"))) (device.findObject(By.desc("Show roots"))?:device.findObject(By.desc("Tampilkan root"))?:device.findObject(By.res("android","home")))?.click()
                device.wait(Until.findObject(By.text("ECG Full Record Tests")),10000)?.click()
                val save=device.wait(Until.findObject(By.res("com.google.android.documentsui","action_menu_save")),10000)?:device.findObject(By.text("SIMPAN"))?:device.findObject(By.text("SAVE"))?:error("SAF save unavailable")
                save.click();device.waitForIdle()
            }
            val events=File(ctx.filesDir,"export_events.jsonl")
            await("record exports"){events.isFile && events.readLines().count{JSONObject(it).optString("run_id")==saved.id}>=2}
            val exported=events.readLines().map{JSONObject(it)}.filter{it.optString("run_id")==saved.id}.takeLast(2)
            for(e in exported)assertArrayEquals(File(saved.folder,e.getString("file")).readBytes(),ctx.contentResolver.openInputStream(android.net.Uri.parse(e.getString("uri")))!!.use{it.readBytes()})
            File(out,"RECORD_UI_TEST.json").writeText(JSONObject().put("status","passed_requires_visual_review").put("tested_lengths",JSONArray(indices.map{sizes[it]})).put("export_byte_identical",exported.size).put("rotation",true).toString(2))
        }
    }
    private fun compare(run:RunItem,ref:JSONObject):JSONObject {
        val got=run.json.getJSONObject("classification").getJSONArray("predictions");val expected=ref.getJSONArray("predictions");assertEquals(expected.length(),got.length())
        var maxDelta=0.0;var same=0
        for(i in 0 until got.length()) {
            val a=got.getJSONObject(i);val b=expected.getJSONObject(i);assertEquals(b.getString("record_id"),a.getString("record_id"));assertEquals(b.getString("true_label"),a.getString("true_label"))
            if(a.getString("pred_label")==b.getString("pred_label"))same++
            val p=a.getJSONArray("probabilities");val q=b.getJSONArray("probabilities");for(k in 0..2)maxDelta=max(maxDelta,abs(p.getDouble(k)-q.getDouble(k)))
        }
        return JSONObject().put("records",got.length()).put("maxabs",maxDelta).put("argmax_agreement",same.toDouble()/got.length()).put("run_id",run.id).put("model_sha256",run.json.getJSONObject("model_metadata").getString("sha256"))
    }
    @Test fun importAndSourceParity()=runBlocking {
        wake();ActivityScenario.launch(MainActivity::class.java).use {
            click("modelsFragment");for(f in ids())accepted("$f.zip")
            click("datasetsFragment");accepted("source_validation.zip");accepted("benchmark200.zip")
            for(n in listOf("negative_offset.zip","negative_duplicate.zip","negative_truncated.zip","negative_nonfinite.zip","negative_label.zip")) {
                importFile(n);assertTrue(device.wait(Until.hasObject(By.text("Paket ditolak")),30000));device.findObject(By.text("OK")).click()
            }
            device.takeScreenshot(File(out,"source_import.png"))
        }
        val repo=EvaluationRepository(ctx);val gate=JSONObject()
        for(f in ids()) {
            val m=model(f);val d=dataset("source_validation");d.openReader().use{r->assertEquals(995,r.count);assertEquals(1000,r.sample(0).size)}
            val synthetic=JSONArray();val sourceRef=reference("${f}_source_reference.json")
            TfliteSession(File(m.folder,"model.tflite"),m.metadata,4,"cpu").use{s->
                s.verifyShapeAndType();val a=FloatArray(1000){sin(it*.013).toFloat()};val a1=s.invoke(a)
                for(n in listOf(600,1000,1001,6000,11800)) {
                    val p=s.invoke(FloatArray(n){sin((it.toFloat()*.013f).toDouble()).toFloat()});assertEquals(3,p.size)
                    val q=sourceRef.getJSONObject("synthetic").getJSONArray(n.toString());val delta=p.indices.maxOf{abs(p[it]-q.getDouble(it))};assertTrue("Synthetic $f length$n parity $delta",delta<=.005)
                    synthetic.put(JSONObject().put("length",n).put("maxabs",delta))
                }
                val a2=s.invoke(a);val aba=a1.indices.maxOf{abs(a1[it]-a2[it])};assertTrue(aba<=1e-6);File(out,"${f}_synthetic_ABA.json").writeText(JSONObject().put("synthetic",synthetic).put("ABA_maxabs",aba).toString(2))
            }
            val run=repo.evaluate(m,d,4,"cpu"){_,_,_->};val result=compare(run,sourceRef);gate.put(f,result)
            File(out,"${f}_source_result.json").writeText(run.json.toString(2));assertTrue(result.getDouble("maxabs")<=.005);assertTrue(result.getDouble("argmax_agreement")>=.995)
        }
        File(out,"PHONE_SOURCE_GATE.json").writeText(gate.toString(2))
    }
    @Test fun externalOnce()=runBlocking {
        assertTrue(File(out,"PHONE_SOURCE_GATE.json").isFile);assertFalse("Do not repeat committed phone target",File(out,"PHONE_TARGET_COMPLETE.json").exists())
        wake();ActivityScenario.launch(MainActivity::class.java).use{click("datasetsFragment");accepted("external_target.zip");device.takeScreenshot(File(out,"target_import.png"))}
        val repo=EvaluationRepository(ctx);val all=JSONObject()
        for(f in ids()) {
            val started=File(out,"${f}_TARGET_STARTED.json");val completed=File(out,"${f}_target_result.json")
            val r=if(completed.isFile) {
                assertTrue("Saved result requires prior start marker",started.exists());val j=JSONObject(completed.readText())
                assertEquals(2812,j.getJSONObject("classification").getJSONArray("predictions").length())
                assertEquals(model(f).metadata.getString("sha256"),j.getJSONObject("model_metadata").getString("sha256"))
                assertEquals(dataset("external_target").metadata.getString("sha256"),j.getJSONObject("dataset_metadata").getString("sha256"))
                val saved=repo.savedRun(j.getString("run_id"));assertEquals(saved.json.toString(),j.toString());saved
            } else {
                assertFalse("Interrupted target without committed predictions cannot be retried",started.exists());started.writeText(JSONObject().put("time",System.currentTimeMillis()).toString())
                repo.evaluate(model(f),dataset("external_target"),4,"cpu"){_,_,_->}.also{completed.writeText(it.json.toString(2))}
            }
            val expected=JSONObject(File(ctx.getExternalFilesDir(null),"record3_inputs/${f}_target_reference.json").readText())
            all.put(f,compare(r,expected))
        }
        File(out,"PHONE_TARGET_COMPLETE.json").writeText(all.toString(2))
    }
    private fun thermalSafe():Boolean {
        val power=ctx.getSystemService(android.os.PowerManager::class.java)
        val temp=ctx.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))?.getIntExtra("temperature",Int.MIN_VALUE)?:Int.MIN_VALUE
        return temp!=Int.MIN_VALUE && temp<=380 && (Build.VERSION.SDK_INT<29 || power.currentThermalStatus<android.os.PowerManager.THERMAL_STATUS_MODERATE)
    }
    @Test fun ordinaryUiOverhead() {
        assertTrue(File(out,"PHONE_SOURCE_GATE.json").exists());wake();val report=JSONArray()
        val deadline=InstrumentationRegistry.getArguments().getString("deadlineMillis")!!.toLong()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm:EvaluationViewModel
            scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
            await("UI hardware ready"){vm.state.value.hardware!=null && vm.state.value.datasets.any{it.id=="record3_benchmark200"}}
            for(f in ids()) {
                if(System.currentTimeMillis()>deadline-600000)break
                waitThermal(deadline);val previous=vm.state.value.run?.id;val start=SystemClock.elapsedRealtime()
                scenario.onActivity { a ->
                    (a.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(R.id.evaluateFragment)
                    vm.chooseMode(ProcessingMode.BATCH);vm.chooseDataset("record3_benchmark200");vm.chooseModel(model(f).id);vm.configure(4,"cpu");vm.step(PreparationStep.CONFIGURATION);vm.start()
                }
                val until=minOf(deadline-120000,System.currentTimeMillis()+300000)
                while(System.currentTimeMillis()<until && (vm.state.value.busy || vm.state.value.run?.id==previous))SystemClock.sleep(200)
                assertFalse(vm.state.value.busy);val run=vm.state.value.run?:error("UI run missing");assertNotEquals(previous,run.id)
                report.put(JSONObject().put("family",f).put("run_id",run.id).put("wall_session_ms",SystemClock.elapsedRealtime()-start).put("performance",run.json.getJSONObject("performance")).put("scope","ordinary production UI; source200; includes warmup, IO, sampling, result persistence, UI and polling; n1 descriptive, not isolated UI causal overhead"))
                File(out,"UI_OVERHEAD.json").writeText(report.toString(2))
            }
        }
    }
    private fun waitThermal(deadline:Long) {
        if(thermalSafe())return
        var stable=0L
        while(System.currentTimeMillis()<deadline) {
            if(thermalSafe()){if(stable==0L)stable=System.currentTimeMillis();if(System.currentTimeMillis()-stable>=120000)return}else stable=0L
            SystemClock.sleep(5000)
        };error("Thermal cooldown exceeded campaign deadline")
    }
    @Test fun benchmark() {
        assertTrue(File(out,"PHONE_SOURCE_GATE.json").exists());wake()
        val deadline=InstrumentationRegistry.getArguments().getString("deadlineMillis")?.toLong()?:error("Campaign deadline required")
        val config=config;val rows=JSONArray();val fixture=dataset("benchmark200")
        for(threads in listOf(4,1))for(round in 0 until 5) {
            val order=config.getJSONObject("round_orders").getJSONArray(round.toString())
            for(k in 0 until order.length()) {
                if(System.currentTimeMillis()>deadline-120000){File(out,"BENCHMARK_INCOMPLETE.json").writeText(rows.toString(2));return}
                val f=order.getString(k);if(f !in ids())continue
                waitThermal(deadline);val m=model(f);val baselinePss=Debug.getPss()/1024.0;val cold=SystemClock.elapsedRealtimeNanos()
                TfliteSession(File(m.folder,"model.tflite"),m.metadata,threads,"cpu").use{s->
                    val coldMs=(SystemClock.elapsedRealtimeNanos()-cold)/1e6;val lat=JSONArray();val reset=JSONArray();val resize=JSONArray();val copy=JSONArray();val outputRead=JSONArray();val dataRead=JSONArray();val native=JSONArray();val pss=JSONArray();val lengths=JSONArray();var cooldownMs=0L
                    fixture.openReader().use{reader->
                        val first=reader.sample(0);repeat(50){if(System.currentTimeMillis()>deadline-120000)error("Benchmark deadline during warmup");if(!thermalSafe())waitThermal(deadline);s.invoke(first)}
                        val cpu0=android.os.Process.getElapsedCpuTime();val wall0=SystemClock.elapsedRealtimeNanos();var sampleAt=0L
                        pss.put(Debug.getPss()/1024.0)
                        repeat(200){i->
                            if(System.currentTimeMillis()>deadline-120000)error("Benchmark deadline during measured block")
                            val readStart=SystemClock.elapsedRealtimeNanos();val v=reader.sample(i);dataRead.put((SystemClock.elapsedRealtimeNanos()-readStart)/1e6);lengths.put(v.size);s.invoke(v,timing={t->lat.put(t.pureRunMs);reset.put(t.resetMs);resize.put(t.resizeMs);copy.put(t.setInputMs);outputRead.put(t.getOutputMs);native.put(t.nativeMs?:JSONObject.NULL)})
                            val now=SystemClock.elapsedRealtime();if(now-sampleAt>=1000){pss.put(Debug.getPss()/1024.0);sampleAt=now;if(!thermalSafe()){val pauseAt=SystemClock.elapsedRealtime();waitThermal(deadline);cooldownMs+=SystemClock.elapsedRealtime()-pauseAt}}
                        }
                        val wallMs=(SystemClock.elapsedRealtimeNanos()-wall0)/1e6;val cpuMs=android.os.Process.getElapsedCpuTime()-cpu0;pss.put(Debug.getPss()/1024.0)
                        val battery=ctx.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))
                        val row=JSONObject().put("family",f).put("round",round).put("threads",threads).put("records",200).put("warmup",50).put("cold_load_allocate_ms",coldMs).put("invoke_only_ms",lat).put("reset_ms",reset).put("resize_allocate_ms",resize).put("copy_input_ms",copy).put("native_ms",native).put("record_lengths",lengths).put("pss_mib_samples",pss).put("cpu_percent",cpuMs/wallMs*100).put("wall_ms",wallMs).put("model_bytes",File(m.folder,"model.tflite").length()).put("model_sha256",m.metadata.getString("sha256")).put("battery_temperature_c",(battery?.getIntExtra("temperature",0)?:0)/10.0).put("charging",battery?.getIntExtra("plugged",-1)).put("thermal_status",ctx.getSystemService(android.os.PowerManager::class.java).currentThermalStatus).put("delegate","cpu_xnnpack_requested_execution_unverified").put("measurement_protocol","record_cost_v2_no_wave_animation")
                        row.put("baseline_pss_before_load_mib",baselinePss).put("read_data_ms",dataRead).put("read_output_ms",outputRead).put("cooldown_ms",cooldownMs).put("cpu_percent_basis","100%=one logical CPU; wall includes IO, sampling and cooldown").put("cpu_capacity_denominator",Runtime.getRuntime().availableProcessors()).put("runtime",org.tensorflow.lite.TensorFlowLite.runtimeVersion()).put("android_release",Build.VERSION.RELEASE).put("device",Build.MODEL).put("pss_sampling","1Hz outside invoke; observed peak only").put("throughput_invoke_per_second",200000.0/(0 until lat.length()).sumOf{lat.getDouble(it)})
                        rows.put(row);File(out,"BENCHMARK_PROGRESS.json").writeText(rows.toString(2))
                    }
                }
            }
        }
        File(out,"BENCHMARK_COMPLETE.json").writeText(rows.toString(2))
    }
    @Test fun syntheticLatency() {
        assertTrue(File(out,"PHONE_SOURCE_GATE.json").exists());wake()
        assertFalse("Synthetic latency supplement must not silently repeat",File(out,"SYNTHETIC_LATENCY_COMPLETE.json").exists())
        val deadline=InstrumentationRegistry.getArguments().getString("deadlineMillis")!!.toLong();val rows=JSONArray()
        for(f in ids())for(n in listOf(600,1001,6000,11800)) {
            if(System.currentTimeMillis()>deadline-120000){File(out,"SYNTHETIC_LATENCY_INCOMPLETE.json").writeText(rows.toString(2));return}
            waitThermal(deadline);val m=model(f);val values=FloatArray(n){sin((it.toFloat()*.013f).toDouble()).toFloat()}
            val loadStart=SystemClock.elapsedRealtimeNanos()
            TfliteSession(File(m.folder,"model.tflite"),m.metadata,4,"cpu").use { s ->
                val loadMs=(SystemClock.elapsedRealtimeNanos()-loadStart)/1e6
                val invoke=JSONArray();val resize=JSONArray();val reset=JSONArray();val copy=JSONArray();val output=JSONArray();var firstResize=0.0
                repeat(5){i->waitThermal(deadline);s.invoke(values,timing={t->if(i==0)firstResize=t.resizeMs})}
                repeat(20){
                    if(System.currentTimeMillis()>deadline-120000)error("Synthetic supplement deadline")
                    waitThermal(deadline);val p=s.invoke(values,timing={t->invoke.put(t.pureRunMs);resize.put(t.resizeMs);reset.put(t.resetMs);copy.put(t.setInputMs);output.put(t.getOutputMs)})
                    assertEquals(3,p.size);assertTrue(p.all{it.isFinite()})
                }
                val battery=ctx.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))
                rows.put(JSONObject().put("family",f).put("length",n).put("threads",4).put("warmup",5).put("measured_invokes",20).put("invoke_only_ms",invoke).put("resize_allocate_ms",resize).put("reset_ms",reset).put("copy_input_ms",copy).put("read_output_ms",output).put("first_resize_allocate_ms",firstResize).put("cold_load_allocate_ms",loadMs).put("runtime",org.tensorflow.lite.TensorFlowLite.runtimeVersion()).put("model_sha256",m.metadata.getString("sha256")).put("battery_temperature_c",(battery?.getIntExtra("temperature",Int.MIN_VALUE)?:Int.MIN_VALUE)/10.0).put("thermal_status",ctx.getSystemService(android.os.PowerManager::class.java).currentThermalStatus).put("usb_plugged",battery?.getIntExtra("plugged",-1)).put("scope","synthetic capacity/latency only; no labels or classification metrics; preconstructed float32 sin input"))
                File(out,"SYNTHETIC_LATENCY_PROGRESS.json").writeText(rows.toString(2))
            }
        }
        File(out,"SYNTHETIC_LATENCY_COMPLETE.json").writeText(rows.toString(2))
    }
}
