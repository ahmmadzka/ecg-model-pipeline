package id.ac.ecg.mobileedge.test

import android.view.View
import android.view.WindowManager
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.UiDevice
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import id.ac.ecg.mobileedge.*
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.ui.*
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import kotlin.math.abs

/** Uses existing E35 packages; never imports, saves, deletes or replaces catalogue data. */
class BatchConfigurationRegressionTest {
    private val inst=InstrumentationRegistry.getInstrumentation()
    private val ctx get()=inst.targetContext
    private val device get()=UiDevice.getInstance(inst)
    private val evidence get()=File(ctx.getExternalFilesDir(null),"batch_config_fix_20261109").apply{mkdirs()}
    private fun write(name:String,j:JSONObject)=File(evidence,name).writeText(j.toString(2))
    private fun snapshot()=JSONObject().apply{
        for(kind in listOf("models","datasets","runs"))File(ctx.filesDir,kind).walkTopDown().filter{it.isFile}.forEach{
            put(it.relativeTo(ctx.filesDir).invariantSeparatorsPath,sha256(it))
        }
    }
    private fun await(timeout:Long=30000,condition:()->Boolean){
        val until=System.currentTimeMillis()+timeout
        while(System.currentTimeMillis()<until){if(condition())return;Thread.sleep(100)}
        error("Timeout waiting for Batch state")
    }
    @Test fun beforeUpdate(){val out=File(evidence,"before.json");check(!out.exists());out.writeText(snapshot().toString(2))}
    @Test fun preservedAfterUpdate(){
        val before=JSONObject(File(evidence,"before.json").readText());val after=snapshot()
        assertEquals(before.length(),after.length());before.keys().forEach{assertEquals(it,before.getString(it),after.getString(it))}
        write("preserved.json",JSONObject().put("files",after.length()).put("all_hashes_match",true))
    }
    @Test fun configurationAndThreeArchitectures(){
        device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
        val repo=(ctx.applicationContext as EcgApplication).repository
        val dataset=repo.datasetItems().single{it.id=="d23_cpsc2018_profile200"}
        val models=listOf("resnet18_1d","mobilenetv2_1d","lstm_2x64").map{architecture->
            repo.modelItems().single{it.id=="d23_e35_${architecture}_s20261211"}
        }
        val references=repo.runSummaries().filter{it.datasetId=="d23_cpsc2018"}
        val report=JSONArray()
        ActivityScenario.launch(MainActivity::class.java).use{scenario->
            lateinit var vm:EvaluationViewModel
            scenario.onActivity{a->a.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);vm=ViewModelProvider(a)[EvaluationViewModel::class.java]}
            await{vm.state.value.hardware!=null&&vm.state.value.models.isNotEmpty()}
            fun navigate(id:Int){scenario.onActivity{a->(a.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(id)}}
            // Reproduce settings carried from Stream/legacy and ensure Batch clamps before start.
            scenario.onActivity{
                vm.chooseMode(ProcessingMode.STREAM);vm.configure(8,"nnapi")
                assertEquals(8,vm.state.value.threads);assertEquals("nnapi",vm.state.value.delegate)
                assertTrue(vm.chooseMode(ProcessingMode.BATCH))
                assertEquals(4,vm.state.value.threads);assertEquals("cpu",vm.state.value.delegate)
                vm.configure(8,"cpu");assertEquals(4,vm.state.value.threads);assertNotNull(vm.state.value.error);vm.clearError()
                vm.configure(4,"nnapi");assertEquals("cpu",vm.state.value.delegate);assertNotNull(vm.state.value.error);vm.clearError()
            }
            for((ordinal,model) in models.withIndex()){
                val reference=repo.savedRun(references.single{it.modelId==model.id}.id).json.getJSONObject("classification").getJSONArray("predictions")
                val byId=(0 until reference.length()).associate{reference.getJSONObject(it).let{r->r.getString("record_id") to r}}
                scenario.onActivity{vm.chooseModel(model.id);vm.chooseDataset(dataset.id);vm.configure(4,"cpu")}
                navigate(R.id.evaluateFragment);device.waitForIdle()
                scenario.onActivity{a->
                    assertFalse(a.findViewById<View>(R.id.nnapi).isEnabled)
                    val group=a.findViewById<com.google.android.material.chip.ChipGroup>(R.id.threadGroup)
                    assertEquals(3,group.childCount)
                    assertTrue(a.findViewById<View>(R.id.start).isEnabled)
                    assertTrue(a.findViewById<View>(R.id.start).performClick())
                }
                await{vm.controller.unresolved}
                if(ordinal==0){navigate(R.id.modelsFragment);Thread.sleep(250)
                    scenario.onActivity{a->a.findViewById<com.google.android.material.bottomnavigation.BottomNavigationView>(R.id.bottomNav).selectedItemId=R.id.modeFragment}
                    scenario.onActivity{a->assertEquals(R.id.processFragment,(a.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.currentDestination!!.id)}
                    scenario.recreate()
                }
                await(240000){!vm.state.value.busy}
                assertNull(vm.state.value.error);val pending=vm.state.value.temporary?:error(vm.state.value.status)
                val j=pending.json;write("${model.id}.json",j)
                assertEquals("COMPLETED",j.getString("status"))
                assertEquals(50,j.getJSONObject("measurement_details").getInt("warmup_inferences"))
                val c=j.getJSONObject("classification");val rows=c.getJSONArray("predictions")
                assertEquals(dataset.count,rows.length());assertEquals(dataset.count,vm.state.value.done)
                var maxDelta=0.0;val matrix=Array(3){IntArray(3)}
                for(i in 0 until rows.length()){
                    val row=rows.getJSONObject(i);val old=byId[row.getString("record_id")]?:error("Missing reference")
                    assertEquals(old.getString("pred_label"),row.getString("pred_label"))
                    assertEquals(old.getString("true_label"),row.getString("true_label"))
                    val p=row.getJSONArray("probabilities");val q=old.getJSONArray("probabilities")
                    for(k in 0..2)maxDelta=maxOf(maxDelta,abs(p.getDouble(k)-q.getDouble(k)))
                    matrix[dataset.classes.indexOf(row.getString("true_label"))][dataset.classes.indexOf(row.getString("pred_label"))]++
                }
                assertTrue("Probability drift $maxDelta",maxDelta<=1e-5)
                val accuracy=matrix.indices.sumOf{matrix[it][it]}.toDouble()/rows.length()
                val f1=matrix.indices.sumOf{i->val denom=matrix[i].sum()+matrix.sumOf{it[i]};if(denom==0)0.0 else 2.0*matrix[i][i]/denom}/3
                assertEquals(accuracy,c.getDouble("accuracy"),1e-12);assertEquals(f1,c.getDouble("macro_f1"),1e-12)
                assertNotNull(vm.state.value.wave)
                val labels=Csv.labels(File(dataset.folder,"labels.csv"),dataset.classes,dataset.count)
                dataset.openReader().use{reader->val wave=vm.state.value.wave!!;assertEquals(labels[wave.index].id,wave.id);assertArrayEquals(reader.sample(wave.index),wave.values,0f)}
                device.takeScreenshot(File(evidence,"${model.id}.png"))
                report.put(JSONObject().put("model",model.id).put("records",rows.length()).put("max_probability_delta",maxDelta).put("argmax_agreement",1.0).put("accuracy",accuracy).put("macro_f1",f1))
                var discarded=false;scenario.onActivity{vm.discardResult{discarded=true}};await{discarded}
            }
            write("regression.json",JSONObject().put("status","PASS").put("cases",report).put("rotation_navigation",true).put("invalid_settings_rejected",true))
        }
    }
}
