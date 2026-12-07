package id.ac.ecg.mobileedge.test
import android.os.SystemClock
import android.view.View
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

/** Explicit physical H10 smoke test; never included in automatic fixture suites. */
class PhysicalStandbyTest {
 @Test fun physicalH10Preparation(){
  org.junit.Assume.assumeTrue("Requires explicit physicalH10=true and a worn sensor", InstrumentationRegistry.getArguments().getString("physicalH10")=="true")
  val inst=InstrumentationRegistry.getInstrumentation();val ctx=inst.targetContext;val device=UiDevice.getInstance(inst)
  val out=File(ctx.getExternalFilesDir(null),"standby6_physical").apply{mkdirs()}
  fun await(ms:Long=30000,condition:()->Boolean){val end=SystemClock.elapsedRealtime()+ms;while(SystemClock.elapsedRealtime()<end){if(condition())return;SystemClock.sleep(100)};error("Physical wait timed out")}
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel
   scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
   await{vm.state.value.hardware!=null&&vm.state.value.models.size>=3}
   scenario.onActivity{vm.chooseMode(ProcessingMode.STREAM);vm.chooseModel("record3_mobilenetv2_1d_seed42");vm.configure(1,"cpu");vm.streamCondition="Duduk";vm.connectPolar("A8532D21")}
   await{vm.state.value.sensorReady}
   scenario.onActivity{(it.supportFragmentManager.findFragmentById(R.id.nav_host)as NavHostFragment).navController.navigate(R.id.streamFragment)}
   SystemClock.sleep(500)
   val started=SystemClock.elapsedRealtime();val timeline=JSONArray()
   scenario.onActivity{it.findViewById<View>(R.id.start).performClick()}
   assertTrue(device.wait(Until.hasObject(By.text("Bersiap untuk evaluasi")),5000))
   device.takeScreenshot(File(out,"standby.png"))
   var recreated=false
   while(vm.state.value.phase==SessionPhase.PREPARING){
    val s=vm.state.value;assertEquals(0L,s.elapsedMs);assertEquals(0,s.done);assertTrue(s.samples.isEmpty())
    File(ctx.cacheDir,"pending_sessions").walkTopDown().filter{it.name=="raw_ecg.csv"}.forEach{assertTrue(it.readLines().size<=1)}
    timeline.put(JSONObject().put("since_start_ms",SystemClock.elapsedRealtime()-started).put("phase",s.phase.name).put("countdown",s.streamSnapshot?.standbySeconds ?: -1).put("active_ms",s.elapsedMs).put("predictions",s.done))
    if(!recreated&&SystemClock.elapsedRealtime()-started>5000){scenario.recreate();scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]};recreated=true}
    if(SystemClock.elapsedRealtime()-started>35000)error("Preparation exceeded bound")
    SystemClock.sleep(300)
   }
   File(out,"timeline.json").writeText(timeline.toString(2))
   if(vm.state.value.phase!=SessionPhase.RUNNING){
    await(5000){!vm.state.value.busy}
    File(out,"failed_state.json").writeText(JSONObject().put("phase",vm.state.value.phase.name).put("stop_reason",vm.controller.stopReason).put("status",vm.state.value.status).put("sensor_status",vm.state.value.sensorStatus).put("error",vm.state.value.error).toString(2))
    vm.state.value.temporary?.folder?.copyRecursively(File(out,"failed_run"),overwrite=true)
   }
   assertEquals(vm.controller.stopReason,SessionPhase.RUNNING,vm.state.value.phase)
   val readyAfter=SystemClock.elapsedRealtime()-started;assertTrue(readyAfter>=20000);assertTrue(readyAfter<33000)
   await(30000){vm.state.value.done>=7||!vm.state.value.busy}
   device.takeScreenshot(File(out,"active.png"))
   scenario.onActivity{vm.stop("Uji singkat persiapan selesai")}
   await{!vm.state.value.busy&&vm.state.value.temporary!=null}
   val run=vm.state.value.temporary!!;val j=run.json;val p=j.getJSONObject("performance")
   assertEquals("INTERRUPTED",j.getString("status"));assertTrue(p.getDouble("mean_cpu_capacity_percent").isFinite())
   assertEquals(1300,j.getJSONObject("stream").getInt("context_samples"))
   val context=File(run.folder,"context_ecg.csv").readLines().drop(1);val active=File(run.folder,"raw_ecg.csv").readLines().drop(1)
   assertEquals(1300,context.size);assertTrue(active.isNotEmpty());assertTrue(active.first().substringBefore(',').toLong()>context.last().substringBefore(',').toLong())
   val summary=JSONObject().put("physical_sensor",true).put("standby_elapsed_ms",readyAfter).put("rotation_during_standby",recreated).put("model_id",j.getString("model_id")).put("run_id",run.id).put("active_raw_rows",active.size).put("context_rows",context.size).put("status",j.getString("status"))
   scenario.onActivity{vm.saveResult("P02 · Uji standby") {}}
   await{vm.controller.phase==SessionPhase.SAVED}
   val repo=(ctx.applicationContext as EcgApplication).repository
   repo.savedRun(run.id).folder.copyRecursively(File(out,"saved_run"),overwrite=true)
   File(out,"summary.json").writeText(summary.toString(2))
  }
 }
}
