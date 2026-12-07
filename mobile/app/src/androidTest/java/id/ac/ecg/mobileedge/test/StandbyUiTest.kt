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
import id.ac.ecg.mobileedge.stream.*
import kotlinx.coroutines.flow.MutableStateFlow
import org.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.security.MessageDigest

class StandbyUiTest {
 private val inst=InstrumentationRegistry.getInstrumentation();private val ctx get()=inst.targetContext
 private val device=UiDevice.getInstance(inst)
 private val out get()=File(ctx.getExternalFilesDir(null),"standby6_evidence").apply{mkdirs()}
 private fun hash(f:File)=MessageDigest.getInstance("SHA-256").let{d->f.inputStream().use{input->val b=ByteArray(65536);while(true){val n=input.read(b);if(n<0)break;d.update(b,0,n)}};d.digest().joinToString(""){"%02x".format(it)}}
 @Test fun snapshotBefore(){val f=File(out,"before.json");check(!f.exists());val j=JSONObject();for(kind in listOf("models","datasets","runs"))File(ctx.filesDir,kind).walkTopDown().filter{it.isFile}.forEach{j.put(it.relativeTo(ctx.filesDir).invariantSeparatorsPath,hash(it))};check(j.length()>0);f.writeText(j.toString(2))}
 @Test fun verifyPreserved(){val j=JSONObject(File(out,"before.json").readText());j.keys().forEach{k->assertEquals(k,j.getString(k),hash(File(ctx.filesDir,k)))};File(out,"preserved.json").writeText(JSONObject().put("unchanged_files",j.length()).toString())}
 private fun views(v:View):List<View> = listOf(v)+(if(v is ViewGroup)(0 until v.childCount).flatMap{views(v.getChildAt(it))}else emptyList())
 @Test fun layoutAndStandbyFixture(){
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel
   scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
   SystemClock.sleep(1500)
   fun nav(id:Int){scenario.onActivity{(it.supportFragmentManager.findFragmentById(R.id.nav_host)as NavHostFragment).navController.navigate(id)};SystemClock.sleep(500)}
   fun shot(name:String){device.takeScreenshot(File(out,"$name.png"))}
   shot("mode")
   nav(R.id.evaluateFragment)
   scenario.onActivity{a->assertEquals(a.getColor(R.color.batch),a.findViewById<com.google.android.material.button.MaterialButton>(R.id.start).backgroundTintList!!.defaultColor)}
   shot("batch_configuration")
   nav(R.id.streamFragment);shot("stream_configuration")
   scenario.onActivity{it.findViewById<View>(R.id.pairPolar).performClick()}
   assertTrue(device.wait(Until.hasObject(By.text("Selesai")),10000));SystemClock.sleep(500);shot("pairing_portrait")
   val done=device.findObject(By.text("Selesai"))!!;assertTrue(done.visibleBounds.bottom<=device.displayHeight);done.click()
   // UI-only fixture: no Bluetooth stream and no interpreter invoke.
   @Suppress("UNCHECKED_CAST") val field=EvaluationViewModel::class.java.getDeclaredField("mutable").apply{isAccessible=true}
   @Suppress("UNCHECKED_CAST") val state=field.get(vm) as MutableStateFlow<UiState>
   for(condition in StreamCondition.entries){
    scenario.onActivity{vm.streamCondition=condition.label;state.value=state.value.copy(phase=SessionPhase.PREPARING,streamSnapshot=StreamSnapshot("Bersiap",0,0,0,0,0,null,null,null,emptyMap(),12));StreamStandbyDialog().showNow(it.supportFragmentManager,"standby_fixture")}
    assertTrue(device.wait(Until.hasObject(By.text(condition.instruction)),5000));shot("standby_${condition.name.lowercase()}")
    scenario.onActivity{state.value=state.value.copy(phase=SessionPhase.RUNNING)}
    assertTrue(device.wait(Until.gone(By.text("Bersiap untuk evaluasi")),5000))
   }
   scenario.onActivity{vm.chooseMode(ProcessingMode.STREAM);vm.controller.begin();state.value=state.value.copy(mode=ProcessingMode.STREAM,phase=SessionPhase.PREPARING,busy=true)}
   nav(R.id.processFragment)
   assertTrue(device.wait(Until.hasObject(By.text("Bersiap untuk evaluasi")),5000));shot("standby_navigation")
   scenario.recreate();SystemClock.sleep(600)
   scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java];assertEquals(1,it.supportFragmentManager.fragments.filterIsInstance<NavHostFragment>().first().childFragmentManager.fragments.filterIsInstance<StreamStandbyDialog>().size)}
   assertTrue(device.wait(Until.hasObject(By.text("Bersiap untuk evaluasi")),5000));shot("standby_rotated_fixture")
   @Suppress("UNCHECKED_CAST") val restored=field.get(vm) as MutableStateFlow<UiState>
   scenario.onActivity{vm.controller.stop("UI_FIXTURE");vm.controller.finish();restored.value=restored.value.copy(phase=SessionPhase.INTERRUPTED,busy=false);vm.controller.discard()}
   assertTrue(device.wait(Until.gone(By.text("Bersiap untuk evaluasi")),5000))
   scenario.onActivity{restored.value=restored.value.copy(phase=SessionPhase.IDLE)}
  }
  File(out,"ui_fixture.json").writeText(JSONObject().put("physical_sensor",false).put("conditions",6).put("standby_auto_dismiss",true).toString(2))
 }
}
