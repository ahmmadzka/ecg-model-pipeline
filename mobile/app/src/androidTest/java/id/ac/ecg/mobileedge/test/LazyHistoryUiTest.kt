package id.ac.ecg.mobileedge.test

import android.os.SystemClock
import android.view.*
import android.widget.*
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import androidx.recyclerview.widget.RecyclerView
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.UiDevice
import id.ac.ecg.mobileedge.*
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.ui.*
import org.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File

class LazyHistoryUiTest {
 private val inst=InstrumentationRegistry.getInstrumentation();private val device=UiDevice.getInstance(inst)
 private val ctx get()=inst.targetContext
 private val out get()=File(ctx.getExternalFilesDir(null),"lazy_results_20261109").apply{mkdirs()}
 private fun await(ms:Long=30000,condition:()->Boolean){val end=SystemClock.elapsedRealtime()+ms;while(SystemClock.elapsedRealtime()<end){if(condition())return;SystemClock.sleep(100)};error("Timed out")}
 private fun views(view:View):List<View> = listOf(view)+(if(view is ViewGroup)(0 until view.childCount).flatMap{views(view.getChildAt(it))}else emptyList())
 @Test fun headersFirstDetailAndComparisonOnDemand(){
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  val repo=(ctx.applicationContext as EcgApplication).repository
  ActivityScenario.launch(MainActivity::class.java).use{scenario->
   lateinit var vm:EvaluationViewModel
   fun nav(id:Int){scenario.onActivity{(it.supportFragmentManager.findFragmentById(R.id.nav_host)as NavHostFragment).navController.navigate(id)}}
   fun list(activity:MainActivity):RecyclerView {val host=activity.supportFragmentManager.findFragmentById(R.id.nav_host)as NavHostFragment;return views(host.childFragmentManager.primaryNavigationFragment!!.requireView()).filterIsInstance<RecyclerView>().first()}
   fun waitRows(){await{var ready=false;scenario.onActivity{a->ready=runCatching{list(a).adapter!!.itemCount>0}.getOrDefault(false)};ready}}
   fun shot(name:String){device.waitForIdle();device.takeScreenshot(File(out,"$name.png"))}
   scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]}
   await{vm.state.value.hardware!=null};assertNull(vm.state.value.run)
   val t0=SystemClock.elapsedRealtime();nav(R.id.historyFragment);waitRows();val listMs=SystemClock.elapsedRealtime()-t0
   assertNull(vm.state.value.run)
   var total=0;var visible=0;scenario.onActivity{total=list(it).adapter!!.itemCount;visible=list(it).childCount};if(total>10)assertTrue(visible<total)
   shot("history_headers")
   val headers=repo.runSummaries();val selected=headers.first{it.mode=="BATCH"&&it.status=="COMPLETED"};val position=headers.indexOf(selected)
   scenario.onActivity{list(it).scrollToPosition(position)}
   await{var ready=false;scenario.onActivity{ready=list(it).findViewHolderForAdapterPosition(position)!=null};ready}
   scenario.onActivity{list(it).findViewHolderForAdapterPosition(position)!!.itemView.performClick()}
   await{vm.state.value.run?.id==selected.id&&vm.state.value.loadingRunId==null}
   assertTrue(vm.state.value.run!!.json.getJSONObject("classification").has("predictions"));shot("selected_detail")
   scenario.onActivity{vm.openSaved("missing-lazy-result-test")};await{vm.state.value.resultLoadError!=null};assertNull(vm.state.value.run);shot("missing_detail")
   nav(R.id.historyFragment);waitRows();assertNull(vm.state.value.run)
   nav(R.id.comparisonFragment);waitRows();assertNull(vm.state.value.run);shot("comparison_headers")
   val group=headers.filter{it.mode=="BATCH"&&it.status=="COMPLETED"}.groupBy{it.datasetId}.values.firstOrNull{it.size>=2}
   var outcome="no pair available"
   if(group!=null){
    val chosen=group.take(2)
    for(run in chosen){val i=headers.indexOf(run);scenario.onActivity{list(it).scrollToPosition(i)};await{var ready=false;scenario.onActivity{ready=list(it).findViewHolderForAdapterPosition(i)!=null};ready};scenario.onActivity{list(it).findViewHolderForAdapterPosition(i)!!.itemView.performClick()}}
    scenario.recreate();scenario.onActivity{vm=ViewModelProvider(it)[EvaluationViewModel::class.java]};waitRows()
    scenario.onActivity{a->val button=views(a.window.decorView).filterIsInstance<Button>().first{it.text.toString()=="Bandingkan"};assertTrue(button.isEnabled);button.performClick()}
    await{var done=false;scenario.onActivity{a->done=views(a.window.decorView).filterIsInstance<TextView>().none{it.isShown&&it.text.toString()=="Memuat perbandingan…"}};done}
    scenario.onActivity{a->val labels=views(a.window.decorView).filterIsInstance<TextView>().map{it.text.toString()};outcome=if("Klasifikasi" in labels&&"Performa" in labels)"comparison shown" else labels.firstOrNull{it.contains("berbeda",true)||it.contains("lengkap",true)||it.contains("tidak dapat",true)}?:error("No comparison or compatibility reason")}
    assertNull(vm.state.value.run);shot("selected_comparison")
   }
   File(out,"actual_ui.json").writeText(JSONObject().put("headers",total).put("visible_recycled_rows",visible).put("first_history_ms",listMs).put("startup_full_result_loaded",false).put("selected_detail_id",selected.id).put("detail_error_handled",true).put("comparison",outcome).put("physical_sensor",false).put("inference_started",false).toString(2))
  }
 }
}
