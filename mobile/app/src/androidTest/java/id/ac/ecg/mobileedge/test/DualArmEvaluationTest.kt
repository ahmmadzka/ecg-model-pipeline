package id.ac.ecg.mobileedge.test

import android.content.Intent
import android.content.IntentFilter
import android.os.PowerManager
import android.os.SystemClock
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.UiDevice
import id.ac.ecg.mobileedge.data.*
import org.json.JSONObject
import org.json.JSONArray
import org.junit.Test
import java.io.File
import kotlin.math.abs

/** Production reader/interpreter, isolated evidence only; never edits the user's catalogue. */
class DualArmEvaluationTest {
 @Test fun auditCatalogueAfter() {
  val ctx=InstrumentationRegistry.getInstrumentation().targetContext
  val root=File(ctx.getExternalFilesDir(null),"dual_eval_20261026")
  val before=JSONObject(File(root,"evidence/A_resnet18_1d_internal/PRESERVATION_BEFORE.json").readText())
  val after=ctx.filesDir.walkTopDown().filter{it.isFile}.associate{it.relativeTo(ctx.filesDir).path to sha256(it)}
  val keys=before.keys().asSequence().toList();val changed=keys.filter{after[it]!=before.getString(it)}
  val removed=keys.filter{!after.containsKey(it)};val added=after.keys.filter{!before.has(it)}
  val catalogueChanged=changed.filter{it.startsWith("models/")||it.startsWith("datasets/")||it.startsWith("runs/")}
  val ok=catalogueChanged.isEmpty()&&removed.isEmpty()
  File(root,"PHONE_CATALOGUE_AUDIT.json").writeText(JSONObject().put("catalogue_and_saved_results_unchanged",ok).put("strict_all_private_files_unchanged",changed.isEmpty()&&added.isEmpty()).put("changed",JSONArray(changed)).put("removed",JSONArray(removed)).put("added",JSONArray(added)).put("checked_baseline_files",keys.size).put("scope","Read-only hash audit; does not invoke model, modify catalogue, or excuse unrelated changed user files").toString(2))
  require(ok){"Catalogue or saved results changed"}
 }
 @Test fun evaluateLockedCheckpoint() {
  val inst=InstrumentationRegistry.getInstrumentation();val ctx=inst.targetContext
  val args=InstrumentationRegistry.getArguments();val root=File(ctx.getExternalFilesDir(null),"dual_eval_20261026")
  val job=JSONObject(File(root,"inputs/${args.getString("job")}/job.json").readText())
  val out=File(root,"evidence/${job.getString("id")}").apply{mkdirs()}
  val deadline=args.getString("deadlineMillis")!!.toLong();val device=UiDevice.getInstance(inst)
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  fun snapshot()=ctx.filesDir.walkTopDown().filter{it.isFile}.associate{it.relativeTo(ctx.filesDir).path to sha256(it)}
  val before=snapshot();File(out,"PRESERVATION_BEFORE.json").writeText(JSONObject(before).toString())
  fun safe():Boolean {
   val b=ctx.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))
   val t=b?.getIntExtra("temperature",Int.MAX_VALUE)?:Int.MAX_VALUE
   return t<=380 && ctx.getSystemService(PowerManager::class.java).currentThermalStatus<PowerManager.THERMAL_STATUS_MODERATE
  }
  fun waitSafe():Boolean {
   if(safe())return System.currentTimeMillis()<deadline-15000
   var stable=0L
   while(System.currentTimeMillis()<deadline-15000){
    if(safe()){if(stable==0L)stable=SystemClock.elapsedRealtime();if(SystemClock.elapsedRealtime()-stable>=120000)return true}else stable=0
    SystemClock.sleep(1000)
   };return false
  }
  val modelFolder=File(root,job.getString("model_dir"));val meta=JSONObject(File(modelFolder,"model_metadata.json").readText())
  verifyHash(meta.getString("sha256"),sha256(File(modelFolder,"model.tflite")))
  var gate=false
  try {
   TfliteSession(File(modelFolder,"model.tflite"),meta,4,"cpu").use { session ->
    session.verifyShapeAndType();val sets=job.getJSONArray("datasets")
    for(si in 0 until sets.length()) {
     val spec=sets.getJSONObject(si);val stage=spec.getString("stage")
     if(stage!="source_validation" && !gate)break
     if(!waitSafe())break
     val folder=File(root,spec.getString("folder"));val dm=JSONObject(File(folder,"dataset_metadata.json").readText())
     val ds=DatasetItem(dm.getString("dataset_id"),folder,dm)
     verifyHash(dm.getString("sha256"),ds.actualHash());require(ds.classes==meta.classes())
     val labels=Csv.labels(File(folder,"labels.csv"),ds.classes,ds.count)
     val refs=JSONObject(File(folder,spec.getString("reference")).readText())
     var count=0;var agreement=0;var compared=0;var delta=0.0;var stopped=false
     ds.openReader().use { reader ->
      repeat(50){if(waitSafe())session.invoke(reader.sample(0))else stopped=true}
      File(out,"${stage}_predictions.jsonl").bufferedWriter().use { writer ->
       for(i in 0 until reader.count) {
        if(stopped || !waitSafe()){stopped=true;break}
        val p=session.invoke(reader.sample(i));require(p.size==ds.classes.size && p.all{it.isFinite()})
        val row=labels[i];val pred=p.indices.maxBy{p[it]}
        if(refs.has(row.id)){
         val q=refs.getJSONArray(row.id);require(q.length()==p.size)
         delta=maxOf(delta,p.indices.maxOf{abs(p[it]-q.getDouble(it))});if(pred==(0 until q.length()).maxBy{q.getDouble(it)})agreement++;compared++
        }
        writer.write(JSONObject().put("record_id",row.id).put("true_index",row.index).put("predicted_index",pred).put("probabilities",JSONArray(p.toList())).toString());writer.newLine();count++
        if(count%50==0){writer.flush();File(out,"PROGRESS.json").writeText(JSONObject().put("stage",stage).put("processed",count).put("expected",reader.count).toString())}
       }
      }
     }
     val complete=count==ds.count
     val pass=complete && compared==count && delta<=.005 && agreement.toDouble()/maxOf(1,compared)>=.995
     val b=ctx.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))
     File(out,"${stage}_status.json").writeText(JSONObject().put("processed",count).put("expected",ds.count).put("complete",complete).put("compared",compared).put("maxabs",delta).put("agreement",agreement.toDouble()/maxOf(1,compared)).put("source_gate_pass",pass).put("model_sha256",meta.getString("sha256")).put("threads",4).put("runtime",org.tensorflow.lite.TensorFlowLite.runtimeVersion()).put("temperature_c",(b?.getIntExtra("temperature",Int.MIN_VALUE)?:Int.MIN_VALUE)/10.0).put("charging",b?.getIntExtra("plugged",-1)).put("scope","production TfliteSession + production full-record reader; isolated instrumentation; no UI benchmark").toString(2))
     if(stage=="source_validation"){gate=pass;if(!gate)break}
    }
   }
  } finally {
   val after=snapshot();File(out,"PRESERVATION_AFTER.json").writeText(JSONObject().put("unchanged",before==after).put("files",after.size).toString());require(before==after){"Existing private files changed"}
  }
 }
}
