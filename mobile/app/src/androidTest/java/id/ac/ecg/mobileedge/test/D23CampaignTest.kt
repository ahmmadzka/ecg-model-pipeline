package id.ac.ecg.mobileedge.test
import android.net.Uri
import android.content.Intent
import android.content.IntentFilter
import android.os.PowerManager
import android.view.WindowManager
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.UiDevice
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
import java.io.File
import kotlin.math.abs

class D23CampaignTest {
 private val inst=InstrumentationRegistry.getInstrumentation();private val ctx get()=inst.targetContext
 private val root get()=File(ctx.getExternalFilesDir(null),"d23_phone_targets_20261105").apply{mkdirs()}
 private val device get()=UiDevice.getInstance(inst)
 private fun write(p:File,j:JSONObject){p.parentFile!!.mkdirs();val tmp=File(p.parentFile,p.name+".writing");tmp.writeText(j.toString(2));check(tmp.renameTo(p))}
 @Test fun importInputs()=runBlocking {
  val repo=EvaluationRepository(ctx)
  for(p in File(root,"packages").listFiles().orEmpty().filter{it.name.endsWith(".zip")}.sortedBy{it.name})repo.importPackage(Uri.fromFile(p),p.name.startsWith("model_"))
  write(File(root,"IMPORT_RECEIPT.json"),JSONObject().put("status","PASS").put("models",JSONArray(repo.modelItems().filter{it.id.startsWith("d23_")}.map{it.id})).put("datasets",JSONArray(repo.datasetItems().filter{it.id.startsWith("d23_")}.map{it.id})))
 }
 @Test fun windowContract(){
  check(D23Profile.starts(1000)==listOf(0));check(D23Profile.starts(1001)==listOf(0,1));check(D23Profile.starts(1999)==listOf(0,999));check(D23Profile.starts(2000)==listOf(0,1000));check(D23Profile.starts(2500)==listOf(0,1000,1500))
  check(runCatching{D23Profile.starts(999)}.isFailure)
  val labels=listOf(LabelRow("a",0,"Normal"),LabelRow("b",1,"LBBB"),LabelRow("c",2,"RBBB"));val p=listOf(doubleArrayOf(.8,.1,.1),doubleArrayOf(.1,.8,.1),doubleArrayOf(.1,.1,.8));val m=D23Classification.compute(labels,p,listOf("Normal","LBBB","RBBB"));check(m.getDouble("macro_f1")==1.0);check(m.getDouble("macro_AUROC")==1.0);check(abs(m.getDouble("ECE")-.2)<1e-10)
  val repo=EvaluationRepository(ctx);val model=repo.modelItems().first{D23Profile.selected(it)};val dataset=repo.datasetItems().first{it.metadata.optString("inference_profile")==D23Profile.ID};check(compatibility(model,dataset)==null)
  val wrong=DatasetItem(dataset.id,dataset.folder,JSONObject(dataset.metadata.toString()).put("statistics_sha256","0".repeat(64)));check(compatibility(model,wrong)!=null)
  val unknown=DatasetItem(dataset.id,dataset.folder,JSONObject(dataset.metadata.toString()).put("inference_profile","unknown"));check(compatibility(model,unknown)!=null)
  write(File(root,"WINDOW_METRIC_TEST.json"),JSONObject().put("status","PASS").put("lengths",JSONArray(listOf(1000,1001,1999,2000,2500))).put("reset_per_window",true))
 }
 @Test fun fixtureAggregation(){
  val out=File(root,"evidence/acceptance_ui_synthetic");val result=JSONObject(File(out,"run_result.json").readText());val repo=EvaluationRepository(ctx);val model=repo.modelItems().single{it.id==result.getString("model_id")};val dataset=repo.datasetItems().single{it.id==result.getString("dataset_id")};check(dataset.metadata.getBoolean("fixture"))
  val expectedStarts=listOf(listOf(0),listOf(0,1),listOf(0,999),listOf(0,1000),listOf(0,1000,1500));val rows=result.getJSONObject("classification").getJSONArray("predictions")
  dataset.openReader().use{reader->TfliteSession(File(model.folder,"model.tflite"),model.metadata,4,"cpu").use{session->
   for(i in 0..4){val x=reader.sample(i);val p=expectedStarts[i].map{s->session.invoke(x.copyOfRange(s,s+1000))};val q=rows.getJSONObject(i).getJSONArray("probabilities");for(c in 0..2)check(abs(p.map{it[c]}.average()-q.getDouble(c))<=1e-6){"Window mean/tail aggregation differs"}}
  }}
  write(File(root,"FIXTURE_AGGREGATION_ACCEPTANCE.json"),JSONObject().put("status","PASS").put("fixture_only",true).put("independent_literal_tail_starts",true))
 }
 @Test fun syntheticInputs(){
  val models=EvaluationRepository(ctx).modelItems().filter{D23Profile.selected(it)};check(models.size==15)
  for(model in models)TfliteSession(File(model.folder,"model.tflite"),model.metadata,4,"cpu").use{session->
   val a=FloatArray(1000);val b=FloatArray(1000){1f};val first=session.invoke(a);session.invoke(b);val again=session.invoke(a);check(first.indices.maxOf{abs(first[it]-again[it])}<=1e-6)
   for(x in listOf(a,b,FloatArray(1000){kotlin.math.sin(it*.023).toFloat()})){val q=session.invoke(x);check(q.size==3 && q.all{it.isFinite() && it>=0} && abs(q.sum()-1)<1e-5)}
  }
  write(File(root,"SYNTHETIC_PHONE_ACCEPTANCE.json"),JSONObject().put("status","PASS").put("models",models.size).put("cases","zero/constant/sinusoid and A-B-A"))
 }
 @Test fun executeJob(){
  val id=InstrumentationRegistry.getArguments().getString("job")?:error("job required");check(id.matches(Regex("[A-Za-z0-9_-]+")))
  val job=JSONObject(File(root,"jobs/$id.json").readText());val out=File(root,"evidence/$id").apply{mkdirs()}
  if(File(out,"COMPLETE.json").exists())return
  write(File(out,"STARTED.json"),JSONObject().put("job",job).put("time",System.currentTimeMillis()))
  device.wakeUp();device.executeShellCommand("wm dismiss-keyguard")
  try{
   ActivityScenario.launch(MainActivity::class.java).use{scenario->
    lateinit var vm:EvaluationViewModel
    scenario.onActivity{a->a.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);vm=ViewModelProvider(a)[EvaluationViewModel::class.java];(a.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(R.id.evaluateFragment)}
    val until=System.currentTimeMillis()+60000;while(vm.state.value.hardware==null && System.currentTimeMillis()<until)Thread.sleep(100);check(vm.state.value.hardware!=null)
    val repo=EvaluationRepository(ctx);val model=repo.modelItems().single{it.id==job.getString("model")};val dataset=repo.datasetItems().single{it.id==job.getString("dataset")};check(compatibility(model,dataset)==null)
    var result:JSONObject
    if(job.getString("purpose")=="full"){
     scenario.onActivity{vm.chooseModel(model.id);vm.chooseDataset(dataset.id);vm.configure(job.getInt("threads"),"cpu");vm.start()}
     val began=System.currentTimeMillis()+10000;while(!vm.state.value.busy && vm.state.value.temporary==null && System.currentTimeMillis()<began)Thread.sleep(100)
     var lastCapture=0L
     while(vm.state.value.busy){
      Thread.sleep(1000);val s=vm.state.value;write(File(out,"PROGRESS.json"),JSONObject().put("done",s.done).put("total",s.total).put("phase",s.phase.name).put("time",System.currentTimeMillis()))
      if(System.currentTimeMillis()-lastCapture>=60000){lastCapture=System.currentTimeMillis();device.takeScreenshot(File(out,"progress.png"))}
     }
     val temporary=vm.state.value.temporary?:error(vm.state.value.error?:"No batch result");result=temporary.json
     write(File(out,"run_result.json"),result)
     if(result.getString("status")!="COMPLETED"){temporary.folder.copyRecursively(File(out,"partial"),false);scenario.onActivity{vm.discardResult{}};error("Interrupted: "+result.optString("stop_reason"))}
     val saved=java.util.concurrent.atomic.AtomicBoolean(false);scenario.onActivity{vm.saveResult("D23_$id"){saved.set(true)}};while(!saved.get()){Thread.sleep(100);check(vm.state.value.error==null){vm.state.value.error!!}}
     val run=vm.state.value.run!!;run.folder.copyRecursively(File(out,"saved"),false);result=run.json;write(File(out,"run_result.json"),result);scenario.onActivity{a->(a.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(R.id.resultsFragment)};Thread.sleep(1000);device.takeScreenshot(File(out,"result.png"));repeat(2){k->device.swipe(device.displayWidth/2,device.displayHeight*4/5,device.displayWidth/2,device.displayHeight/4,25);Thread.sleep(500);device.takeScreenshot(File(out,"result_detail_${k+1}.png"))}
    }else{
     val controller=EvaluationSessionController();controller.begin();if(job.optBoolean("simulate_stop"))controller.stop("acceptance_simulated_stop")
     result=runBlocking{D23BatchEvaluator(ctx,null,vm.state.value.hardware,null,controller).evaluate(model,dataset,job.getInt("threads"),"cpu",ctx.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))!!.getIntExtra("level",-1)){done,total,_->write(File(out,"PROGRESS.json"),JSONObject().put("done",done).put("total",total).put("time",System.currentTimeMillis()))}}
     write(File(out,"run_result.json"),result);if(job.optBoolean("simulate_stop")){check(result.getString("status")=="INTERRUPTED");check(result.getJSONObject("classification").getInt("records")==0);write(File(out,"INTERRUPTION_ACCEPTANCE.json"),JSONObject().put("status","PASS").put("partial_preserved",true).put("not_complete",true));return@use};check(result.getString("status")=="COMPLETED"){result.optString("stop_reason")}
    }
    check(result.getJSONObject("classification").getInt("records")==dataset.count)
    if(job.getString("purpose")=="gate"){
     val ref=JSONObject(File(root,"references/${model.id}.json").readText());val rows=result.getJSONObject("classification").getJSONArray("predictions");var delta=0.0;var agreed=0
     for(i in 0 until rows.length()){val row=rows.getJSONObject(i);val p=row.getJSONArray("probabilities");val q=ref.getJSONArray(row.getString("record_id"));for(c in 0..2)delta=maxOf(delta,abs(p.getDouble(c)-q.getDouble(c)));if((0..2).maxBy{p.getDouble(it)}==(0..2).maxBy{q.getDouble(it)})agreed++}
     val agreement=agreed.toDouble()/dataset.count;write(File(out,"PARITY.json"),JSONObject().put("maxabs",delta).put("argmax_agreement",agreement).put("records",rows.length()));check(delta<=.005 && agreement>=.995){"Source parity failed: $delta / $agreement"}
     dataset.openReader().use{reader->TfliteSession(File(model.folder,"model.tflite"),model.metadata,job.getInt("threads"),"cpu").use{session->val a=session.invoke(reader.sample(0));session.invoke(reader.sample(1));val again=session.invoke(reader.sample(0));check(a.indices.maxOf{abs(a[it]-again[it])}<=1e-6){"Android A-B-A state leak"};for(x in listOf(FloatArray(1000),FloatArray(1000){1f},FloatArray(1000){kotlin.math.sin(it*.023).toFloat()})){val q=session.invoke(x);check(q.size==3 && q.all{it.isFinite() && it>=0} && abs(q.sum()-1)<1e-5){"Synthetic probability contract"}}}}
    }
    write(File(out,"COMPLETE.json"),JSONObject().put("status","COMPLETE").put("job_id",id).put("model_hash",model.metadata.getString("sha256")).put("dataset_hash",dataset.metadata.getString("sha256")).put("records",dataset.count).put("run_id",result.getString("run_id")).put("time",System.currentTimeMillis()))
   }
  }catch(e:Throwable){write(File(out,"ERROR.json"),JSONObject().put("error",e.toString()).put("time",System.currentTimeMillis()));throw e}
 }
}
