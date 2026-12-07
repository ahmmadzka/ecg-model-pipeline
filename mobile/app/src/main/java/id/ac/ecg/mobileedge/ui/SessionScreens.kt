package id.ac.ecg.mobileedge.ui

import android.os.Bundle
import android.graphics.Typeface
import android.text.InputFilter
import android.view.*
import android.widget.*
import androidx.activity.addCallback
import androidx.core.view.doOnAttach
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.*
import androidx.navigation.fragment.findNavController
import com.google.android.material.card.MaterialCardView
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.*
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.util.Locale

class ProcessFragment:Fragment(){
 private val vm:EvaluationViewModel by activityViewModels()
 private var render:Job?=null
 override fun onDestroyView(){render?.cancel();super.onDestroyView()}
 override fun onCreateView(inflater:LayoutInflater,container:ViewGroup?,savedInstanceState:Bundle?):View{
  val ctx=requireContext();val stream=vm.state.value.mode==ProcessingMode.STREAM;val accent=if(stream)R.color.stream else R.color.batch
  val frame=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL}
  val (scroll,body)=screen(if(stream)"Stream Polar H10" else "Batch Processing");frame.addView(scroll,LinearLayout.LayoutParams(-1,0,1f))
  val badge=body.label("Menyiapkan model",13f).apply{setTextColor(ctx.tone(accent));setTypeface(typeface,Typeface.BOLD)}
  val identity=body.label("",12f)
  val ecg=body.card("ECG",accent);val wave=WavePanel(ctx).apply{accentColor=ctx.tone(accent);streamMode=stream};ecg.addView(wave);wave.onSelect={vm.preview(it)}
  val progressText=ecg.label("",12f)
  val progress=ProgressBar(ctx,null,android.R.attr.progressBarStyleHorizontal).apply{progressTintList=android.content.res.ColorStateList.valueOf(ctx.tone(accent));indeterminateTintList=progressTintList};ecg.addView(progress,LinearLayout.LayoutParams(-1,ctx.dp(5)))
  val session=body.card("Ringkasan sesi",accent)
  val time=MetricTile(ctx,"Durasi");val count=MetricTile(ctx,if(stream)"Jendela" else "Akurasi sementara",accent)
  val correct=MetricTile(ctx,if(stream)"Sampel" else "Prediksi benar");val wrong=MetricTile(ctx,if(stream)"Probabilitas kelas terpilih" else "Prediksi salah",if(stream)accent else R.color.error)
  val f1=MetricTile(ctx,if(stream)"Baterai sensor" else "Macro-F1 sementara",accent);val last=MetricTile(ctx,if(stream)"BPM · Polar HR" else "Probabilitas kelas terpilih")
  listOf(time,count,correct,wrong,f1,last).forEach{it.minimumHeight=ctx.dp(72);it.setPadding(ctx.dp(8),ctx.dp(8),ctx.dp(8),ctx.dp(8));it.value.textSize=20f}
  if(stream)session.metricRows(time,count,wrong,correct,f1,last,columns=3)else session.metricRows(time,count,f1,correct,wrong,last,columns=3)
  val continuity=if(stream)session.label("",12f)else null
  val performance=body.card("Performa",accent);val resourceCaption=performance.label("Langsung",12f)
  val cpuValue=MetricTile(ctx,"CPU",accent);val ramValue=MetricTile(ctx,"RAM PSS",accent);performance.metricRows(cpuValue,ramValue)
  val charts=LinearLayout(ctx).apply{orientation=LinearLayout.HORIZONTAL};performance.addView(charts)
  val cpu=MeasurementChartView(ctx).apply{lineColor=ctx.tone(accent)};charts.addView(cpu,LinearLayout.LayoutParams(0,ctx.dp(110),1f))
  val ram=MeasurementChartView(ctx).apply{lineColor=ctx.tone(accent)};charts.addView(ram,LinearLayout.LayoutParams(0,ctx.dp(110),1f))
  val detail=body.label("Detail sesi",13f).apply{minHeight=ctx.dp(48);gravity=Gravity.CENTER;setTextColor(ctx.tone(R.color.text));isClickable=true;isFocusable=true}
  detail.setOnClickListener{
   val s=vm.state.value
   val text=buildString{appendLine(modelTitle(s.modelId.orEmpty()));appendLine(if(stream)"Polar H10" else datasetTitle(s.datasetId.orEmpty()));appendLine("${s.delegate.uppercase()} · ${s.threads} thread")
    if(stream){appendLine("Bersiap 20–30 s · aktif 300 s");appendLine("Jendela 10 s · interval 2 s");append("ECG dada; tanpa label aktual.")}else append("Prediksi berlaku untuk satu rekaman.")}
   BlurDialogBuilder(ctx).setTitle("Detail sesi").setMessage(text).setPositiveButton("Tutup",null).show()
  }
  val footer=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;setPadding(ctx.dp(20),ctx.dp(6),ctx.dp(20),ctx.dp(10));setBackgroundColor(ctx.tone(R.color.bg))};frame.addView(footer)
  fun home(){findNavController().popBackStack(R.id.modeFragment,false)}
  val stop=footer.action("Hentikan evaluasi"){confirm("Hentikan evaluasi?"){vm.stop()}}
  val save=footer.action("Simpan Hasil",true,accent){
   vm.defaultResultName{default->if(isAdded&&vm.state.value.temporary!=null){
    val input=EditText(ctx).apply{hint=default;contentDescription="Nama hasil";inputType=android.text.InputType.TYPE_CLASS_TEXT;isSingleLine=false;maxLines=2;filters=arrayOf(InputFilter.LengthFilter(60));textSize=16f;setTextColor(ctx.tone(R.color.text));setHintTextColor(ctx.tone(R.color.muted));minHeight=ctx.dp(56);setPadding(ctx.dp(16),ctx.dp(12),ctx.dp(16),ctx.dp(12));rounded(ctx.tone(R.color.card_alt),16,ctx.tone(R.color.border))}
    val content=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;setPadding(ctx.dp(24),ctx.dp(8),ctx.dp(24),ctx.dp(8));label("Nama hasil (opsional)",12f);addView(input,LinearLayout.LayoutParams(-1,-2))}
    val dialog=BlurDialogBuilder(ctx).setTitle("Simpan hasil").setView(content).setNegativeButton("Batal",null).setPositiveButton("Simpan",null).create()
    dialog.setOnShowListener{dialog.getButton(-1).setOnClickListener{val name=input.text.toString().trim();dialog.dismiss();vm.saveResult(name){home()}}};dialog.show()
   }}
  }
  val discard=footer.action("Buang hasil"){confirm("Buang hasil ini?"){vm.discardResult{home()}}}
  frame.doOnAttach{
   requireActivity().onBackPressedDispatcher.addCallback(viewLifecycleOwner){if(vm.controller.active)confirm("Hentikan evaluasi?"){vm.stop()}else if(vm.controller.unresolved)confirm("Buang hasil ini?"){vm.discardResult{home()}}else findNavController().popBackStack()}
   render=viewLifecycleOwner.lifecycleScope.launch{viewLifecycleOwner.repeatOnLifecycle(Lifecycle.State.STARTED){vm.state.collect{s->
    if(stream && s.phase==SessionPhase.PREPARING){frame.post{
     if(isAdded && vm.state.value.phase==SessionPhase.PREPARING && vm.controller.stopReason==null && !parentFragmentManager.isStateSaved && parentFragmentManager.findFragmentByTag("stream_standby")==null)StreamStandbyDialog().show(parentFragmentManager,"stream_standby")
    }}
    badge.text=when(s.phase){SessionPhase.PREPARING->if(stream&&s.streamSnapshot!=null)s.streamSnapshot.phase else "Menyiapkan model";SessionPhase.RUNNING->if(stream)"Pengamatan aktif" else "Evaluasi berjalan";SessionPhase.COMPLETED->"Evaluasi selesai";SessionPhase.INTERRUPTED->"Evaluasi dihentikan";SessionPhase.FAILED->"Evaluasi gagal";else->"Sesi evaluasi"}
    wave.show(s.wave,s.busy,s.waveMessage)
    time.value.text=duration(s.elapsedMs)
    if(stream){val snap=s.streamSnapshot;identity.text="${modelTitle(s.modelId.orEmpty())}\n${vm.streamCondition} · ${s.delegate.uppercase()} ${s.threads} thread"
     count.value.text=s.done.toString();correct.value.text=snap?.samples?.toString()?:"—";wrong.value.text=pct(s.confidence);f1.value.text=s.sensorBattery?.let{"$it%"}?:"—";last.value.text=vm.polar.heartRate?.toString()?:"—"
     continuity?.text="${s.sensorStatus}\nGap ${snap?.gaps?:0} · Slot terlewat ${snap?.skipped?:0}"
     progressText.text="${s.done}/150 slot selesai · ${s.elapsedMs/1000}/300 s aktif"
     progress.isIndeterminate=vm.controller.phase==SessionPhase.PREPARING;progress.max=300;progress.progress=(s.elapsedMs/1000).toInt().coerceAtMost(300)
    }else{identity.text="${modelTitle(s.modelId.orEmpty())}\n${datasetTitle(s.datasetId.orEmpty())}"
     val complete=s.phase==SessionPhase.COMPLETED
     count.label.text=if(complete)"Akurasi" else "Akurasi sementara"
     f1.label.text=if(complete)"Macro-F1" else "Macro-F1 sementara"
     count.value.text=pct(if(s.observedProcessed==0)null else s.correct.toDouble()/s.observedProcessed);correct.value.text=s.correct.toString();wrong.value.text=(s.observedProcessed-s.correct).toString();f1.value.text=pct(s.macroF1);last.value.text=pct(s.confidence)
     progressText.text="${s.done} / ${s.total} rekaman";progress.isIndeterminate=vm.controller.phase==SessionPhase.PREPARING;progress.max=s.total.coerceAtLeast(1);progress.progress=s.done
    }
    val p=s.temporary?.json?.optJSONObject("performance")
    val cv=if(s.busy)s.samples.lastOrNull()?.cpuCapacityPercent else p?.optDouble("mean_cpu_capacity_percent",Double.NaN)
    val rv=if(s.busy)s.samples.lastOrNull()?.pssMib else p?.optDouble("mean_ram_mb",Double.NaN)
    fun number(v:Double?,unit:String)=if(v!=null&&v.isFinite())"%.1f %s".format(Locale.US,v,unit)else "—"
    cpuValue.value.text=number(cv,"%");ramValue.value.text=number(rv,"MiB");resourceCaption.text=if(s.busy)"Langsung" else "Rata-rata sesi"
    cpu.show("CPU","%",s.samples.mapNotNull{it.cpuCapacityPercent?.let{v->it.elapsedMs to v}},100.0);ram.show("RAM PSS","MiB",s.samples.map{it.elapsedMs to it.pssMib})
    stop.visibility=if(vm.controller.active)View.VISIBLE else View.GONE;save.visibility=if(!vm.controller.active&&s.temporary!=null)View.VISIBLE else View.GONE;discard.visibility=if(!vm.controller.active)View.VISIBLE else View.GONE
    save.isEnabled=!s.busy;discard.isEnabled=!s.busy
    s.error?.let{vm.clearError();BlurDialogBuilder(ctx).setTitle("Sesi berhenti").setMessage(it).setPositiveButton("Tutup",null).show()}
   }}}
  }
  return frame
 }
}

class HistoryFragment:Fragment(){
 private val vm:EvaluationViewModel by activityViewModels()
 private var rowsJob:Job?=null
 override fun onDestroyView(){rowsJob?.cancel();super.onDestroyView()}
 override fun onCreateView(inflater:LayoutInflater,container:ViewGroup?,savedInstanceState:Bundle?):View{
  vm.releaseSavedDetail()
  val ctx=requireContext();val frame=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;setPadding(ctx.dp(20),ctx.dp(16),ctx.dp(20),0)}
  frame.label("Hasil",28f)
  frame.action("Komparasi hasil",true){findNavController().navigate(R.id.comparisonFragment)}
  val status=frame.label("Memuat riwayat…",14f)
  val adapter=RunSummaryAdapter(open={run->vm.openSaved(run.id);findNavController().navigate(R.id.resultsFragment)})
  frame.addView(androidx.recyclerview.widget.RecyclerView(ctx).apply{
   layoutManager=androidx.recyclerview.widget.LinearLayoutManager(ctx);this.adapter=adapter
   clipToPadding=false;setPadding(0,ctx.dp(8),0,ctx.dp(16))
  },LinearLayout.LayoutParams(-1,0,1f))
  rowsJob=vm.savedRuns({runs->status.text=if(runs.isEmpty())"Belum ada hasil tersimpan." else "${runs.size} hasil";adapter.submitList(runs)},
   {message->status.text="Riwayat tidak dapat dibaca: $message"})
  return frame
 }
}

class ComparisonFragment:Fragment(){
 private val vm:EvaluationViewModel by activityViewModels()
 private val selectedIds=linkedSetOf<String>();private var showing=false
 private var rowsJob:Job?=null;private var comparisonJob:Job?=null
 override fun onDestroyView(){rowsJob?.cancel();comparisonJob?.cancel();super.onDestroyView()}
 override fun onSaveInstanceState(outState:Bundle){outState.putStringArrayList("selected",ArrayList(selectedIds));outState.putBoolean("showing",showing);super.onSaveInstanceState(outState)}
 override fun onCreateView(inflater:LayoutInflater,container:ViewGroup?,savedInstanceState:Bundle?):View{
  vm.releaseSavedDetail()
  savedInstanceState?.getStringArrayList("selected")?.let{selectedIds.clear();selectedIds.addAll(it)};showing=savedInstanceState?.getBoolean("showing")?:showing
  val ctx=requireContext();val frame=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;setPadding(ctx.dp(20),ctx.dp(16),ctx.dp(20),0)}
  frame.label("Komparasi hasil",28f);val reason=frame.label("Memuat riwayat…",14f)
  val list=androidx.recyclerview.widget.RecyclerView(ctx).apply{layoutManager=androidx.recyclerview.widget.LinearLayoutManager(ctx);clipToPadding=false;setPadding(0,ctx.dp(8),0,ctx.dp(8))}
  frame.addView(list,LinearLayout.LayoutParams(-1,0,1f))
  val result=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL}
  val scroll=ScrollView(ctx).apply{addView(result);visibility=View.GONE};frame.addView(scroll,LinearLayout.LayoutParams(-1,0,1f))
  val footer=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;setPadding(0,ctx.dp(6),0,ctx.dp(10))};frame.addView(footer)
  val compare=footer.action("Bandingkan",true){};compare.isEnabled=false
  val change=footer.action("Pilih hasil lain"){};change.visibility=View.GONE
  var loading=false
  fun renderComparison(){
   if(loading || selectedIds.size !in 2..3)return
   loading=true;compare.isEnabled=false;reason.text="Memuat perbandingan…"
   comparisonJob=vm.comparison(selectedIds.toList(),{chosen->
    loading=false
    val error=runCatching{ComparisonDialog.rejection(chosen)}.getOrElse{"Identitas hasil tidak lengkap."}
    if(error!=null){reason.text=error;compare.isEnabled=true;return@comparison}
    showing=true;list.visibility=View.GONE;reason.visibility=View.GONE;compare.visibility=View.GONE
    result.removeAllViews();result.addView(ComparisonDialog.table(ctx,chosen));scroll.visibility=View.VISIBLE
    change.visibility=View.VISIBLE;scroll.post{scroll.scrollTo(0,0)}
   },{message->loading=false;compare.isEnabled=selectedIds.size in 2..3;reason.text="Perbandingan tidak dapat dibaca: $message"})
  }
  val adapter=RunSummaryAdapter(selected=selectedIds,select={id,checked->
   when{
    loading->false
    checked&&selectedIds.size>=3->{reason.text="Maksimal 3 hasil";false}
    else->{if(checked)selectedIds.add(id)else selectedIds.remove(id);reason.text="${selectedIds.size}/3 dipilih";compare.isEnabled=selectedIds.size in 2..3;true}
   }
  });list.adapter=adapter
  compare.setOnClickListener{renderComparison()}
  change.setOnClickListener{showing=false;change.visibility=View.GONE;scroll.visibility=View.GONE;result.removeAllViews();list.visibility=View.VISIBLE;reason.visibility=View.VISIBLE;reason.text="${selectedIds.size}/3 dipilih";compare.visibility=View.VISIBLE;compare.isEnabled=selectedIds.size in 2..3}
  rowsJob=vm.savedRuns({runs->
   selectedIds.retainAll(runs.map{it.id}.toSet());adapter.submitList(runs)
   reason.text=if(runs.isEmpty())"Belum ada hasil tersimpan" else "${selectedIds.size}/3 dipilih"
   compare.isEnabled=selectedIds.size in 2..3
   if(showing)renderComparison()
  },{message->reason.text="Riwayat tidak dapat dibaca: $message"})
  return frame
 }
}
