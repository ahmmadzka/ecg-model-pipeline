package id.ac.ecg.mobileedge.ui
import android.graphics.Typeface
import android.os.Bundle
import android.view.*
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.core.graphics.ColorUtils
import androidx.core.widget.doAfterTextChanged
import androidx.navigation.fragment.findNavController
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.*
import androidx.recyclerview.widget.*
import id.ac.ecg.mobileedge.ui.BlurDialogBuilder as MaterialAlertDialogBuilder
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.databinding.FragmentResultsBinding
import kotlinx.coroutines.launch
import java.util.Locale

data class PredictionRow(val id:String,val actual:String,val predicted:String,val confidence:Double?){val correct get()=actual==predicted}
class PredictionAdapter(private val open: (PredictionRow)->Unit):androidx.recyclerview.widget.ListAdapter<PredictionRow,PredictionAdapter.Holder>(object:DiffUtil.ItemCallback<PredictionRow>(){
 override fun areItemsTheSame(a:PredictionRow,b:PredictionRow)=a.id==b.id
 override fun areContentsTheSame(a:PredictionRow,b:PredictionRow)=a==b
}){
 class Holder(val label:TextView):RecyclerView.ViewHolder(label)
 override fun onCreateViewHolder(parent:ViewGroup,viewType:Int)=Holder(TextView(parent.context).apply{
  setPadding(16,18,16,18);textSize=14f;layoutParams=RecyclerView.LayoutParams(-1,-2).apply{bottomMargin=8}
 })
 override fun onBindViewHolder(holder:Holder,position:Int){val r=getItem(position);holder.label.apply{
  text="${if(r.correct)"✓ Cocok" else "! Berbeda"}  ·  ${r.id}\nAktual ${r.actual}  →  Prediksi ${r.predicted}"+(r.confidence?.let{"\nProbabilitas kelas terpilih: %.4f".format(Locale.US,it)}?:"")
  setTextColor(ContextCompat.getColor(context,if(r.correct)R.color.text else R.color.error));setBackgroundColor(ContextCompat.getColor(context,R.color.card_alt))
  contentDescription=text
  setOnClickListener{open(r)}
 }}
}
class ResultsFragment:Fragment(){
 private val vm:EvaluationViewModel by activityViewModels()
 private var binding:FragmentResultsBinding?=null
 private var renderedId:String?=null
 private var loadingPanel:LinearLayout?=null
 private var loadingMessage:TextView?=null
 private var loadingProgress:ProgressBar?=null
 private var retry:View?=null
 private var allPredictions=emptyList<PredictionRow>()
 private val adapter=PredictionAdapter{ row ->
  val run=vm.state.value.run ?: return@PredictionAdapter
  val panel=WavePanel(requireContext());val dialog=MaterialAlertDialogBuilder(requireContext()).setTitle("ECG rekaman").setView(ScrollView(requireContext()).apply{addView(panel)}).setPositiveButton("Tutup",null).create()
  var request=0
  fun load(id:String){val token=++request;vm.savedWave(run,id){record,message->if(token==request && isAdded && dialog.isShowing)panel.show(record,false,message)}}
  panel.onSelect={index->val rows=run.json.getJSONObject("classification").getJSONArray("predictions");if(index in 0 until rows.length())load(rows.getJSONObject(index).getString("record_id"))}
  dialog.show();load(row.id)
 }
 private val archiveExporter=registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")){uri->
  (activity as? id.ac.ecg.mobileedge.MainActivity)?.isExternalPicker=false
  if(uri!=null)vm.exportArchive(uri)
 }
 private val csvExporter=registerForActivityResult(ActivityResultContracts.CreateDocument("text/csv")){uri->(activity as? id.ac.ecg.mobileedge.MainActivity)?.isExternalPicker=false;if(uri!=null)vm.export(uri,"predictions.csv"){}else binding?.exportStatus?.text="Ekspor CSV dibatalkan; JSON tetap tersedia"}
 private val jsonExporter=registerForActivityResult(ActivityResultContracts.CreateDocument("application/json")){uri->(activity as? id.ac.ecg.mobileedge.MainActivity)?.isExternalPicker=false;if(uri!=null)vm.export(uri,"run_result.json"){(activity as? id.ac.ecg.mobileedge.MainActivity)?.isExternalPicker=true;csvExporter.launch("${vm.state.value.run!!.id}_predictions.csv")}else binding?.exportStatus?.text="Ekspor dibatalkan"}
 override fun onCreateView(inflater:LayoutInflater,container:ViewGroup?,savedInstanceState:Bundle?):View {
  val b=FragmentResultsBinding.inflate(inflater,container,false);binding=b
  val ctx=requireContext();val frame=FrameLayout(ctx);frame.addView(b.root,FrameLayout.LayoutParams(-1,-1))
  val panel=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;gravity=Gravity.CENTER;setPadding(ctx.dp(24),ctx.dp(24),ctx.dp(24),ctx.dp(24))}
  loadingPanel=panel;loadingProgress=ProgressBar(ctx).also{panel.addView(it)}
  loadingMessage=panel.label("Memuat hasil…",18f).apply{gravity=Gravity.CENTER}
  retry=panel.action("Coba lagi"){vm.state.value.requestedRunId?.let(vm::openSaved)}
  panel.action("Kembali ke Hasil"){findNavController().navigate(R.id.historyFragment)}
  frame.addView(panel,FrameLayout.LayoutParams(-1,-1));return frame
 }
 private fun filter(){val b=binding?:return;val q=b.predictionSearch.text.toString().trim();val filtered=allPredictions.filter{(!b.errorsOnly.isChecked||!it.correct)&&(q.isEmpty()||listOf(it.id,it.actual,it.predicted).any{s->s.contains(q,true)})};adapter.submitList(filtered);b.predictionCount.text="${filtered.size} dari ${allPredictions.size} rekaman cocok\nSeluruh paket: ${allPredictions.count{!it.correct}} prediksi berbeda dari label acuan"}
 private fun cell(text:String,header:Boolean=false,first:Boolean=false):TextView=TextView(requireContext()).apply{
  this.text=text;textSize=if(header)11f else 13f;gravity=Gravity.CENTER;setTextColor(context.tone(if(header)R.color.accent else R.color.text))
  if(header||first)setTypeface(typeface,Typeface.BOLD)
  setPadding(context.dp(4),context.dp(12),context.dp(4),context.dp(12));maxLines=3
  layoutParams=TableRow.LayoutParams(0,-2,if(first)1.4f else 1f);setTextIsSelectable(true)
 }
 private fun row(table:TableLayout,values:List<String>,header:Boolean=false,colors:List<Int?>?=null){
  table.isStretchAllColumns=true
  table.addView(TableRow(requireContext()).apply{
   setBackgroundColor(context.tone(if(header||table.childCount%2==0)R.color.card_alt else R.color.card))
   values.forEachIndexed{i,v->addView(cell(v,header,i==0).apply{colors?.getOrNull(i)?.let{bg->val solid=ColorUtils.setAlphaComponent(bg,255);setBackgroundColor(solid);setTextColor(if(ColorUtils.calculateContrast(context.tone(R.color.bg),solid)>ColorUtils.calculateContrast(context.tone(R.color.text),solid))context.tone(R.color.bg)else context.tone(R.color.text))}})}
  },TableLayout.LayoutParams(-1,-2))
 }
 private fun performanceGrid(grid:GridLayout,fields:List<Pair<String,String>>){
  grid.removeAllViews();fields.forEachIndexed{i,(title,value)->grid.addView(MetricTile(requireContext(),title).apply{
   this.value.text=value;this.value.textSize=18f
  },GridLayout.LayoutParams(GridLayout.spec(i/2),GridLayout.spec(i%2,1f)).apply{width=0;topMargin=requireContext().dp(8);if(i%2==0)marginEnd=requireContext().dp(8)})}
 }
 override fun onViewCreated(view:View,savedInstanceState:Bundle?){
  val b=binding!!;view.enterGently();
  listOf(b.latencyChart,b.cpuChart,b.ramChart).forEach{it.lineColor=requireContext().tone(R.color.accent)}
  b.exportArchive.setOnClickListener{if(!vm.state.value.busy)vm.state.value.run?.let{run->(activity as? id.ac.ecg.mobileedge.MainActivity)?.isExternalPicker=true;archiveExporter.launch("${run.id}_archive.zip")}}
b.compareResults.setOnClickListener{findNavController().navigate(R.id.comparisonFragment)};b.predictions.layoutManager=LinearLayoutManager(requireContext());b.predictions.adapter=adapter
  b.predictionSearch.doAfterTextChanged{filter()};b.errorsOnly.setOnCheckedChangeListener{_,_->filter()}
  b.togglePerformance.setOnClickListener{val open=b.performanceDetails.visibility!=View.VISIBLE;b.performanceDetails.visibility=if(open)View.VISIBLE else View.GONE;b.togglePerformance.text=if(open)"Tutup detail" else "Detail performa"}
  b.toggleWindows.setOnClickListener{b.perClassTable.visibility=if(b.perClassTable.visibility==View.VISIBLE)View.GONE else View.VISIBLE}
  b.export.setOnClickListener{vm.state.value.run?.let{(activity as? id.ac.ecg.mobileedge.MainActivity)?.isExternalPicker=true;jsonExporter.launch("${it.id}_run_result.json")}}
  b.history.setOnClickListener{findNavController().navigate(R.id.historyFragment)}
  viewLifecycleOwner.lifecycleScope.launch{viewLifecycleOwner.repeatOnLifecycle(Lifecycle.State.STARTED){vm.state.collect{state->
   b.export.isEnabled=state.run!=null&&!state.busy;b.exportArchive.isEnabled=b.export.isEnabled;b.exportStatus.text=state.status.takeIf{it.contains("ekspor",true)||it.contains("berhasil diekspor",true)}?:"";b.exportStatus.visibility=if(b.exportStatus.text.isBlank())View.GONE else View.VISIBLE
   state.error?.let{vm.clearError();MaterialAlertDialogBuilder(requireContext()).setTitle("Ekspor gagal").setMessage(it).setPositiveButton("OK",null).show()}
   val unavailable=state.loadingRunId!=null || state.run==null
   loadingPanel?.visibility=if(unavailable)View.VISIBLE else View.GONE
   b.root.visibility=if(unavailable)View.GONE else View.VISIBLE
   if(unavailable){
    renderedId=null;allPredictions=emptyList();adapter.submitList(emptyList())
    loadingProgress?.visibility=if(state.loadingRunId!=null)View.VISIBLE else View.GONE
    loadingMessage?.text=state.resultLoadError?.let{"Hasil tidak dapat dibaca: $it"} ?: if(state.loadingRunId!=null)"Memuat hasil…" else "Pilih hasil untuk melihat detail."
    retry?.visibility=if(state.resultLoadError!=null&&state.requestedRunId!=null)View.VISIBLE else View.GONE
    return@collect
   }
   val run=state.run?:return@collect;if(renderedId==run.id)return@collect;renderedId=run.id
   val j=run.json
   b.resultTitle.text=resultTitle(j)
   if(j.optString("mode")=="STREAM"){
    renderStream(j);return@collect
   }
   b.macroGrid.visibility=View.VISIBLE
   b.classificationTitle.text="Klasifikasi"
   b.toggleWindows.visibility=View.GONE;b.perClassTable.visibility=View.VISIBLE;b.predictionTitle.visibility=View.VISIBLE
   listOf(b.classificationScores,b.classificationHint,b.confusionCard,b.predictionSearch,b.errorsOnly,b.predictions).forEach{it.visibility=View.VISIBLE}
   val c=j.getJSONObject("classification");val p=j.getJSONObject("performance");val details=j.optJSONObject("measurement_details")
   val config=j.getJSONObject("config");val backend=config.getString("delegate")
   b.runInfo.text="${modelTitle(j.getString("model_id"))}\n${resultSource(j)}\nBatch Processing · ${if(j.optString("status","COMPLETED")=="COMPLETED")"Selesai" else "Tidak lengkap"} · ${resultMoment(j)}"
   b.accuracy.text=if(c.isNull("accuracy"))"Belum tersedia" else "%.2f%%".format(Locale.US,c.getDouble("accuracy")*100);b.f1.text=if(c.isNull("macro_f1"))"Belum tersedia" else "%.2f%%".format(Locale.US,c.getDouble("macro_f1")*100)
   val per=c.getJSONArray("per_class");val labels=(0 until per.length()).map{per.getJSONObject(it).getString("label")}
   b.classificationDetail.text="${p.getInt("n_inferences")} rekaman · ${per.length()} kelas"+(if(j.optString("status","COMPLETED")=="COMPLETED")"" else " · Tidak lengkap")
   performanceGrid(b.macroGrid,listOf("Macro precision" to pct(if(c.isNull("macro_precision"))null else c.optDouble("macro_precision")),"Macro recall" to pct(if(c.isNull("macro_recall"))null else c.optDouble("macro_recall"))))
   b.perClassTable.removeAllViews();row(b.perClassTable,listOf("Kelas","P (%)","R (%)","F1 (%)","n"),true)
   for(i in 0 until per.length()){val x=per.getJSONObject(i);row(b.perClassTable,listOf(x.getString("label"))+listOf("precision","recall","f1").map{"%.1f".format(Locale.US,x.getDouble(it)*100)}+x.getInt("support").toString())}
   val matrix=c.getJSONArray("confusion_matrix");b.confusionTable.removeAllViews();row(b.confusionTable,listOf("Aktual ↓")+labels,true)
   for(i in 0 until matrix.length()){val ar=matrix.getJSONArray(i);val sum=(0 until ar.length()).sumOf{ar.getInt(it)};val colors=listOf<Int?>(null)+(0 until ar.length()).map{k->ColorUtils.blendARGB(ContextCompat.getColor(requireContext(),R.color.card_alt),ContextCompat.getColor(requireContext(),if(i==k)R.color.accent else R.color.error),if(sum==0)0f else ar.getInt(k).toFloat()/sum)};row(b.confusionTable,listOf(labels[i])+(0 until ar.length()).map{ar.getInt(it).toString()},colors=colors)}
   b.performanceGrid.removeAllViews()
   fun number(key:String,suffix:String)=if(p.has(key)&&!p.isNull(key))"%.2f %s".format(Locale.US,p.getDouble(key),suffix)else "Tidak tersimpan"
   val denominator=details?.optInt("cpu_capacity_denominator",0)?:0
   val cpuCapacity=when{
    p.has("mean_cpu_capacity_percent")&&!p.isNull("mean_cpu_capacity_percent")->p.getDouble("mean_cpu_capacity_percent")
    denominator>0&&p.has("mean_cpu_percent")->p.getDouble("mean_cpu_percent")/denominator
    else->null
   }
   val recordTiming=details?.has("record_processing_ms")==true
   val fields=listOf((if(recordTiming)"Median waktu pemrosesan per rekaman" else "Latensi median") to number("median_latency_ms","ms"),(if(recordTiming)"p95 waktu pemrosesan per rekaman" else "Latensi p95") to number("p95_latency_ms","ms"),"CPU rata-rata (% kapasitas perangkat)" to (cpuCapacity?.let{"%.1f %%".format(Locale.US,it)}?:"—"),"Memori proses rata-rata (PSS)" to number("mean_ram_mb","MiB"),(if(recordTiming)"Laju pemrosesan rekaman" else "Throughput") to number("throughput_per_sec",if(recordTiming)"rekaman/s" else "/s"),"Ukuran model" to "%.2f MiB".format(Locale.US,p.getLong("model_size_bytes")/1048576.0))
   performanceGrid(b.performanceGrid,fields)
   performanceGrid(b.advancedGrid,listOf((if(recordTiming)"Median pemanggilan interpreter per jendela" else "Invoke median") to number(if(recordTiming)"window_invoke_median_ms" else "native_median_latency_ms","ms"),(if(recordTiming)"p95 pemanggilan interpreter per jendela" else "Invoke p95") to number(if(recordTiming)"window_invoke_p95_ms" else "native_p95_latency_ms","ms"),"Laju pemanggilan interpreter" to number("invoke_throughput_per_sec","jendela/s"),"Laju sesi aktif" to number("session_rate_per_sec",if(recordTiming)"rekaman/s" else "/s"),"Memori proses puncak (PSS)" to number("peak_ram_mb","MiB"),"Rekaman" to p.getInt("n_inferences").toString()))
   b.performanceNote.text="CPU aplikasi: 100% = kapasitas seluruh CPU perangkat."
   val latency=details?.optJSONArray(if(recordTiming)"record_processing_ms" else "latencies_ms");var elapsed=0.0
   b.latencyChart.show("Latensi per rekaman","ms",if(latency==null)emptyList()else(0 until latency.length()).map{val v=latency.getDouble(it);elapsed+=v;elapsed to v})
   val rs=details?.optJSONArray("resource_samples")
   b.cpuChart.show("CPU aplikasi · % kapasitas perangkat","%",if(rs==null)emptyList()else(0 until rs.length()).mapNotNull{val a=rs.getJSONObject(it);if(a.isNull("cpu_capacity_percent"))null else a.getDouble("elapsed_ms") to a.getDouble("cpu_capacity_percent")},100.0)
   b.ramChart.show("RAM aplikasi","MiB",if(rs==null)emptyList()else(0 until rs.length()).map{val a=rs.getJSONObject(it);a.getDouble("elapsed_ms") to a.getDouble("pss_mib")})
   val hw=j.optJSONObject("device_metadata")?.optJSONObject("hardware")
   b.hardwareInfo.text=if(hw==null)"Spesifikasi perangkat: tidak tersimpan pada sesi ini." else buildString{
    appendLine(hw.optString("model"));appendLine("CPU: ${hw.optString("soc")} · ${hw.optInt("logical_present")} CPU logis");append("GPU: ${hw.optString("gpu_renderer")}")
   }
   if(backend=="nnapi")b.hardwareInfo.append("\nNNAPI diminta · akselerator belum terverifikasi")
   val predictions=c.getJSONArray("predictions");allPredictions=(0 until predictions.length()).map{i->val x=predictions.getJSONObject(i);val probs=x.optJSONArray("probabilities");val best=labels.indexOf(x.getString("pred_label"));PredictionRow(x.getString("record_id"),x.getString("true_label"),x.getString("pred_label"),if(best>=0&&probs!=null)probs.getDouble(best)else null)};filter()
  }}}
 }
 private fun renderStream(j:org.json.JSONObject){
  val b=binding?:return;val stream=j.getJSONObject("stream");val p=j.getJSONObject("performance")
  b.resultTitle.text=resultTitle(j)
  b.runInfo.text="${modelTitle(j.getString("model_id"))} · Stream\nPolar H10 · ${resultMoment(j)}"
  b.macroGrid.visibility=View.GONE
  b.classificationTitle.text="Sesi Stream"
  b.toggleWindows.visibility=View.VISIBLE;b.perClassTable.visibility=View.GONE;b.predictionTitle.visibility=View.GONE
  listOf(b.classificationScores,b.classificationHint,b.confusionCard,b.predictionSearch,b.errorsOnly,b.predictions).forEach{it.visibility=View.GONE}
  b.classificationDetail.text="${p.optInt("n_inferences")} jendela · ${stream.optLong("sample_count")} sampel\nGap: ${stream.optInt("gaps")} · Slot terlewat: ${stream.optInt("skipped_slots")}\nBaterai sensor: ${stream.optInt("sensor_battery",-1).takeIf{it>=0}?.let{"$it%"} ?: "Tidak tersedia"}\nBPM layanan HR Polar: ${stream.optInt("heart_rate_bpm",-1).takeIf{it>0} ?: "Tidak tersedia"}\nDistribusi: ${stream.optJSONObject("distribution")?.let{d->d.keys().asSequence().joinToString(" · "){k->"$k: ${d.optInt(k)}"}} ?: "Belum tersedia"}"
  b.perClassTable.removeAllViews();b.confusionTable.removeAllViews();b.performanceGrid.removeAllViews()
  val fields=listOf(
   Triple("Durasi aktif","active_duration_ms","s"),Triple("Persiapan","preparation_ms","s"),
   Triple("Latensi wall median","median_latency_ms","ms"),Triple("Latensi wall P95","p95_latency_ms","ms"),
   Triple("Invoke native median","native_median_latency_ms","ms"),Triple("Invoke native P95","native_p95_latency_ms","ms"),
   Triple("Laju aktual sesi","session_rate_per_sec","jendela/s"),Triple("Throughput wall inferensi","throughput_per_sec","jendela/s"),
   Triple("CPU rata-rata","mean_cpu_capacity_percent","% kapasitas"),Triple("RAM rata-rata","mean_ram_mb","MiB"),
   Triple("RAM puncak teramati","peak_ram_mb","MiB"),Triple("Ukuran model","model_size_bytes","MiB"))
  val rendered=fields.map{(title,key,unit)->val raw=p.optDouble(key,Double.NaN);val value=when{key=="model_size_bytes"->raw/1048576;unit=="s"->raw/1000;else->raw};title to if(value.isFinite())"%.2f %s".format(Locale.US,value,unit)else "—"}
  performanceGrid(b.performanceGrid,rendered.filterIndexed{i,_->i in listOf(2,3,8,9,7,11)})
  performanceGrid(b.advancedGrid,rendered.filterIndexed{i,_->i !in listOf(2,3,8,9,7,11)})
  b.performanceNote.text="CPU: % kapasitas perangkat. RAM: PSS MiB. Latensi: ms. Laju aktual mencakup jadwal 2 detik."
  val rows=j.getJSONArray("windows");allPredictions=emptyList();adapter.submitList(emptyList())
  b.predictionCount.text=""
  row(b.perClassTable,listOf("Jendela","Slot","Prediksi","Confidence"),true)
  for(i in 0 until rows.length()){val r=rows.getJSONObject(i);row(b.perClassTable,listOf(r.optString("window_id"),r.optString("slot"),r.optString("pred_label"),"%.4f".format(Locale.US,r.optDouble("confidence"))))}
  val details=j.getJSONObject("measurement_details");val rs=details.getJSONArray("resource_samples")
  b.cpuChart.show("CPU · kapasitas perangkat","%",(0 until rs.length()).mapNotNull{rs.getJSONObject(it).let{r->if(r.isNull("cpu_capacity_percent"))null else r.getDouble("elapsed_ms") to r.getDouble("cpu_capacity_percent")}},100.0)
  b.ramChart.show("RAM PSS","MiB",(0 until rs.length()).map{rs.getJSONObject(it).let{r->r.getDouble("elapsed_ms") to r.getDouble("pss_mib")}})
  b.latencyChart.show("Latensi wall per jendela","ms",(0 until rows.length()).map{rows.getJSONObject(it).let{r->r.getDouble("elapsed_ms") to r.getDouble("wall_inference_ms")}})
  val hw=j.getJSONObject("device_metadata").optJSONObject("hardware")
  b.hardwareInfo.text=hw?.let{"${it.optString("model")}\nCPU: ${it.optString("soc")} · ${it.optInt("logical_present")} CPU logis\nGPU: ${it.optString("gpu_renderer")}"} ?: "Spesifikasi perangkat tidak tersedia"
 }
 override fun onDestroyView(){binding?.predictions?.adapter=null;adapter.submitList(emptyList());binding=null;loadingPanel=null;loadingMessage=null;loadingProgress=null;retry=null;renderedId=null;allPredictions=emptyList();super.onDestroyView()}
}
