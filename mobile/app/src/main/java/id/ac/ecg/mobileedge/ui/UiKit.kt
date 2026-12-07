package id.ac.ecg.mobileedge.ui

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.view.*
import android.widget.*
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import id.ac.ecg.mobileedge.R
import org.json.JSONObject
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale

internal fun Context.dp(value:Int)=(value*resources.displayMetrics.density).toInt()
internal fun Context.tone(id:Int)=ContextCompat.getColor(this,id)
internal fun View.rounded(fill:Int,corner:Int=16,border:Int?=null){background=GradientDrawable().apply{setColor(fill);cornerRadius=context.dp(corner).toFloat();border?.let{setStroke(context.dp(1),it)}}}
internal fun LinearLayout.label(value:String,size:Float=14f):TextView=TextView(context).also{
 it.text=value;it.textSize=size;it.setTextColor(context.tone(if(size>=18)R.color.text else R.color.muted));if(size>=18)it.setTypeface(it.typeface,Typeface.BOLD)
 it.setPadding(0,context.dp(5),0,context.dp(7));addView(it)
}
internal fun LinearLayout.action(value:String,primary:Boolean=false,accent:Int=R.color.accent,click:()->Unit):MaterialButton=MaterialButton(context).also{
 it.text=value;it.isAllCaps=false;it.minHeight=context.dp(48);it.cornerRadius=context.dp(14);it.textSize=15f;it.setTypeface(it.typeface,Typeface.BOLD)
 it.backgroundTintList=ColorStateList.valueOf(context.tone(R.color.popup));it.setTextColor(context.tone(R.color.bg))
 it.strokeWidth=if(primary)0 else context.dp(1);it.strokeColor=ColorStateList.valueOf(context.tone(R.color.border))
 addView(it,LinearLayout.LayoutParams(-1,context.dp(48)).apply{topMargin=context.dp(8);bottomMargin=context.dp(4)});it.setOnClickListener{click()}
}
internal fun LinearLayout.card(title:String,accent:Int=R.color.accent):LinearLayout{
 val content=LinearLayout(context).apply{orientation=LinearLayout.VERTICAL;setPadding(context.dp(16),context.dp(14),context.dp(16),context.dp(14))}
 content.label(title,20f).apply{setTextColor(context.tone(accent));setPadding(0,0,0,context.dp(12))}
 addView(MaterialCardView(context).apply{radius=context.dp(22).toFloat();setCardBackgroundColor(context.tone(R.color.card));cardElevation=0f;strokeWidth=context.dp(1);strokeColor=context.tone(R.color.border);addView(content)},LinearLayout.LayoutParams(-1,-2).apply{topMargin=context.dp(12)})
 return content
}
internal fun Fragment.screen(title:String):Pair<ScrollView,LinearLayout>{
 val body=LinearLayout(requireContext()).apply{orientation=LinearLayout.VERTICAL;setPadding(context.dp(20),context.dp(16),context.dp(20),context.dp(24));label(title,28f)}
 return ScrollView(requireContext()).apply{isFillViewport=true;clipToPadding=false;addView(body)} to body
}
internal fun Fragment.confirm(title:String,action:()->Unit){BlurDialogBuilder(requireContext()).setTitle(title).setNegativeButton("Batal",null).setPositiveButton("Ya"){_,_->action()}.show()}
internal class MetricTile(context:Context,title:String,accent:Int=R.color.text):LinearLayout(context){
 val label=TextView(context).apply{text=title;textSize=12f;setTextColor(context.tone(R.color.muted))}
 val value=TextView(context).apply{text="—";textSize=25f;setTypeface(typeface,Typeface.BOLD);setTextColor(context.tone(accent));setPadding(0,context.dp(4),0,0);maxLines=2}
 init{orientation=VERTICAL;setPadding(context.dp(12),context.dp(10),context.dp(12),context.dp(12));minimumHeight=context.dp(86);rounded(context.tone(R.color.card_alt),14)
 addView(label);addView(value)}
}
internal fun LinearLayout.metricRows(vararg tiles:MetricTile,columns:Int=2){
 tiles.toList().chunked(columns).forEach{pair->addView(LinearLayout(context).apply{
  orientation=LinearLayout.HORIZONTAL
  pair.forEachIndexed{i,t->addView(t,LinearLayout.LayoutParams(0,-1,1f).apply{if(i<pair.lastIndex)marginEnd=context.dp(8)})}
  repeat(columns-pair.size){addView(Space(context),LinearLayout.LayoutParams(0,1,1f))}
 },LinearLayout.LayoutParams(-1,-2).apply{bottomMargin=context.dp(8)})}
}
private val modelSeed=Regex("_s(\\d+)$",RegexOption.IGNORE_CASE)
internal fun modelSeedFor(id:String):String?=modelSeed.find(id)?.groupValues?.get(1)
private val lstmDimensions=Regex("lstm_(\\d+)x(\\d+)",RegexOption.IGNORE_CASE)
internal fun modelTitle(id:String, includeSeed:Boolean=true):String{
 val key=id.lowercase(Locale.ROOT)
 val dims=lstmDimensions.find(key)?.groupValues
 val architecture=when{
  "resnet" in key->"ResNet18-1D"
  "gru" in key->"GRU 2×208"
  "width035" in key||key.startsWith("d23_phone1124_mobile_")->"MobileNetV2-1D α0,35"
  "width050" in key||"width05_" in key->"MobileNetV2-1D α0,50"
  "mobilenet" in key->"MobileNetV2-1D"
  "lstm_concat" in key||key.startsWith("d23_final1130_lstm_")->"LSTM 2×256 (average + max pooling)"
  dims!=null->"LSTM ${dims[1]}×${dims[2]}"+when{
   "concat_pool" in key->" (average + max pooling)"
   "_gap" in key->" (Average Pooling)"
   else->""
  }
  "lstm" in key->"LSTM 2×64"
  else->return id.removePrefix("record3_").replace('_',' ')
 }
 val title=if(key.startsWith("d23_e35_")&&includeSeed)"$architecture · Historis" else architecture
 return (if(includeSeed) modelSeedFor(id) else null)?.let{"$title · Seed $it"}?:
  if("_fixture_" in key)"$title · Uji Fungsi" else title
}
internal fun datasetTitle(id:String)=when(id){
 "d23_local1122_ptbxl","d23_ptbxl"->"PTB-XL internal · 778 rekaman"
 "d23_local1122_sph","d23_sph"->"SPH · kohort uji penuh · 14.575 rekaman"
 "d23_local1122_cpsc2018","d23_cpsc2018"->"CPSC2018 · kohort uji penuh · 2.808 rekaman"
 "d23_gru_cpsc2018_profile200","d23_cpsc2018_profile200","d23_phone1124_cpsc2018_profile200"->"CPSC2018 · subset 200 rekaman"
 "d23_sph_profile200","d23_gru_sph_profile200","d23_phone1124_sph_profile200"->"SPH · subset 200 rekaman"
 "d23_final1130_acceptance"->"Dataset Uji Singkat · 3 rekaman"
 "d23_acceptance_synthetic_window_cases"->"Data sintetis untuk uji fungsi"
 "d23_local1122_fixture"->"Dataset Uji Fungsi"
 "d23_source_validation"->"Dataset Validasi PTB-XL"
 "record3_benchmark200"->"Subset · 200 rekaman"
 "record3_source_validation"->"Validation · 995 rekaman"
 "record3_external_target"->"Target · 2.812 rekaman"
 else->id.replace('_',' ')
}
internal fun resultMoment(j:JSONObject):String=runCatching{DateTimeFormatter.ofPattern("dd MMM · HH:mm",Locale.forLanguageTag("id-ID")).withZone(ZoneId.systemDefault()).format(Instant.parse(j.getString("started_at")))}.getOrDefault("Waktu tidak tersedia")
fun resultTitle(j:JSONObject)=when(val name=j.optString("display_name")){
 "R2 Batch GRU CPSC 200","GRU 2×208 · CPSC2018 (200)"->"GRU 2×208 · CPSC2018 (200 rekaman)"
 "R2 Batch MOBILE CPSC 200","MobileNetV2 α 0,35 · CPSC2018 (200)"->"MobileNetV2-1D α0,35 · CPSC2018 (200 rekaman)"
 ""->"Hasil · ${resultMoment(j)}"
 else->name
}
internal fun resultMode(j:JSONObject)=if(j.optString("mode")=="STREAM")"Stream" else "Batch"
internal fun resultSource(j:JSONObject)=if(j.optString("mode")=="STREAM")"Polar H10" else datasetTitle(j.optString("dataset_id"))
internal fun batchCompatibilityMessage(reason:String):String=when(reason){
 "Profil model/dataset D23 tidak cocok"->"Profil inferensi model dan paket berbeda."
 "Kontrak window1000 D23 tidak cocok"->"Bentuk masukan model dan format rekaman paket berbeda."
 "Kelas D23 tidak cocok"->"Daftar atau urutan kelas model dan paket berbeda."
 "D23 memerlukan FP32"->"Paket ini memerlukan model FP32."
 "Identitas source preprocessing D23 berbeda"->"Prapemrosesan atau statistik normalisasi model dan paket berbeda."
 "Lead/normalisasi/frekuensi D23 berbeda"->"Lead, normalisasi, atau frekuensi sampel model dan paket berbeda."
 else->reason
}
internal fun pct(value:Double?)=if(value!=null&&value.isFinite())"%.1f%%".format(Locale.US,value*100)else "—"
internal fun duration(ms:Long)="%02d:%02d".format(Locale.US,ms/60000,(ms/1000)%60)
