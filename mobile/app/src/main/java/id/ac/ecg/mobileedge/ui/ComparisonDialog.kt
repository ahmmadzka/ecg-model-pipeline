package id.ac.ecg.mobileedge.ui
import id.ac.ecg.mobileedge.R

import android.content.Context
import android.widget.*
import id.ac.ecg.mobileedge.ui.BlurDialogBuilder as MaterialAlertDialogBuilder
import id.ac.ecg.mobileedge.data.*
import org.json.JSONObject
import java.util.Locale

object ComparisonDialog {
    fun identity(j: JSONObject): ComparisonIdentity {
        val dataset=j.getJSONObject("dataset_metadata");val config=j.getJSONObject("config")
        val details=j.optJSONObject("measurement_details")
        val device=j.optJSONObject("device_metadata")
        return ComparisonIdentity(dataset.optString("sha256"),dataset.getJSONArray("class_labels_ordered").strings(),
            config.getInt("threads"),config.getString("delegate"),details?.optString("measurement_protocol")?:"",
            device?.optString("model")?:"",details?.optString("native_runtime_version")?:"")
    }
    fun choose(context: Context, runs: List<RunItem>) {
        val selected=BooleanArray(runs.size)
        val dialog=MaterialAlertDialogBuilder(context).setTitle("Bandingkan 2–3 hasil Batch")
            .setMultiChoiceItems(runs.map{"${resultTitle(it.json)}\n${resultSource(it.json)} · ${resultMoment(it.json)}"}.toTypedArray(),selected){_,i,value->selected[i]=value}
            .setPositiveButton("Bandingkan",null).setNegativeButton("Tutup",null).create()
        dialog.setOnShowListener{dialog.getButton(-1).setOnClickListener{
            val chosen=runs.filterIndexed{i,_->selected[i]}
            val reason=runCatching{BatchComparison.rejection(chosen.map{identity(it.json)})}.getOrElse{"Identitas hasil tidak lengkap: ${it.message}"}
            if(reason!=null)MaterialAlertDialogBuilder(context).setTitle("Hasil tidak dapat dipasangkan").setMessage(reason).setPositiveButton("OK",null).show()
            else {dialog.dismiss();MaterialAlertDialogBuilder(context).setTitle("Perbandingan").setView(table(context,chosen)).setPositiveButton("Tutup",null).show()}
        }};dialog.show()
    }
    fun rejection(runs:List<RunItem>):String? {
        if(runs.size !in 2..3)return "Pilih dua atau tiga hasil."
        val modes=runs.map{it.json.optString("mode","BATCH")}
        if(modes.distinct().size!=1)return "Batch dan Stream tidak dapat dipasangkan."
        if(runs.any{it.json.optString("status","COMPLETED")!="COMPLETED"})return "Sesi tidak lengkap tidak dapat dipasangkan."
        if(modes.first()=="STREAM"){
            val configs=runs.map{it.json.getJSONObject("stream").let{s-> listOf(s.optString("profile"),s.optString("condition"),s.optLong("target_active_ms").toString(),s.optString("sensor_id"))}}
            if(configs.distinct().size!=1)return "Profil, kondisi, sensor, atau durasi Stream berbeda."
            val identities=runs.map{r->identity(r.json).copy(datasetHash="a".repeat(64))}
            return BatchComparison.rejection(identities)
        }
        return runCatching{BatchComparison.rejection(runs.map{identity(it.json)})}.getOrElse{"Identitas hasil tidak lengkap."}
    }
    fun table(context:Context,runs:List<RunItem>):android.view.View {
        val body=LinearLayout(context).apply{orientation=LinearLayout.VERTICAL}
        val shades=listOf(R.color.accent,R.color.batch,R.color.stream)
        fun headings(parent:LinearLayout){parent.addView(LinearLayout(context).apply{
            orientation=LinearLayout.HORIZONTAL
            runs.forEachIndexed{i,r->addView(LinearLayout(context).apply{
                orientation=LinearLayout.VERTICAL;setPadding(context.dp(4),context.dp(6),context.dp(4),context.dp(10))
                label(modelTitle(r.json.optString("model_id"),false),15f).apply{setTextColor(context.tone(shades[i]));setTypeface(typeface,android.graphics.Typeface.BOLD);minLines=2;gravity=android.view.Gravity.CENTER}
                label(resultSource(r.json),11f).gravity=android.view.Gravity.CENTER
                modelSeedFor(r.json.optString("model_id"))?.let{label("Seed $it",11f).gravity=android.view.Gravity.CENTER}
            },LinearLayout.LayoutParams(0,-2,1f))}
        })}
        fun section(title:String,fields:List<Triple<String,String,String>>){
            val card=body.card(title);headings(card)
            fields.forEach{(title,section,key)->
                card.label(title,12f).apply{setPadding(0,context.dp(10),0,context.dp(3))}
                val line=LinearLayout(context).apply{orientation=LinearLayout.HORIZONTAL;setPadding(0,0,0,context.dp(10))}
                runs.forEach{run->
                    val v=run.json.optJSONObject(section)?.optDouble(key,Double.NaN)?:Double.NaN
                    val text=when{!v.isFinite()->"—";section=="classification"->pct(v);key=="model_size_bytes"->String.format(Locale.US,"%.2f",v/1048576);else->String.format(Locale.US,"%.2f",v)}
                    line.addView(TextView(context).apply{this.text=text;textSize=if(runs.size==3)18f else 22f;gravity=android.view.Gravity.CENTER;setTypeface(typeface,android.graphics.Typeface.BOLD);setTextColor(context.tone(R.color.text));setPadding(context.dp(2),0,context.dp(2),0)},LinearLayout.LayoutParams(0,-2,1f))
                };card.addView(line)
                card.addView(android.view.View(context).apply{setBackgroundColor(context.tone(R.color.border))},LinearLayout.LayoutParams(-1,context.dp(1)))
            }
        }
        if(runs.first().json.optString("mode")!="STREAM")section("Klasifikasi",listOf(
            Triple("Akurasi","classification","accuracy"),Triple("Macro precision","classification","macro_precision"),Triple("Macro recall","classification","macro_recall"),Triple("Macro F1","classification","macro_f1")))
        val recordTiming=runs.all{it.json.optJSONObject("measurement_details")?.optString("measurement_protocol") in
            setOf("d23_batch_session_ui_v1", "d23_thread_profile_v1")}
        section("Performa",listOf(Triple(if(recordTiming)"Median waktu pemrosesan per rekaman (ms)" else "Latensi median (ms)","performance","median_latency_ms"),Triple(if(recordTiming)"p95 waktu pemrosesan per rekaman (ms)" else "Latensi p95 (ms)","performance","p95_latency_ms"),
            Triple("CPU rata-rata · % perangkat","performance","mean_cpu_capacity_percent"),Triple("Memori proses rata-rata (PSS, MiB)","performance","mean_ram_mb"),Triple("Memori proses puncak (PSS, MiB)","performance","peak_ram_mb"),
            Triple(if(recordTiming)"Laju pemrosesan rekaman (rekaman/s)" else "Throughput (/s)","performance","throughput_per_sec"),Triple("Ukuran model · MiB","performance","model_size_bytes")))
        return body
    }
}
