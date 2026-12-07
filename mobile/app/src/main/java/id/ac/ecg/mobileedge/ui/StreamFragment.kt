package id.ac.ecg.mobileedge.ui
import id.ac.ecg.mobileedge.R

import android.os.Bundle
import android.view.*
import android.widget.*
import androidx.fragment.app.Fragment
import androidx.lifecycle.*
import kotlinx.coroutines.launch

class StreamFragment:PreparationFragment(true)

internal fun showPolarPairing(fragment:Fragment,vm:EvaluationViewModel,onDismiss:()->Unit={}){
 val ctx=fragment.requireContext();val body=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;setPadding(context.dp(24),context.dp(8),context.dp(24),context.dp(8))}
 val status=body.label("Mencari sensor…",15f).apply{setTextColor(ctx.tone(R.color.text))}
 val battery=body.label("",12f)
 body.label("Kondisi sesi *",12f)
 val choices=id.ac.ecg.mobileedge.stream.StreamCondition.entries.map{it.label}
 val condition=BlurSpinner(ctx).apply{contentDescription="Kondisi sesi";prompt="Kondisi sesi";adapter=ArrayAdapter(ctx,android.R.layout.simple_spinner_dropdown_item,choices);setSelection(choices.indexOfFirst{it.equals(vm.streamCondition,true)}.coerceAtLeast(0));minimumHeight=ctx.dp(48)}
 body.addView(condition,LinearLayout.LayoutParams(-1,ctx.dp(48)))
 condition.onItemSelectedListener=object:AdapterView.OnItemSelectedListener{override fun onNothingSelected(parent:AdapterView<*>?){};override fun onItemSelected(parent:AdapterView<*>?,view:View?,position:Int,id:Long){vm.streamCondition=choices[position]}}

 fun white(button:com.google.android.material.button.MaterialButton){button.backgroundTintList=android.content.res.ColorStateList.valueOf(android.graphics.Color.WHITE);button.setTextColor(ctx.tone(R.color.bg))}
 val scan=body.action("Scan ulang"){vm.scanPolar()};white(scan)
 val settings=body.action("Pengaturan Bluetooth"){fragment.startActivity(android.content.Intent(android.provider.Settings.ACTION_BLUETOOTH_SETTINGS))};white(settings)
 val list=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL};body.addView(list)
 val recheck=body.action("Periksa sensor"){vm.polar.checkReadiness()};white(recheck)
 val disconnect=body.action("Putuskan koneksi"){vm.disconnectPolar()};white(disconnect)
 val protocol=body.label("Bersiap 20–30 s · aktif 300 s\nJendela 10 s · interval 2 s\nECG 130 → 100 Hz\nECG dada berbeda dari Lead I pelatihan; tanpa label aktual.",12f).apply{visibility=View.GONE}
 val protocolButton=body.action("Detail protokol"){protocol.visibility=if(protocol.visibility==View.VISIBLE)View.GONE else View.VISIBLE};white(protocolButton)
 val scroll=object:ScrollView(ctx){
  override fun onMeasure(widthSpec:Int,heightSpec:Int){
   val cap=((resources.displayMetrics.heightPixels*.75).toInt()-ctx.dp(130)).coerceAtLeast(ctx.dp(100))
   val limit=if(View.MeasureSpec.getMode(heightSpec)==View.MeasureSpec.UNSPECIFIED)cap else minOf(cap,View.MeasureSpec.getSize(heightSpec))
   super.onMeasure(widthSpec,View.MeasureSpec.makeMeasureSpec(limit,View.MeasureSpec.AT_MOST))
  }
 }.apply{addView(body)}
 val dialog=BlurDialogBuilder(ctx).setTitle("Polar H10").setView(scroll).setPositiveButton("Selesai",null).create()
 var job:kotlinx.coroutines.Job?=null;var previous=emptyList<Pair<String,String>>()
 dialog.setOnDismissListener{job?.cancel();vm.polar.stopScan();onDismiss()}
 dialog.show()
 dialog.window?.setLayout(ctx.resources.displayMetrics.widthPixels-ctx.dp(24),ViewGroup.LayoutParams.WRAP_CONTENT)
 job=fragment.viewLifecycleOwner.lifecycleScope.launch{fragment.viewLifecycleOwner.repeatOnLifecycle(Lifecycle.State.STARTED){vm.state.collect{s->
  status.text=s.sensorStatus;battery.text=s.sensorBattery?.let{"Baterai $it%"}?:"";battery.visibility=if(s.sensorBattery==null)View.GONE else View.VISIBLE;disconnect.visibility=if(vm.polar.connected)View.VISIBLE else View.GONE;recheck.visibility=if(vm.polar.connected&&!s.sensorReady)View.VISIBLE else View.GONE
  if(s.sensors!=previous){previous=s.sensors;list.removeAllViews();s.sensors.forEach{(id,name)->val b=list.action(name){vm.connectPolar(id)};white(b)}}
 }}}
 vm.scanPolar()
}
