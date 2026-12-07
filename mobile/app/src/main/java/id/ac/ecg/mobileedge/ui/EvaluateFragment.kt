package id.ac.ecg.mobileedge.ui

import android.Manifest
import android.content.res.ColorStateList
import android.os.*
import android.view.*
import android.widget.*
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.core.widget.doAfterTextChanged
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.*
import androidx.navigation.fragment.findNavController
import com.google.android.material.chip.Chip
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.databinding.FragmentEvaluateBinding
import id.ac.ecg.mobileedge.stream.StreamProfile
import kotlinx.coroutines.launch
import java.util.Locale

class EvaluateFragment:PreparationFragment(false)

/** Batch and Stream deliberately share the same layout and configuration controls. */
open class PreparationFragment(private val stream:Boolean):Fragment(){
 protected val vm:EvaluationViewModel by activityViewModels()
 private var binding:FragmentEvaluateBinding?=null
 private var models=emptyList<String>();private var datasets=emptyList<String>();private var threadChoices=emptyList<Int>()
 private val chipThreads=mutableMapOf<Int,Int>()
 private val accent get()=if(stream)R.color.stream else R.color.batch
 private val permission=registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()){result->
  if(result.values.all{it})showPairingPanel()else BlurDialogBuilder(requireContext()).setTitle("Izin Bluetooth diperlukan").setMessage("Izinkan Bluetooth melalui pengaturan aplikasi, lalu coba lagi.").setPositiveButton("Tutup",null).show()
 }
 private fun showPairingPanel(){showPolarPairing(this,vm){binding?.streamCondition?.setText(vm.streamCondition)}}
 private fun pairing(){
  val permissions=if(Build.VERSION.SDK_INT>=31)arrayOf(Manifest.permission.BLUETOOTH_SCAN,Manifest.permission.BLUETOOTH_CONNECT)else arrayOf(Manifest.permission.ACCESS_FINE_LOCATION)
  if(permissions.all{ContextCompat.checkSelfPermission(requireContext(),it)==android.content.pm.PackageManager.PERMISSION_GRANTED})showPairingPanel()else permission.launch(permissions)
 }
 override fun onCreateView(inflater:LayoutInflater,container:ViewGroup?,savedInstanceState:Bundle?)=FragmentEvaluateBinding.inflate(inflater,container,false).also{binding=it}.root
 override fun onViewCreated(view:View,savedInstanceState:Bundle?){
  val b=binding!!;view.enterGently();if(!vm.controller.unresolved)vm.chooseMode(if(stream)ProcessingMode.STREAM else ProcessingMode.BATCH)
  b.pageTitle.text=if(stream)"Stream Polar H10" else "Batch Processing";b.pageSubtitle.text=if(stream)"Evaluasi aliran ECG dari Polar H10" else "Evaluasi rekaman berlabel"
  b.datasetBlock.visibility=if(stream)View.GONE else View.VISIBLE;b.streamBlock.visibility=if(stream)View.VISIBLE else View.GONE
  b.start.backgroundTintList=ColorStateList.valueOf(requireContext().tone(accent));b.start.setTextColor(requireContext().tone(R.color.bg))
  fun tint(v:View){if(v is TextView&&v.text.toString() in listOf("Perangkat","Model dan sumber","Konfigurasi"))v.setTextColor(requireContext().tone(accent));if(v is android.view.ViewGroup)for(i in 0 until v.childCount)tint(v.getChildAt(i))};tint(view)
  fun updateStart(){val s=vm.state.value;val reason=if(stream)StreamProfile.rejection(s.model)else s.incompatible ?: s.configurationRejection
   b.start.isEnabled=reason==null&&!s.busy&&!vm.controller.unresolved&&s.hardware!=null&&(!stream||(s.sensorReady&&b.streamCondition.text.toString().isNotBlank()))
  }
  (b.streamCondition.parent as View).visibility=View.GONE;b.streamProtocol.visibility=View.GONE
  b.streamCondition.setText(vm.streamCondition);b.streamCondition.doAfterTextChanged{vm.streamCondition=it.toString();updateStart()}
  b.pairPolar.setOnClickListener{pairing()}
  b.streamProtocol.setOnClickListener{BlurDialogBuilder(requireContext()).setTitle("Protokol Stream").setMessage("Bersiap 20–30 s · pengamatan 300 s\nJendela 10 s · interval 2 s\nECG 130 → 100 Hz\n\nECG dada Polar berbeda dari Lead I pelatihan. Tanpa label aktual, sesi tidak menghitung akurasi.").setPositiveButton("Tutup",null).show()}
  fun listener(model:Boolean)=object:AdapterView.OnItemSelectedListener{
   override fun onItemSelected(parent:AdapterView<*>?,v:View?,position:Int,id:Long){if(parent?.selectedItemPosition!=position)return;if(model)vm.chooseModel(models.getOrNull(position))else vm.chooseDataset(datasets.getOrNull(position))}
   override fun onNothingSelected(parent:AdapterView<*>?){}
  }
  b.modelSelect.onItemSelectedListener=listener(true);b.datasetSelect.onItemSelectedListener=listener(false)
  b.threadGroup.setOnCheckedStateChangeListener{_,ids->ids.firstOrNull()?.let{chipThreads[it]}?.let{if(it!=vm.state.value.threads)vm.configure(threads=it)}}
  b.delegateGroup.setOnCheckedStateChangeListener{_,ids->if(ids.isNotEmpty()){val d=if(ids[0]==R.id.nnapi)"nnapi" else "cpu";if(d!=vm.state.value.delegate)vm.configure(delegate=d)}}
  fun tintChip(chip:Chip){
   val ctx=requireContext();val states=arrayOf(intArrayOf(android.R.attr.state_checked),intArrayOf())
   val color=ctx.tone(accent);val background=ctx.tone(R.color.card)
   chip.chipBackgroundColor=ColorStateList(states,intArrayOf(color,background))
   chip.setTextColor(ColorStateList(states,intArrayOf(ctx.tone(R.color.bg),color)))
   chip.chipStrokeColor=ColorStateList.valueOf(color);chip.chipStrokeWidth=ctx.dp(1).toFloat()
   chip.isCheckedIconVisible=false;chip.isChipIconVisible=false;chip.isCloseIconVisible=false
   chip.chipStartPadding=ctx.dp(12).toFloat();chip.chipEndPadding=ctx.dp(12).toFloat()
   chip.textStartPadding=0f;chip.textEndPadding=0f;chip.textAlignment=View.TEXT_ALIGNMENT_CENTER;chip.textSize=14f;chip.setTypeface(chip.typeface,android.graphics.Typeface.BOLD)
   val backend=chip.id==R.id.cpu||chip.id==R.id.nnapi
   val width=maxOf(ctx.dp(if(backend)80 else 48),kotlin.math.ceil(chip.paint.measureText(if(backend)"NNAPI" else "8")).toInt()+ctx.dp(24))
   chip.layoutParams=com.google.android.material.chip.ChipGroup.LayoutParams(width,ctx.dp(48))
   chip.chipMinHeight=ctx.dp(40).toFloat();chip.ensureAccessibleTouchTarget(ctx.dp(48))
  }
  tintChip(b.cpu);tintChip(b.nnapi)
  b.start.setOnClickListener{if(stream)vm.startStream(b.streamCondition.text.toString().trim())else vm.start();if(vm.controller.unresolved)findNavController().navigate(R.id.processFragment)}
  b.hardwareDetails.setOnClickListener{vm.state.value.hardware?.let{h->BlurDialogBuilder(requireContext()).setTitle("Spesifikasi perangkat").setMessage(hardwareFacts(h)).setPositiveButton("Tutup",null).show()}}
  viewLifecycleOwner.lifecycleScope.launch{viewLifecycleOwner.repeatOnLifecycle(Lifecycle.State.STARTED){vm.state.collect{s->
   val nm=s.models.map{it.id};val nd=s.datasets.map{it.id}
   if(models!=nm||b.modelSelect.adapter==null){models=nm;b.modelSelect.adapter=ArrayAdapter(requireContext(),R.layout.item_spinner,models.map{modelTitle(it)})}
   if(datasets!=nd||b.datasetSelect.adapter==null){datasets=nd;b.datasetSelect.adapter=ArrayAdapter(requireContext(),R.layout.item_spinner,datasets.map(::datasetTitle))}
   val mi=models.indexOf(s.modelId);if(mi>=0&&b.modelSelect.selectedItemPosition!=mi)b.modelSelect.setSelection(mi)
   val di=datasets.indexOf(s.datasetId);if(di>=0&&b.datasetSelect.selectedItemPosition!=di)b.datasetSelect.setSelection(di)
   s.hardware?.let{h->
    b.deviceTitle.text=h.model;b.deviceSummary.text="CPU: ${h.soc?:"Tidak terbaca"} · ${h.threadLimit} core\nGPU: ${h.gpuRenderer?:"Tidak terbaca"}\nRAM: %.2f GiB".format(Locale.US,h.ramBytes/1073741824.0)
    if(threadChoices!=s.threadChoices){threadChoices=s.threadChoices;b.threadGroup.removeAllViews();chipThreads.clear()
     for(n in threadChoices){val chip=Chip(requireContext(),null,com.google.android.material.R.attr.chipStyle).apply{id=when(n){1->R.id.thread1;2->R.id.thread2;4->R.id.thread4;else->View.generateViewId()};text=n.toString();isCheckable=true;contentDescription="Jumlah thread CPU: $n"};tintChip(chip);chipThreads[chip.id]=n;b.threadGroup.addView(chip)}
    }
   }
   b.hardwareDetails.isEnabled=s.hardware!=null
   chipThreads.entries.firstOrNull{it.value==s.threads}?.let{if(b.threadGroup.checkedChipId!=it.key)b.threadGroup.check(it.key)}
   val delegate=if(s.delegate=="nnapi")R.id.nnapi else R.id.cpu;if(b.delegateGroup.checkedChipId!=delegate)b.delegateGroup.check(delegate)
   b.cpuThreadSettings.visibility=if(s.delegate=="cpu")View.VISIBLE else View.GONE
   b.backendNote.text=if(s.d23Batch)"CPU · 1, 2, atau 4 thread" else if(s.delegate=="cpu")"" else "Akselerator NNAPI belum terverifikasi";b.backendNote.visibility=if(s.delegate=="cpu"&&!s.d23Batch)View.GONE else View.VISIBLE
   b.modelDetails.text=s.model?.let{val dtype=it.metadata.getString("quantization");"${if(dtype=="float32")"FP32" else dtype} · ${it.classes.size} kelas"}?:"Pilih model"
   b.datasetDetails.text=s.dataset?.let{it.classes.joinToString(" · ")}?:"Pilih dataset"
   b.sensorState.text=s.sensorStatus;b.pairPolar.text=if(s.sensorReady)"Polar H10 · Terhubung" else "Pairing Polar H10"
   val reason=if(stream)StreamProfile.rejection(s.model)else s.incompatible ?: s.configurationRejection
   b.compatibility.text=if(!stream&&s.incompatible!=null)"${batchCompatibilityMessage(s.incompatible!!)}\nPilih model atau paket lain." else reason?:if(stream)"" else "Siap dievaluasi";b.compatibility.visibility=if(stream&&reason==null)View.GONE else View.VISIBLE
   b.compatibility.setTextColor(requireContext().tone(if(reason==null)accent else R.color.error));updateStart()
   val enabled=!s.busy&&!vm.controller.unresolved
   listOf(b.modelSelect,b.datasetSelect,b.pairPolar,b.streamCondition).forEach{it.isEnabled=enabled}
   for(g in listOf(b.threadGroup,b.delegateGroup))for(i in 0 until g.childCount)g.getChildAt(i).isEnabled=enabled
   b.nnapi.isEnabled=enabled&&!s.d23Batch
   s.error?.let{vm.clearError();BlurDialogBuilder(requireContext()).setTitle("Persiapan evaluasi").setMessage(it).setPositiveButton("Tutup",null).show()}
  }}}
 }
 override fun onDestroyView(){binding=null;threadChoices=emptyList();chipThreads.clear();super.onDestroyView()}
}
