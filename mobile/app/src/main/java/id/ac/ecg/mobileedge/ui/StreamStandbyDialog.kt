package id.ac.ecg.mobileedge.ui

import android.app.Dialog
import android.os.Bundle
import android.view.View
import android.widget.LinearLayout
import androidx.fragment.app.DialogFragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.lifecycleScope
import id.ac.ecg.mobileedge.data.SessionPhase
import id.ac.ecg.mobileedge.stream.StreamCondition
import kotlinx.coroutines.launch

/** Countdown follows evaluator state; rotation never restarts preparation. */
class StreamStandbyDialog:DialogFragment(){
 private val vm:EvaluationViewModel by activityViewModels()
 override fun onCreate(savedInstanceState:Bundle?){super.onCreate(savedInstanceState);isCancelable=false}
 override fun onCreateDialog(savedInstanceState:Bundle?):Dialog{
  val ctx=requireContext()
  val body=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;setPadding(ctx.dp(24),ctx.dp(8),ctx.dp(24),ctx.dp(16))}
  val condition=StreamCondition.parse(vm.streamCondition) ?: StreamCondition.SITTING
  body.label(condition.label,20f)
  body.label(condition.instruction,15f)
  val countdown=body.label("20 detik",28f)
  val status=body.label("Menyiapkan model dan sinyal…",13f)
  val dialog=BlurDialogBuilder(ctx).setTitle("Bersiap untuk evaluasi").setView(body)
   .setNegativeButton("Batalkan sesi"){_,_->vm.stop()}.create()
  lifecycleScope.launch{vm.state.collect{s->
   if(s.phase!=SessionPhase.PREPARING){dismissAllowingStateLoss()}
   else {
    val snapshot=s.streamSnapshot
    val seconds=snapshot?.standbySeconds ?: 20
    countdown.text=when(snapshot?.phase){
     "Pemanasan model"->"Pemanasan model"
     "Menyiapkan sinyal"->if(seconds>0)"Menyiapkan sinyal · $seconds detik" else "Menunggu sinyal kontinu"
     else->if(seconds>0)"$seconds detik" else "Menunggu sinyal…"
    }
    status.text=when(snapshot?.phase){
     "Pemanasan model"->"50 pemanggilan interpreter sebelum persiapan sinyal"
     "Menyiapkan sinyal"->"${snapshot.samples} sampel diterima · 0 slot selesai"
     else->if(seconds>0)"Evaluasi dimulai setelah model dan sinyal siap." else "Memastikan jendela ECG kontinu. Maksimal 30 detik."
    }
   }
  }}
  return dialog
 }
}
