package id.ac.ecg.mobileedge.ui
import android.os.Bundle
import android.view.*
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.navigation.fragment.findNavController
import id.ac.ecg.mobileedge.R
class ModeFragment:Fragment(R.layout.fragment_mode){
 private val vm:EvaluationViewModel by activityViewModels()
 override fun onResume(){super.onResume();if(vm.controller.unresolved && findNavController().currentDestination?.id==R.id.modeFragment)findNavController().navigate(R.id.processFragment)}
 override fun onViewCreated(view:View,savedInstanceState:Bundle?){
  view.findViewById<View>(R.id.batchMode).setOnClickListener{if(vm.chooseMode(ProcessingMode.BATCH))findNavController().navigate(R.id.evaluateFragment)}
  view.findViewById<View>(R.id.streamMode).setOnClickListener{if(vm.chooseMode(ProcessingMode.STREAM))findNavController().navigate(R.id.streamFragment)}
 }
}
