package id.ac.ecg.mobileedge
import android.os.Bundle
import android.view.WindowManager
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.launch
import id.ac.ecg.mobileedge.ui.EvaluationViewModel
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.navigation.fragment.NavHostFragment
import id.ac.ecg.mobileedge.databinding.ActivityMainBinding
class MainActivity : AppCompatActivity() {
    private lateinit var sessionVm:EvaluationViewModel
    override fun onStop(){super.onStop();if(!isChangingConfigurations && !isExternalPicker && sessionVm.controller.active)sessionVm.stop("Aplikasi masuk latar belakang") }
    var isExternalPicker=false
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val binding = ActivityMainBinding.inflate(layoutInflater); setContentView(binding.root)
        ViewCompat.setOnApplyWindowInsetsListener(binding.root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom); insets
        }
        val host = supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment
        val vm=ViewModelProvider(this)[EvaluationViewModel::class.java];sessionVm=vm
        fun openMenu(id:Int) {
            val destination=if(id==R.id.modeFragment && vm.controller.unresolved)R.id.processFragment else id
            if(host.navController.currentDestination?.id!=destination)host.navController.navigate(destination,null,androidx.navigation.navOptions {
                launchSingleTop=true
                popUpTo(R.id.modeFragment){inclusive=false}
            })
        }
        binding.bottomNav.isItemActiveIndicatorEnabled=false
        binding.bottomNav.elevation=0f
        binding.bottomNav.setOnItemSelectedListener{item->openMenu(item.itemId);true}
        binding.bottomNav.setOnItemReselectedListener{item->openMenu(item.itemId)}
        fun tintNavigation(){
            val destination=host.navController.currentDestination?.id
            val accent=when(destination){R.id.evaluateFragment->R.color.batch;R.id.streamFragment->R.color.stream;R.id.processFragment->if(vm.state.value.mode==id.ac.ecg.mobileedge.ui.ProcessingMode.STREAM)R.color.stream else R.color.batch;else->R.color.accent}
            val tint=android.content.res.ColorStateList(arrayOf(intArrayOf(android.R.attr.state_checked),intArrayOf()),intArrayOf(androidx.core.content.ContextCompat.getColor(this,accent),androidx.core.content.ContextCompat.getColor(this,R.color.text)))
            binding.bottomNav.itemIconTintList=tint;binding.bottomNav.itemTextColor=tint
        }
        host.navController.addOnDestinationChangedListener { _,destination,_ ->
            val menu=when(destination.id){
                R.id.modelsFragment->R.id.modelsFragment
                R.id.datasetsFragment->R.id.datasetsFragment
                R.id.resultsFragment,R.id.historyFragment,R.id.comparisonFragment->R.id.historyFragment
                else->R.id.modeFragment
            }
            binding.bottomNav.menu.findItem(menu)?.isChecked=true
            tintNavigation()
        }
        lifecycleScope.launch { vm.state.collect { state ->
            tintNavigation()
            if(state.busy)window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            else window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        } }
    }
}
