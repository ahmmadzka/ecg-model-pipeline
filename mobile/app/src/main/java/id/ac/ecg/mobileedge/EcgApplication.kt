package id.ac.ecg.mobileedge
import android.app.Application
import androidx.appcompat.app.AppCompatDelegate
import id.ac.ecg.mobileedge.data.EvaluationRepository
class EcgApplication : Application() {
    val repository by lazy { EvaluationRepository(this) }
    override fun onCreate() { super.onCreate(); java.io.File(cacheDir,"pending_sessions").deleteRecursively(); AppCompatDelegate.setDefaultNightMode(AppCompatDelegate.MODE_NIGHT_YES) }
}
