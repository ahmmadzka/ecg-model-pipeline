package id.ac.ecg.mobileedge.test

import android.os.SystemClock
import android.view.*
import android.widget.*
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.*
import id.ac.ecg.mobileedge.*
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.ui.*
import id.ac.ecg.mobileedge.stream.*
import kotlinx.coroutines.flow.MutableStateFlow
import org.json.*
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.security.MessageDigest

class StandbyPreservationTest {
 private val inst=InstrumentationRegistry.getInstrumentation();private val ctx get()=inst.targetContext
 private val device=UiDevice.getInstance(inst)
 private val out get()=File(ctx.getExternalFilesDir(null),"standby6_evidence").apply{mkdirs()}
 private fun hash(f:File)=MessageDigest.getInstance("SHA-256").let{d->f.inputStream().use{input->val b=ByteArray(65536);while(true){val n=input.read(b);if(n<0)break;d.update(b,0,n)}};d.digest().joinToString(""){"%02x".format(it)}}
 @Test fun snapshotBefore(){val f=File(out,"before.json");check(!f.exists());val j=JSONObject();for(kind in listOf("models","datasets","runs"))File(ctx.filesDir,kind).walkTopDown().filter{it.isFile}.forEach{j.put(it.relativeTo(ctx.filesDir).invariantSeparatorsPath,hash(it))};check(j.length()>0);f.writeText(j.toString(2))}
 @Test fun verifyPreserved(){val j=JSONObject(File(out,"before.json").readText());j.keys().forEach{k->assertEquals(k,j.getString(k),hash(File(ctx.filesDir,k)))};File(out,"preserved.json").writeText(JSONObject().put("unchanged_files",j.length()).toString())}

}
