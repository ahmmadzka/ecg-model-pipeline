package id.ac.ecg.mobileedge.test
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Test
import java.io.File
import java.security.MessageDigest
class D23PreservationTest {
 private val ctx=InstrumentationRegistry.getInstrumentation().targetContext
 private val root get()=File(ctx.getExternalFilesDir(null),"d23_phone_targets_20261105").apply{mkdirs()}
 private fun sha(f:File):String{val h=MessageDigest.getInstance("SHA-256");f.inputStream().use{v->val b=ByteArray(1048576);while(true){val n=v.read(b);if(n<0)break;h.update(b,0,n)}};return h.digest().joinToString(""){"%02x".format(it)}}
 @Test fun snapshotBefore(){val p=File(root,"PRESERVATION_BEFORE.json");check(!p.exists()){"D23 baseline already exists; do not overwrite"};val j=JSONObject();for(name in listOf("models","datasets","runs"))File(ctx.filesDir,name).walkTopDown().filter{it.isFile}.forEach{j.put(it.relativeTo(ctx.filesDir).invariantSeparatorsPath,sha(it))};check(j.length()>0);p.writeText(j.toString(2))}
 @Test fun verifyAfter(){val j=JSONObject(File(root,"PRESERVATION_BEFORE.json").readText());for(key in j.keys()){val p=File(ctx.filesDir,key);check(p.isFile && sha(p)==j.getString(key)){"Old catalogue/result changed: $key"}};File(root,"PRESERVATION_AFTER.json").writeText(JSONObject().put("status","PASS").put("old_files_preserved",j.length()).toString(2))}
}
