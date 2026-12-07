package id.ac.ecg.mobileedge.test
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Test
import org.junit.Assert.*
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
class RecordPreservationTest {
    private val context=InstrumentationRegistry.getInstrumentation().targetContext
    private val out get()=File(context.getExternalFilesDir(null),"record3_evidence_20261024").apply{mkdirs()}
    private fun sha(f:File):String {val d=MessageDigest.getInstance("SHA-256");f.inputStream().use{input->val b=ByteArray(65536);while(true){val n=input.read(b);if(n<0)break;d.update(b,0,n)}};return d.digest().joinToString(""){"%02x".format(it)}}
    @Test fun beforeUpdate() {
        val p=File(out,"catalogue_before.json");assertFalse("Do not replace existing snapshot",p.exists());val j=JSONObject()
        for(n in listOf("models","datasets","runs"))File(context.filesDir,n).walkTopDown().filter{it.isFile}.forEach{j.put(it.relativeTo(context.filesDir).invariantSeparatorsPath,sha(it))}
        assertTrue(j.length()>0);p.writeText(j.toString(2))
    }
    @Test fun afterUpdate() {
        val j=JSONObject(File(out,"catalogue_before.json").readText());j.keys().forEach{key->val p=File(context.filesDir,key);assertTrue(p.isFile);assertEquals(key,j.getString(key),sha(p))}
        File(out,"catalogue_after.json").writeText(JSONObject().put("status","passed").put("preserved_files",j.length()).toString(2))
    }
}
