package id.ac.ecg.mobileedge.test

import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.security.MessageDigest

/** Runs against the installed old APK before replacement; no new production symbols. */
class PreservationTest {
    private val context=InstrumentationRegistry.getInstrumentation().targetContext
    private val evidence get()=File(context.filesDir,"mobile_v2210_evidence").apply{mkdirs()}
    private fun digest(file:File):String {
        val hash=MessageDigest.getInstance("SHA-256")
        file.inputStream().use{input->val b=ByteArray(65536);while(true){val n=input.read(b);if(n<0)break;hash.update(b,0,n)}}
        return hash.digest().joinToString(""){"%02x".format(it)}
    }
    @Test fun snapshotBeforeUpdate() {
        val target=File(evidence,"catalogue_before.json")
        assertFalse("Do not overwrite preservation snapshot",target.exists())
        val data=JSONObject()
        for(name in listOf("models","datasets","runs"))File(context.filesDir,name).walkTopDown().filter{it.isFile}.forEach{
            data.put(it.relativeTo(context.filesDir).invariantSeparatorsPath,digest(it))
        }
        target.writeText(data.toString(2))
        val external=File(context.getExternalFilesDir(null),"mobile_v2210_evidence").apply{mkdirs()}
        target.copyTo(File(external,target.name),overwrite=true)
    }
    @Test fun verifyAfterUpdate() {
        val before=JSONObject(File(evidence,"catalogue_before.json").readText())
        before.keys().forEach{path->val file=File(context.filesDir,path);assertTrue("Missing $path",file.isFile);assertEquals(path,before.getString(path),digest(file))}
        val result=JSONObject().put("preserved_files",before.length()).put("status","PASS")
        File(evidence,"preservation_after.json").writeText(result.toString(2))
        val external=File(context.getExternalFilesDir(null),"mobile_v2210_evidence").apply{mkdirs()}
        File(external,"preservation_after.json").writeText(result.toString(2))
    }
}
