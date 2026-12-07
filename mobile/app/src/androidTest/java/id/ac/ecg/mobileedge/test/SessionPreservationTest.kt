package id.ac.ecg.mobileedge.test

import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.security.MessageDigest

/** Run snapshot against installed v3 before installing v4; no data is removed. */
class SessionPreservationTest {
 private val ctx=InstrumentationRegistry.getInstrumentation().targetContext
 private val evidence get()=File(ctx.getExternalFilesDir(null),"session4_evidence").apply{mkdirs()}
 private fun hash(f:File):String{val d=MessageDigest.getInstance("SHA-256");f.inputStream().use{input->val b=ByteArray(65536);while(true){val n=input.read(b);if(n<0)break;d.update(b,0,n)}};return d.digest().joinToString(""){"%02x".format(it)}}
 @Test fun snapshotBefore(){
  val file=File(evidence,"before.json");check(!file.exists()){"Snapshot already exists; do not overwrite"}
  val j=JSONObject();listOf("models","datasets","runs").forEach{root->File(ctx.filesDir,root).walkTopDown().filter{it.isFile}.forEach{j.put(it.relativeTo(ctx.filesDir).invariantSeparatorsPath,hash(it))}}
  assertTrue(j.length()>0);file.writeText(j.toString(2))
 }
 @Test fun verifyAfter(){
  val j=JSONObject(File(evidence,"before.json").readText());j.keys().forEach{key->val f=File(ctx.filesDir,key);assertTrue(key,f.exists());assertEquals(key,j.getString(key),hash(f))}
  File(evidence,"preservation.json").writeText(JSONObject().put("passed",true).put("preserved_files",j.length()).toString(2))
 }
}
