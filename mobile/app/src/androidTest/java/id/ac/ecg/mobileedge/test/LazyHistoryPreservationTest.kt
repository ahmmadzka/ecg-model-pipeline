package id.ac.ecg.mobileedge.test

import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.security.MessageDigest

/** Kept independent of new app classes so the baseline runs on the previous APK. */
class LazyHistoryPreservationTest {
 private val ctx get()=InstrumentationRegistry.getInstrumentation().targetContext
 private val out get()=File(ctx.getExternalFilesDir(null),"lazy_results_20261109").apply{mkdirs()}
 private fun snapshot():JSONObject=JSONObject().apply{
  for(kind in listOf("models","datasets","runs"))File(ctx.filesDir,kind).walkTopDown().filter{it.isFile}.forEach{file->
   val digest=MessageDigest.getInstance("SHA-256");file.inputStream().use{input->val b=ByteArray(65536);while(true){val n=input.read(b);if(n<0)break;digest.update(b,0,n)}}
   put(file.relativeTo(ctx.filesDir).invariantSeparatorsPath,digest.digest().joinToString(""){"%02x".format(it)})
  }
 }
 @Test fun beforeUpdate(){val file=File(out,"before.json");check(!file.exists()){"Baseline already recorded"};file.writeText(snapshot().toString(2))}
 @Test fun afterUpdate(){val before=JSONObject(File(out,"before.json").readText());val after=snapshot();assertEquals(before.length(),after.length());before.keys().forEach{assertEquals(it,before.getString(it),after.getString(it))};File(out,"preserved.json").writeText(JSONObject().put("files",before.length()).put("exact_hashes_preserved",true).toString(2))}
}
