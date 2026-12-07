package id.ac.ecg.mobileedge.data

import android.util.AtomicFile
import android.util.JsonReader
import android.util.JsonToken
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.Reader
import java.time.Instant

/** List rows never retain predictions, telemetry, waveform or model metadata. */
data class RunSummary(
    val id:String, val displayName:String, val startedAt:String, val modelId:String,
    val datasetId:String, val mode:String, val status:String, val accuracy:Double?,
    val nInferences:Int?, val sourceModifiedMs:Long
) {
    fun json()=JSONObject().put("run_id",id).put("display_name",displayName).put("started_at",startedAt)
        .put("model_id",modelId).put("dataset_id",datasetId).put("mode",mode).put("status",status)
        .apply { accuracy?.let{put("classification",JSONObject().put("accuracy",it))}
            nInferences?.let{put("performance",JSONObject().put("n_inferences",it))} }
    val orderTime:Long get()=runCatching{Instant.parse(startedAt).toEpochMilli()}.getOrDefault(sourceModifiedMs)
    companion object {
        fun from(j:JSONObject,modified:Long):RunSummary {
            val accuracy=j.optJSONObject("classification")?.let{c->if(c.isNull("accuracy"))null else c.optDouble("accuracy",Double.NaN).takeIf{it.isFinite()}}
            val performance=j.optJSONObject("performance")
            return RunSummary(j.getString("run_id"),j.optString("display_name"),j.optString("started_at"),
                j.getString("model_id"),j.optString("dataset_id"),j.optString("mode","BATCH"),
                j.optString("status","COMPLETED"),accuracy,performance?.let{if(it.isNull("n_inferences"))null else it.optInt("n_inferences")},modified)
        }
    }
}

enum class ResultReadKind { HEADER, COMPARISON, DETAIL }

/** Optional compact cache; original result files and export formats remain authoritative. */
class ResultCatalog(
    private val runs:File, private val cache:File,
    private val sourceReader:(File)->Reader={it.bufferedReader(Charsets.UTF_8)},
    private val observeRead:(String,ResultReadKind)->Unit={_,_->}
) {
    private fun source(id:String):File {
        require(id.matches(Regex("[A-Za-z0-9_-]+"))){"ID hasil tidak valid"}
        return File(File(runs,id),"run_result.json")
    }
    @Synchronized fun summaries():List<RunSummary> = runs.listFiles().orEmpty().filter{it.isDirectory}
        .mapNotNull{folder->runCatching{
            val file=source(folder.name)
            if(!file.isFile)return@runCatching null
            cached(file) ?: ResultProjection.header(read(file,ResultReadKind.HEADER),file.lastModified()).also{
                require(it.id==folder.name){"Identitas hasil tidak cocok"};writeCache(file,it)
            }
        }.getOrNull()}.sortedWith(compareByDescending<RunSummary>{it.orderTime}.thenByDescending{it.id})

    fun detail(id:String):RunItem {
        val file=source(id)
        val j=read(file,ResultReadKind.DETAIL).use{JSONObject(it.readText())}
        require(j.getString("run_id")==id){"Identitas hasil tidak cocok"}
        return RunItem(file.parentFile!!,j)
    }
    /** Invoked only after Compare; skip large arrays even for the chosen 2–3 runs. */
    fun comparisons(ids:List<String>):List<RunItem> {
        require(ids.size in 2..3 && ids.distinct().size==ids.size){"Pilih dua atau tiga hasil"}
        return ids.map{id->val file=source(id)
            val j=ResultProjection.comparison(read(file,ResultReadKind.COMPARISON))
            require(j.getString("run_id")==id){"Identitas hasil tidak cocok"}
            RunItem(file.parentFile!!,j)
        }
    }
    @Synchronized fun remember(run:RunItem){
        val file=source(run.id)
        writeCache(file,RunSummary.from(run.json,file.lastModified()))
    }
    private fun read(file:File,kind:ResultReadKind):Reader {
        observeRead(file.parentFile!!.name,kind)
        return sourceReader(file)
    }
    private fun cached(file:File):RunSummary? = runCatching{
        val stored=AtomicFile(File(cache,"${file.parentFile!!.name}.json"))
        if(!stored.baseFile.isFile || stored.baseFile.length()>16_384)return@runCatching null
        val j=stored.openRead().bufferedReader(Charsets.UTF_8).use{JSONObject(it.readText())}
        if(j.optInt("schema")!=1 || j.optLong("source_bytes",-1)!=file.length() ||
            j.optLong("source_modified_ms",-1)!=file.lastModified())return@runCatching null
        RunSummary.from(j.getJSONObject("header"),file.lastModified()).also{require(it.id==file.parentFile!!.name)}
    }.getOrNull()
    private fun writeCache(file:File,summary:RunSummary){
        // Cache failure must never turn an already-saved evaluation into a failed save.
        runCatching{
            check(cache.isDirectory || cache.mkdirs())
            val atomic=AtomicFile(File(cache,"${summary.id}.json"))
            val value=JSONObject().put("schema",1).put("source_bytes",file.length())
                .put("source_modified_ms",file.lastModified()).put("header",summary.json())
            val out=atomic.startWrite()
            try{out.write(value.toString().toByteArray(Charsets.UTF_8));atomic.finishWrite(out)}
            catch(e:Exception){atomic.failWrite(out);throw e}
        }
    }
}

/** Streaming projection: unknown/nested bulk values are skipped before JSONObject creation. */
internal object ResultProjection {
    private sealed interface Shape
    private object Atom:Shape
    private object Atoms:Shape
    private object Labels:Shape
    private data class Fields(val fields:Map<String,Shape>):Shape
    private val headerFields=mapOf("run_id" to Atom,"display_name" to Atom,"started_at" to Atom,
        "model_id" to Atom,"dataset_id" to Atom,"mode" to Atom,"status" to Atom,
        "classification" to Fields(mapOf("accuracy" to Atom)),
        "performance" to Fields(mapOf("n_inferences" to Atom)))
    private val comparisonFields=headerFields+mapOf(
        "classification" to Atoms,"performance" to Atoms,"config" to Atoms,
        "measurement_details" to Atoms,"stream" to Atoms,
        "device_metadata" to Fields(mapOf("model" to Atom,"hardware" to Atoms)),
        "dataset_metadata" to Fields(mapOf("sha256" to Atom,"class_labels_ordered" to Labels)))
    fun header(input:Reader,modified:Long):RunSummary=RunSummary.from(project(input,Fields(headerFields)),modified)
    fun comparison(input:Reader):JSONObject=project(input,Fields(comparisonFields))
    private fun project(input:Reader,shape:Shape):JSONObject=JsonReader(input).use{reader->
        require(reader.peek()==JsonToken.BEGIN_OBJECT){"Format hasil tidak valid"}
        val result=value(reader,shape) as JSONObject
        require(reader.peek()==JsonToken.END_DOCUMENT){"Isi tambahan setelah hasil"}
        result
    }
    private fun value(reader:JsonReader,shape:Shape):Any {
        if(reader.peek()==JsonToken.NULL){reader.nextNull();return JSONObject.NULL}
        if(shape is Fields || shape===Atoms){
            if(reader.peek()!=JsonToken.BEGIN_OBJECT){reader.skipValue();return JSONObject.NULL}
            val result=JSONObject();reader.beginObject()
            while(reader.hasNext()){
                val key=reader.nextName()
                val selected=if(shape is Fields)shape.fields[key] else Atom
                if(selected==null || (selected===Atom && reader.peek() in listOf(JsonToken.BEGIN_ARRAY,JsonToken.BEGIN_OBJECT))){reader.skipValue()}
                else result.put(key,value(reader,selected))
            }
            reader.endObject();return result
        }
        if(shape===Labels){
            require(reader.peek()==JsonToken.BEGIN_ARRAY){"Urutan kelas tidak valid"}
            val out=JSONArray();reader.beginArray()
            while(reader.hasNext()){require(out.length()<4096){"Urutan kelas terlalu panjang"};out.put(reader.nextString())}
            reader.endArray();return out
        }
        return when(reader.peek()){
            JsonToken.STRING->reader.nextString()
            JsonToken.NUMBER->{val n=reader.nextString();n.toLongOrNull() ?: n.toDouble().also{require(it.isFinite())}}
            JsonToken.BOOLEAN->reader.nextBoolean()
            JsonToken.NULL->{reader.nextNull();JSONObject.NULL}
            else->{reader.skipValue();JSONObject.NULL}
        }
    }
}
