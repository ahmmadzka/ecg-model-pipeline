package id.ac.ecg.mobileedge.ui
import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import id.ac.ecg.mobileedge.EcgApplication
import id.ac.ecg.mobileedge.data.*
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*
import java.io.File
import id.ac.ecg.mobileedge.stream.*

data class UiState(val mode: ProcessingMode = ProcessingMode.BATCH, val step: PreparationStep = PreparationStep.DATASET,
    val wave: WaveRecord? = null, val waveMessage: String? = null, val correct: Int = 0, val observedProcessed: Int = 0, val elapsedMs: Long = 0,
    val models: List<ModelItem> = emptyList(), val datasets: List<DatasetItem> = emptyList(),
    val modelId: String? = null, val datasetId: String? = null, val threads: Int = 1, val delegate: String = "cpu",
    val busy: Boolean = false, val status: String = "", val error: String? = null, val done: Int = 0, val total: Int = 0,
    val run: RunItem? = null, val pendingResult: Boolean = false,
    val loadingRunId:String?=null, val resultLoadError:String?=null, val requestedRunId:String?=null,
    val phase: SessionPhase = SessionPhase.IDLE, val temporary: RunItem? = null,
    val macroF1: Double? = null, val confidence: Double? = null, val sensorStatus:String = "Belum terhubung",
    val sensors:List<Pair<String,String>> = emptyList(), val sensorReady:Boolean = false, val sensorBattery:Int? = null,
    val streamSnapshot:StreamSnapshot? = null,
    val hardware: HardwareProfile? = null, val samples: List<ResourceSample> = emptyList()) {
    val model get() = models.find { it.id == modelId }
    val dataset get() = datasets.find { it.id == datasetId }
    val incompatible get() = compatibility(model, dataset)
    val d23Batch get() = mode == ProcessingMode.BATCH && model?.let(D23Profile::selected) == true
    val threadChoices get() = BatchExecutionPolicy.threadChoices(d23Batch, hardware?.threadLimit ?: 1)
    val configurationRejection get() = BatchExecutionPolicy.rejection(d23Batch, threads, delegate, hardware?.threadLimit ?: 1)
}
class EvaluationViewModel(app: Application) : AndroidViewModel(app) {
    val controller = EvaluationSessionController()
    var streamCondition="Duduk"
    private var streamEvaluator:StreamEvaluator? = null
    val polar = PolarConnectionManager(app,viewModelScope,
        {type,detail ->
            streamEvaluator?.event(type,detail)
            if(type in listOf("disconnected","stream_ended","ecg_unavailable") && controller.active && state.value.mode==ProcessingMode.STREAM) controller.stop(type)
            mutable.update{it.copy(sensorStatus=when(type){"connecting"->"Menghubungkan H10 $detail";"connected"->"Terhubung; menunggu kesiapan ECG";"ecg_ready"->"Polar H10 siap";"scanning"->"Mencari Polar H10…";"scan_completed"->if(it.sensorReady)"Polar H10 siap" else detail;"disconnected"->"Sensor terputus: $detail";"ecg_unavailable"->"ECG belum siap: $detail";else->it.sensorStatus},sensorReady=type=="ecg_ready" || (type !in listOf("connecting","disconnected","ecg_unavailable") && it.sensorReady),sensorBattery=when(type){"sensor_battery"->detail.toIntOrNull();"connecting","disconnected"->null;else->it.sensorBattery})}
        }, {points->streamEvaluator?.accept(points)},
        {info->mutable.update{it.copy(sensors=(it.sensors.filterNot{row->row.first==info.deviceId}+Pair(info.deviceId,"Polar H10 · ${info.deviceId}")).takeLast(30))}},
        {error->if(controller.active && state.value.mode==ProcessingMode.STREAM)controller.stop("Sensor: ${error.message}");mutable.update{it.copy(sensorStatus="Sensor gagal: ${error.message}",sensorReady=false)}})
    private var savedDetailJob:Job?=null
    private var savedDetailToken=0L
    private var previewJob: Job? = null
    private var previewToken = 0L
    private val repository = (app as EcgApplication).repository
    private val mutable = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = mutable.asStateFlow()
    init { viewModelScope.launch {
        refresh()
        val hardware = withContext(Dispatchers.IO) { HardwareProbe.inspect(app) }
        mutable.update { normalizeConfiguration(it.copy(hardware=hardware)) }
    } }
    private suspend fun refresh() {
        val (models, datasets) = withContext(Dispatchers.IO) { repository.modelItems() to repository.datasetItems() }
        mutable.update { normalizeConfiguration(it.copy(models = models, datasets = datasets,
            modelId = it.modelId?.takeIf { id -> models.any { m -> m.id == id } } ?: models.firstOrNull()?.id,
            datasetId = it.datasetId?.takeIf { id -> datasets.any { d -> d.id == id } } ?: datasets.firstOrNull()?.id)) }
    }
    private fun task(block: suspend () -> Unit) {
        if (state.value.busy) return
        mutable.update { it.copy(busy = true, error = null) }
        viewModelScope.launch {
            try { block() } catch (e: CancellationException) { throw e } catch (e: Exception) { mutable.update { it.copy(error = e.message ?: e.javaClass.simpleName, status = "Operasi ditolak/gagal") } }
            finally { mutable.update { it.copy(busy = false) } }
        }
    }
    fun upload(uri: Uri, model: Boolean) = task {
        check(!controller.unresolved) { "Simpan atau buang hasil sebelum impor." }
        mutable.update { it.copy(status = "Mengekstrak dan memverifikasi paket…") }
        val message = repository.importPackage(uri, model); refresh(); mutable.update { it.copy(status = message) }
    }
    fun remove(folder: File) = task { check(!controller.unresolved) { "Selesaikan sesi sebelum menghapus sumber" };repository.delete(folder); refresh(); mutable.update { it.copy(status = "Item dihapus") } }
    private fun normalizeConfiguration(s: UiState): UiState = s.copy(
        threads=s.threadChoices.lastOrNull { it<=s.threads } ?: s.threadChoices.first(),
        delegate=if(s.d23Batch) "cpu" else s.delegate)
    fun chooseModel(id: String?) {
        if(!state.value.busy && !controller.unresolved && state.value.modelId!=id) mutable.update { normalizeConfiguration(it.copy(modelId=id,wave=it.wave?.copy(predicted=null),correct=0,observedProcessed=0,done=0,total=0,elapsedMs=0)) }
    }
    fun chooseDataset(id: String?) {
        if(state.value.busy || controller.unresolved || state.value.datasetId==id && state.value.wave!=null)return
        mutable.update { it.copy(datasetId=id,wave=null) }
    }
    fun chooseMode(mode: ProcessingMode): Boolean {
        if(state.value.busy || controller.unresolved)return false
        mutable.update { normalizeConfiguration(it.copy(mode=mode,modelId=if(mode==ProcessingMode.STREAM && StreamProfile.rejection(it.model)!=null)it.models.firstOrNull{m->StreamProfile.rejection(m)==null}?.id ?: it.modelId else it.modelId)) }; return true
    }
    fun step(value: PreparationStep) { if(!state.value.busy)mutable.update{it.copy(step=value)} }
    private fun waveRate(dataset: DatasetItem): Double {
        val rate=dataset.metadata.optDouble("sampling_rate_hz",if(dataset.shape.first()==2500)250.0 else Double.NaN)
        require(rate.isFinite() && rate>0){"Frékuensi sampel dataset tidak tersedia"};return rate
    }
    fun preview(index: Int) {
        if(state.value.busy)return
        val dataset=state.value.dataset ?: return
        if(index !in 0 until dataset.count)return
        previewJob?.cancel(); val token=++previewToken
        previewJob=viewModelScope.launch {
            try {
                val record=withContext(Dispatchers.IO) {
                    verifyHash(dataset.metadata.getString("sha256"),dataset.actualHash())
                    val label=Csv.labels(File(dataset.folder,"labels.csv"),dataset.classes,dataset.count)[index]
                    val values=dataset.openReader().use{it.sample(index)}
                    WaveRecord(index,label.id,label.name,state.value.temporary?.json?.optJSONObject("classification")?.optJSONArray("predictions")?.let{rows->if(index<rows.length())rows.getJSONObject(index).optString("pred_label") else null},values,waveRate(dataset),dataset.count)
                }
                if(token==previewToken && !state.value.busy)mutable.update{current->
                    val prediction=current.temporary?.json?.optJSONObject("classification")?.optJSONArray("predictions")?.let{rows->if(index<rows.length())rows.getJSONObject(index).optJSONArray("probabilities")else null}
                    val confidence=prediction?.let{values->(0 until values.length()).maxOfOrNull{values.getDouble(it)}}
                    current.copy(wave=record,waveMessage=null,confidence=confidence)
                }
            } catch(e:CancellationException){throw e} catch(e:Exception){if(token==previewToken)mutable.update{it.copy(wave=null,waveMessage="Sumber ECG tidak tersedia: ${e.message}")}}
        }
    }
    fun savedWave(run: RunItem, id: String, ready: (WaveRecord?,String?)->Unit) {
        viewModelScope.launch {
            try {
                val record=withContext(Dispatchers.IO) {
                    val metadata=run.json.getJSONObject("dataset_metadata")
                    val dataset=repository.datasetItems().find{it.id==run.json.getString("dataset_id") && it.metadata.getString("sha256")==metadata.getString("sha256")} ?: error("Dataset tidak tersedia atau identitasnya berbeda")
                    verifyHash(metadata.getString("sha256"),dataset.actualHash())
                    val labels=Csv.labels(File(dataset.folder,"labels.csv"),dataset.classes,dataset.count)
                    val index=labels.indexOfFirst{it.id==id};require(index>=0){"Rekaman tidak ditemukan"}
                    val rows=run.json.getJSONObject("classification").getJSONArray("predictions")
                    val prediction=(0 until rows.length()).map{rows.getJSONObject(it)}.first{it.getString("record_id")==id}.getString("pred_label")
                    WaveRecord(index,id,labels[index].name,prediction,dataset.openReader().use{it.sample(index)},waveRate(dataset),dataset.count)
                }
                ready(record,null)
            } catch(e:CancellationException){throw e} catch(e:Exception){ready(null,"Sumber ECG tidak tersedia: ${e.message}")}
        }
    }
    fun savedRuns(ready:(List<RunSummary>)->Unit, failed:(String)->Unit={}):Job = viewModelScope.launch {
        try{ready(withContext(Dispatchers.IO){repository.runSummaries()})}
        catch(e:CancellationException){throw e}catch(e:Exception){failed(e.message ?: "Riwayat tidak dapat dibaca")}
    }
    fun comparison(ids:List<String>,ready:(List<RunItem>)->Unit,failed:(String)->Unit):Job = viewModelScope.launch {
        try{ready(withContext(Dispatchers.IO){repository.comparisonRuns(ids)})}
        catch(e:CancellationException){throw e}catch(e:Exception){failed(if(e is java.io.FileNotFoundException)"Hasil yang dipilih tidak lagi tersedia." else "Data perbandingan tidak dapat dibaca.")}
    }
    fun releaseSavedDetail(){
        savedDetailJob?.cancel();++savedDetailToken
        mutable.update{it.copy(run=null,loadingRunId=null,resultLoadError=null,requestedRunId=null)}
    }

    fun configure(threads: Int = state.value.threads, delegate: String = state.value.delegate) {
        if(state.value.busy || controller.unresolved)return
        val proposed=state.value.copy(threads=threads,delegate=delegate)
        val reason=proposed.configurationRejection
        if(reason!=null){mutable.update{it.copy(error=reason)};return}
        mutable.update { it.copy(threads = threads, delegate = delegate) }
    }
    fun showSavedResult(){if(!state.value.busy){
        if(state.value.run!=null)mutable.update{it.copy(pendingResult=true)}
        else savedRuns({rows->rows.firstOrNull()?.let{openSaved(it.id);mutable.update{state->state.copy(pendingResult=true)}}})
    }}
    fun history(ready:(List<Pair<String,String>>)->Unit){viewModelScope.launch{val rows=withContext(Dispatchers.IO){repository.runHistory()};ready(rows)}}
    fun openSaved(id:String){
        savedDetailJob?.cancel();val token=++savedDetailToken
        mutable.update{it.copy(run=null,loadingRunId=id,requestedRunId=id,resultLoadError=null)}
        savedDetailJob=viewModelScope.launch {
            try{val run=withContext(Dispatchers.IO){repository.savedRun(id)}
                if(token==savedDetailToken)mutable.update{it.copy(run=run,loadingRunId=null,resultLoadError=null)}
            }catch(e:CancellationException){throw e}catch(e:Exception){
                if(token==savedDetailToken)mutable.update{it.copy(run=null,loadingRunId=null,resultLoadError=if(e is java.io.FileNotFoundException)"Berkas hasil tidak tersedia." else "Data hasil tidak dapat dibaca.")}
            }
        }
    }
    fun clearError() { mutable.update { it.copy(error = null) } }
    fun markResultShown() { mutable.update { it.copy(pendingResult = false) } }
    fun start() {
        val selected=state.value
        if(selected.mode!=ProcessingMode.BATCH || selected.busy || controller.unresolved || selected.incompatible!=null || selected.hardware==null)return
        selected.configurationRejection?.let { reason -> mutable.update{it.copy(error=reason)};return }
        launchSession {
            val result=repository.evaluateObserved(selected.model!!,selected.dataset!!,
                if(selected.delegate=="nnapi")1 else selected.threads,selected.delegate,selected.hardware,
                {sample->mutable.update{it.copy(samples=(it.samples+sample).takeLast(400),elapsedMs=sample.elapsedMs.toLong())}},
                {done,total,text->mutable.update{it.copy(done=done,total=total,status=text,phase=controller.phase)}},
                {r->mutable.update{it.copy(wave=WaveRecord(r.index,r.id,r.actual,r.predicted,r.values,selected.model!!.metadata.getJSONObject("preprocessing_required").getDouble("sampling_rate_hz"),selected.dataset!!.count),
                    correct=r.correct,observedProcessed=r.processed,elapsedMs=r.elapsedMs,macroF1=r.macroF1,confidence=r.confidence)}},controller)
            val c=result.json.getJSONObject("classification");val rows=c.getJSONArray("predictions")
            mutable.update{it.copy(correct=(0 until rows.length()).count{i->rows.getJSONObject(i).let{r->r.getString("true_label")==r.getString("pred_label")}},
                confidence=if(rows.length()==0)null else rows.getJSONObject(rows.length()-1).getJSONArray("probabilities").let{a->(0 until a.length()).maxOf{a.getDouble(it)}},observedProcessed=rows.length(),done=rows.length(),total=selected.dataset!!.count,macroF1=if(rows.length()==0)null else c.optDouble("macro_f1"),elapsedMs=result.json.getJSONObject("performance").getLong("active_duration_ms"))}
            result
        }
    }
    fun startStream(condition:String) {
        val selected=state.value
        if(selected.mode!=ProcessingMode.STREAM || selected.busy || controller.unresolved || selected.hardware==null || !selected.sensorReady || StreamProfile.rejection(selected.model)!=null)return
        if(StreamCondition.parse(condition)==null){mutable.update{it.copy(error="Pilih kondisi sesi terlebih dahulu.")};return}
        launchSession {
            val evaluator=StreamEvaluator(repository,controller);streamEvaluator=evaluator
            try {evaluator.evaluate(selected.model!!,if(selected.delegate=="nnapi")1 else selected.threads,selected.delegate,selected.hardware,polar,condition,
                {sample->mutable.update{it.copy(samples=(it.samples+sample).takeLast(400))}},
                {snap->mutable.update{it.copy(streamSnapshot=snap,status=snap.phase,phase=controller.phase,elapsedMs=snap.elapsedMs,done=snap.windows,confidence=snap.confidence,
                    wave=snap.values?.let{v->WaveRecord(0,"Jendela ${snap.windows}","Tanpa ground truth",snap.prediction,v,100.0,1)})}})
            } finally {streamEvaluator=null}
        }
    }
    private fun launchSession(block:suspend ()->RunItem) {
        controller.begin();previewJob?.cancel();++previewToken
        mutable.update{it.copy(busy=true,phase=SessionPhase.PREPARING,temporary=null,done=0,total=0,correct=0,observedProcessed=0,elapsedMs=0,macroF1=null,confidence=null,
            wave=null,samples=emptyList(),streamSnapshot=null,error=null,status="Menyiapkan 50 warm-up invoke")}
        viewModelScope.launch {
            try {
                val result=block();if(result.json.optString("status")=="FAILED")controller.fail() else controller.finish()
                mutable.update{it.copy(temporary=result,phase=controller.phase,status=if(controller.stopReason==null)"Evaluasi selesai — belum disimpan" else "Sesi tidak lengkap: ${controller.stopReason}")}
            } catch(e:CancellationException){throw e} catch(e:Exception){android.util.Log.e("EcgSession","Evaluation failed",e);controller.fail();mutable.update{it.copy(phase=SessionPhase.FAILED,error=e.message ?: "Evaluasi gagal. Silakan coba kembali.",status="Sesi gagal: ${e.message}")}}
            finally {mutable.update{it.copy(busy=false)}}
            val final=state.value.temporary
            if(final!=null && state.value.mode==ProcessingMode.BATCH){
                val rows=final.json.getJSONObject("classification").getJSONArray("predictions")
                if(rows.length()>0)savedWave(final,rows.getJSONObject(rows.length()-1).getString("record_id")){wave,message->if(state.value.temporary?.id==final.id)mutable.update{it.copy(wave=wave,waveMessage=message)}}
            }
        }
    }
    fun stop(reason:String="Dihentikan pengguna") {if(controller.active){controller.stop(reason);mutable.update{it.copy(status="Menghentikan sesi…")}}}
    fun saveResult(name:String="",ready:()->Unit) {
        val result=state.value.temporary ?: return
        task {val saved=repository.save(result,name);controller.saved();mutable.update{it.copy(run=saved,temporary=null,phase=SessionPhase.SAVED,status="Hasil disimpan")};ready()}
    }
    fun defaultResultName(ready:(String)->Unit){viewModelScope.launch{try{val name=withContext(Dispatchers.IO){repository.nextResultName()};ready(name)}catch(e:Exception){mutable.update{it.copy(error=e.message)}}}}
    fun discardResult(ready:()->Unit) {
        if(controller.active)return
        task {repository.discard(state.value.temporary);controller.discard();mutable.update{it.copy(temporary=null,phase=SessionPhase.DISCARDED,wave=null,status="Hasil sementara dibuang")};ready()}
    }
    fun scanPolar(){if(controller.active)return;mutable.update{it.copy(sensors=emptyList())};runCatching{polar.search()}.onFailure{e->mutable.update{it.copy(sensorStatus="Tidak dapat scan: ${e.message}")}}}
    fun connectPolar(id:String){if(controller.active)return;runCatching{polar.connect(id)}.onFailure{e->mutable.update{it.copy(sensorStatus="Koneksi gagal: ${e.message}")}}}
    fun disconnectPolar(){if(!controller.active)polar.disconnect()}
    override fun onCleared(){polar.close();super.onCleared()}
    fun exportArchive(uri:Uri)=task{repository.exportArchive(state.value.run ?: error("Pilih hasil"),uri);mutable.update{it.copy(status="Arsip hasil berhasil diekspor")}}
    fun export(uri: Uri, name: String, completed: () -> Unit) = task {
        repository.export(state.value.run ?: error("Belum ada hasil"), name, uri)
        mutable.update { it.copy(status = "$name berhasil diekspor") }; completed()
    }
}
