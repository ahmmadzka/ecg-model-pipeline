package id.ac.ecg.mobileedge.test

import android.content.Intent
import android.content.IntentFilter
import android.graphics.Rect
import android.os.BatteryManager
import android.os.PowerManager
import android.os.SystemClock
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import androidx.core.view.descendants
import androidx.core.widget.NestedScrollView
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.By
import androidx.test.uiautomator.UiDevice
import id.ac.ecg.mobileedge.MainActivity
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.EvaluationRepository
import id.ac.ecg.mobileedge.data.ModelItem
import id.ac.ecg.mobileedge.data.SessionPhase
import id.ac.ecg.mobileedge.data.TfliteSession
import id.ac.ecg.mobileedge.data.sha256
import id.ac.ecg.mobileedge.stream.StreamPreprocessor
import id.ac.ecg.mobileedge.stream.StreamProfile
import id.ac.ecg.mobileedge.ui.EvaluationViewModel
import id.ac.ecg.mobileedge.ui.ProcessingMode
import id.ac.ecg.mobileedge.ui.resultTitle
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import java.io.File
import java.util.regex.Pattern

/** A device-owned queue keeps the BLE connection across slots. */
class E04StreamTest {
    private val inst = InstrumentationRegistry.getInstrumentation()
    private val ctx = inst.targetContext
    private val app = ctx.packageName
    private val device = UiDevice.getInstance(inst)
    private val repo = EvaluationRepository(ctx)
    private val output = File(ctx.getExternalFilesDir(null), "e04_20261203").apply { mkdirs() }
    private val models = StreamProfile.e04Models.keys.toList()
    private val order = listOf(0,1,3,2, 1,2,0,3, 2,3,1,0, 3,0,2,1)
    private val names = listOf("ResNet18-1D", "LSTM 2×256", "MobileNetV2-1D α0,35", "GRU 2×208")

    private fun waitFor(label: String, millis: Long = 20_000, predicate: () -> Boolean) {
        val deadline = SystemClock.elapsedRealtime() + millis
        while (!predicate()) {
            check(SystemClock.elapsedRealtime() < deadline) { "Timeout: $label" }
            SystemClock.sleep(160)
        }
    }

    private fun write(file: File, value: JSONObject) {
        val temp = File(file.parentFile, file.name + ".writing")
        temp.writeText(value.toString(2))
        check(temp.renameTo(file))
    }

    private fun shot(directory: File, name: String) {
        check(device.takeScreenshot(File(directory, "$name.png"))) { "Screenshot failed: $name" }
    }

    private fun navigate(activity: MainActivity, id: Int) {
        (activity.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment).navController.navigate(id)
    }

    private fun readyThermal(start: Boolean): Boolean {
        val battery = ctx.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED)) ?: return false
        val plugged = battery.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0)
        val temp = battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MAX_VALUE)
        val tempOK = if (start) temp <= 380 else temp < 400
        return plugged and BatteryManager.BATTERY_PLUGGED_USB != 0 && tempOK &&
            (android.os.Build.VERSION.SDK_INT < 29 ||
                ctx.getSystemService(PowerManager::class.java).currentThermalStatus < PowerManager.THERMAL_STATUS_MODERATE)
    }

    private fun hostReady(): Boolean {
        val stamp = File(output, "host_heartbeat.txt").takeIf { it.isFile }?.readText()?.trim()?.toLongOrNull() ?: 0
        return System.currentTimeMillis() - stamp in -5_000..30_000 && !File(output, "stop_request").exists()
    }

    @Test fun verifyProfiles() {
        val observed = JSONArray()
        for ((index, id) in models.withIndex()) {
            val model = repo.modelItems().single { it.id == id }
            check(StreamProfile.rejection(model) == null)
            check(StreamProfile.preprocessor(model).profile == StreamPreprocessor.E04_PROFILE)
            check(sha256(File(model.folder,"model.tflite")) == StreamProfile.e04Models.getValue(id))
            for (field in listOf("sha256", "statistics_sha256", "pipeline_sha256")) {
                val changed = JSONObject(model.metadata.toString())
                (if (field == "sha256") changed else changed.getJSONObject("preprocessing_required")).put(field, "0".repeat(64))
                check(StreamProfile.rejection(ModelItem(id, model.folder, changed)) != null)
            }
            val start = SystemClock.elapsedRealtime()
            val reps = if (index == 1) 50 else 1
            TfliteSession(File(model.folder,"model.tflite"),model.metadata,4,"cpu").use { session ->
                session.verifyShapeAndType()
                val sample=StreamProfile.preprocessor(model).transform(DoubleArray(1300){ kotlin.math.sin(it*.035)*100 })
                repeat(reps) { check(session.invoke(sample).size == 3) }
            }
            observed.put(JSONObject().put("model_id",id).put("sha256",StreamProfile.e04Models.getValue(id))
                .put("fixture_invokes",reps).put("fixture_duration_ms",SystemClock.elapsedRealtime()-start))
        }
        write(File(output,"profile_acceptance.json"),JSONObject().put("status","PASS").put("physical_sensor",false)
            .put("models",observed))
    }

    @Test fun physical() {
        check(InstrumentationRegistry.getArguments().getString("physicalH10") == "true")
        check(JSONObject(File(output,"profile_acceptance.json").readText()).getString("status") == "PASS")
        check(!File(output,"completed.json").exists())
        device.wakeUp()
        device.executeShellCommand("wm dismiss-keyguard")
        lateinit var vm: EvaluationViewModel
        val progress = File(output, "progress.json")
        val expectedSensor = "A8532D21"
        val artifacts = File(output, "screenshots").apply { mkdirs() }
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                vm=ViewModelProvider(activity)[EvaluationViewModel::class.java]
                vm.streamCondition="Duduk"
                navigate(activity,R.id.streamFragment)
            }
            waitFor("device and model inventory") { vm.state.value.hardware != null && models.all { id -> vm.state.value.models.any{ it.id==id } } }
            fun prepare(index:Int) {
                scenario.onActivity { activity ->
                    navigate(activity,R.id.streamFragment)
                    vm.chooseModel(models[index]);vm.configure(4,"cpu");vm.streamCondition="Duduk"
                }
                waitFor("stream model selection") {
                    vm.state.value.modelId==models[index] && vm.state.value.threads==4 &&
                        vm.state.value.delegate=="cpu" && vm.state.value.mode==ProcessingMode.STREAM
                }
            }
            fun pair(document: Boolean) {
                if (vm.state.value.sensorReady && vm.polar.connected) return
                check(hostReady()) { "USB heartbeat before pairing" }
                scenario.onActivity { it.findViewById<View>(R.id.pairPolar).performClick() }
                // Runtime permission appears only when the unmodified device has not granted BLE access.
                val allow=By.res("com.android.permissioncontroller","permission_allow_button")
                waitFor("pairing dialog or permission") { device.hasObject(By.text("Polar H10")) || device.hasObject(allow) }
                if(device.hasObject(allow))device.findObject(allow).click()
                waitFor("pairing panel") { device.hasObject(By.text("Kondisi sesi *")) }
                if(document)shot(artifacts,"S01_mencari")
                waitFor("registered Polar H10", 18_000) { vm.state.value.sensors.any { it.first==expectedSensor } }
                val selected=vm.state.value.sensors.single { it.first==expectedSensor }
                if(document)shot(artifacts,"S01_ditemukan")
                scenario.onActivity { vm.connectPolar(selected.first) }
                waitFor("H10 ECG ready",45_000) { vm.state.value.sensorReady && vm.polar.connected }
                write(File(output,"pairing.json"),JSONObject().put("sensor_id",selected.first)
                    .put("condition","Duduk").put("time_ms",System.currentTimeMillis()))
                device.findObject(By.text("Selesai")).click()
                waitFor("connected preparation") { device.hasObject(By.text("Polar H10 · Terhubung")) }
            }
            fun slot(index:Int)=File(output,"slots/%02d".format(index+1))
            fun completed(index:Int)=File(slot(index),"complete.json").takeIf{it.isFile}?.let { JSONObject(it.readText()) }
            for ((index,model) in order.withIndex()) {
                if(completed(index)!=null)continue
                write(progress,JSONObject().put("status","WAITING_FOR_SENSOR").put("slot",index+1)
                    .put("model",names[model]).put("time_ms",System.currentTimeMillis()))
                prepare(model)
                pair(index==0)
                for(attempt in 1..2) {
                    val dir=File(slot(index),"attempt_$attempt")
                    val receipt=File(dir,"attempt.json")
                    if(receipt.isFile)continue
                    check(!dir.exists()){"An unsealed attempt exists: ${dir.name}"}
                    var stable=0L
                    while(stable==0L || SystemClock.elapsedRealtime()-stable<10_000) {
                        check(hostReady()){"USB or operator stop before next session"}
                        if(readyThermal(true) && vm.state.value.sensorReady){ if(stable==0L)stable=SystemClock.elapsedRealtime() }
                        else if(!vm.state.value.sensorReady){pair(false);stable=0}
                        else stable=0
                        SystemClock.sleep(250)
                    }
                    if(index==0 && attempt>1) {
                        for (name in listOf("S03_sinyal","S04_aktif","S06_ringkasan","S06_performa")) {
                            val old=File(artifacts,"$name.png")
                            if(old.exists())check(old.renameTo(File(slot(index),"attempt_1/$name.png")))
                        }
                    }
                    val capture = index==0
                    val captures=JSONObject()
                    fun record(name:String) {
                        val s=vm.state.value
                        shot(artifacts,name)
                        captures.put(name,JSONObject().put("time_ms",System.currentTimeMillis())
                            .put("active_ms",s.elapsedMs).put("samples",s.streamSnapshot?.samples?:0)
                            .put("windows",s.done).put("phase",s.phase.name))
                    }
                    if(capture) {
                        record("S02_siap")
                        scrollForward()
                        record("S02_konfigurasi_lanjutan")
                    }
                    dir.mkdirs()
                    scenario.onActivity { activity ->
                        vm.startStream("Duduk")
                        check(vm.controller.active)
                        navigate(activity,R.id.processFragment)
                    }
                    val deadline=SystemClock.elapsedRealtime()+510_000L
                    var lastProgress=0L
                    while(vm.state.value.busy) {
                        val s=vm.state.value
                        val now=SystemClock.elapsedRealtime()
                        val stop=when {
                            !hostReady()->"USB_HEARTBEAT_OR_STOP_REQUEST"
                            !readyThermal(false)->"DEVICE_RESOURCE_GUARD"
                            now>=deadline->"SESSION_TIMEOUT"
                            else->null
                        }
                        if(stop!=null)scenario.onActivity {vm.stop(stop)}
                        if(capture && !captures.has("S03_sinyal") && s.phase==SessionPhase.PREPARING &&
                            s.streamSnapshot?.run { phase=="Menyiapkan sinyal" && samples>0 } == true &&
                            device.hasObject(By.textContains("sampel diterima"))) record("S03_sinyal")
                        if(capture && !captures.has("S04_aktif") && s.phase==SessionPhase.RUNNING && s.done>=3 &&
                            device.hasObject(By.text("Pengamatan aktif"))) record("S04_aktif")
                        if(now-lastProgress>=3000) {
                            lastProgress=now
                            write(progress,JSONObject().put("status","RUNNING").put("slot",index+1)
                                .put("attempt",attempt).put("model",names[model]).put("phase",s.phase.name)
                                .put("active_ms",s.elapsedMs).put("windows",s.done).put("time_ms",System.currentTimeMillis()))
                        }
                        SystemClock.sleep(500)
                    }
                    val run=checkNotNull(vm.state.value.temporary) { vm.state.value.error ?: "No terminal result" }
                    val status=run.json.getString("status")
                    val reason=run.json.optString("stop_reason")
                    if(capture && status=="COMPLETED"){record("S06_ringkasan");scrollForward();record("S06_performa")}
                    if(status!="COMPLETED" && (reason.contains("sensor",true) || reason.contains("disconnected",true)))
                        shot(dir,"S05_sensor_terputus")
                    check(run.folder.copyRecursively(File(dir,"evidence"),overwrite=false))
                    val title="${names[model]} · Polar H10 · Blok ${index/4+1}" +
                        if(status=="COMPLETED")"" else " · Percobaan $attempt"
                    scenario.onActivity {vm.saveResult(title){}}
                    waitFor("saved UUID",30_000) { vm.state.value.run?.id==run.id && vm.state.value.temporary==null }
                    val result=JSONObject().put("uuid",run.id).put("slot",index+1).put("attempt",attempt)
                        .put("status",status).put("reason",reason).put("model_id",models[model]).put("title",title)
                        .put("captures",captures)
                    write(receipt,result)
                    if(status=="COMPLETED") {
                        write(File(slot(index),"complete.json"),result)
                        break
                    }
                    check(attempt==1 && !File(output,"stop_request").exists()) {"Sesi ${index+1} berhenti: $reason"}
                    waitFor("USB recovery",90_000) { hostReady() }
                    prepare(model)
                    if(!vm.state.value.sensorReady)pair(false)
                }
                check(completed(index)!=null) {"Sesi ${index+1} memerlukan pemeriksaan"}
            }
            captureSavedScreens(scenario,vm,checkNotNull(completed(0)),checkNotNull(completed(3)),artifacts)
            scenario.onActivity {vm.disconnectPolar()}
        }
        sealCampaign()
    }

    @Test fun archiveUnsealedFinalPreparation() {
        val slot = File(output, "slots/16")
        val attempt = File(slot, "attempt_2")
        val progress = JSONObject(File(output, "progress.json").readText())
        val lastProgress = progress.getLong("time_ms")
        check(!hostReady() && !File(output, "completed.json").exists())
        check(!File(slot, "complete.json").exists() && File(slot, "attempt_1/attempt.json").isFile)
        check(progress.getInt("slot") == 16 && progress.getInt("attempt") == 2)
        check(progress.getString("phase") == "PREPARING" && progress.getInt("windows") == 0)
        check(attempt.isDirectory && attempt.listFiles().orEmpty().isEmpty())
        val candidates = File(ctx.cacheDir, "pending_sessions").listFiles().orEmpty().filter { pending ->
            pending.isDirectory && pending.lastModified() in
                (attempt.lastModified() - 5_000)..(lastProgress + 5 * 60_000)
        }
        check(candidates.size <= 1) { "Multiple potentially related cached runs; leave evidence untouched" }
        val pending = candidates.singleOrNull()
        val pendingResult = pending?.let { File(it, "run_result.json") }?.takeIf { it.isFile }
            ?.let { JSONObject(it.readText()) }
        check(pendingResult == null || (pendingResult.getString("model_id") == models[1] &&
            pendingResult.getString("status") != "COMPLETED" &&
            pendingResult.getJSONObject("performance").getLong("active_duration_ms") == 0L))
        val archive = File(slot, "technical_recovery_attempt_2")
        check(archive.mkdir())
        pending?.let { check(it.copyRecursively(File(archive, "pending_snapshot"), overwrite = false)) }
        check(attempt.renameTo(File(archive, "unsealed_directory")))
        write(File(archive, "recovery.json"), JSONObject().put("status", "ARCHIVED_UNSEALED_PREPARATION")
            .put("slot", 16).put("attempt", 2).put("previous_progress", progress)
            .put("pending_uuid", pending?.name ?: JSONObject.NULL)
            .put("completed_results_changed", false).put("time_ms", System.currentTimeMillis()))
    }

    private fun sealCampaign() {
        val completed=File(output,"completed.json")
        if(completed.isFile)return
        val count=order.indices.count { File(output,"slots/%02d/complete.json".format(it+1)).isFile }
        if(count==order.size)write(completed,JSONObject().put("status","PASS").put("sessions",count)
            .put("physical_sensor",true).put("condition","Duduk").put("finished_ms",System.currentTimeMillis()))
    }

    private fun scrollForward() {
        device.swipe(device.displayWidth/2,device.displayHeight*3/4,device.displayWidth/2,device.displayHeight/3,32)
        SystemClock.sleep(250)
    }

    @Test fun documentSaved() {
        val first = JSONObject(File(output,"slots/01/complete.json").readText())
        val other = File(output,"slots/04/complete.json").takeIf { it.isFile }?.let { JSONObject(it.readText()) }
        val artifacts = File(output,"screenshots")
        device.wakeUp()
        device.executeShellCommand("wm dismiss-keyguard")
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm:EvaluationViewModel
            scenario.onActivity { activity ->
                activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                vm=ViewModelProvider(activity)[EvaluationViewModel::class.java]
            }
            captureSavedScreens(scenario,vm,first,other,artifacts)
        }
        sealCampaign()
    }

    private fun captureSavedScreens(scenario:ActivityScenario<MainActivity>, vm:EvaluationViewModel,
                                    first:JSONObject, other:JSONObject?, artifacts:File) {
        val ids=listOfNotNull(first.getString("uuid"),other?.getString("uuid"))
        val titles=ids.map {resultTitle(repo.savedRun(it).json)}
        scenario.onActivity { navigate(it,R.id.historyFragment) }
        val representative=By.text(titles[0])
        repeat(12) { if(!device.hasObject(representative))scrollForward() }
        waitFor("representative history entry"){device.hasObject(representative)}
        if(device.findObject(representative).visibleBounds.bottom>device.displayHeight*3/4){
            val x=device.displayWidth*3/4
            val y=device.displayHeight
            device.swipe(x,y*4/5,x,y*3/5,36)
            waitFor("complete history card"){device.hasObject(representative)}
        }
        shot(artifacts,"S08_riwayat")
        scenario.onActivity { vm.openSaved(ids[0]);navigate(it,R.id.resultsFragment) }
        waitFor("saved Stream result"){device.hasObject(By.text(titles[0]))}
        if(!File(artifacts,"S07_hasil_tersimpan.png").isFile)shot(artifacts,"S07_hasil_tersimpan")
        fun position(id:Int) {
            scenario.onActivity { activity ->
                val host=activity.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment
                val root=host.childFragmentManager.primaryNavigationFragment!!.requireView()
                val scroll=if(root is NestedScrollView)root else (root as ViewGroup).descendants
                    .filterIsInstance<NestedScrollView>().first()
                val label=scroll.findViewById<View>(id)
                val bounds=Rect(0,0,label.width,label.height)
                scroll.offsetDescendantRectToMyCoords(label,bounds)
                scroll.scrollTo(0,(bounds.top-60).coerceAtLeast(0))
            }
            SystemClock.sleep(200)
        }
        position(R.id.classificationDetail)
        shot(artifacts,"S06_detail_sesi_tersimpan")
        position(R.id.performanceGrid)
        shot(artifacts,"S06_detail_performa_tersimpan")
        val details=By.res(app,"togglePerformance")
        waitFor("saved performance details"){device.hasObject(details)}
        device.findObject(details).click()
        position(R.id.advancedGrid)
        waitFor("active duration visible"){device.hasObject(By.text("Durasi aktif"))}
        shot(artifacts,"S06_durasi_aktif_tersimpan")
        val archiveName="${ids[0]}_archive.zip"
        if(device.executeShellCommand("test -s /sdcard/Download/ECG_Stream_E04/$archiveName && echo saved").trim()!="saved"){
            val archive=By.res(app,"exportArchive")
            repeat(10){if(!device.hasObject(archive))scrollForward()}
            check(device.hasObject(archive))
            device.findObject(archive).click()
            waitFor("Stream ZIP picker"){device.currentPackageName?.contains("documentsui")==true}
            val folder=By.text("ECG_Stream_E04")
            val docs=device.currentPackageName.orEmpty()
            val toolbar=By.res(docs,"toolbar").hasDescendant(folder)
            if(!device.hasObject(toolbar)){
                if(!device.hasObject(folder)){
                    device.findObject(By.desc(Pattern.compile("(?i)show roots|tampilkan root|buka dari")))?.click()
                    val downloads=By.text(Pattern.compile("(?i)downloads?|unduhan"))
                    if(device.hasObject(downloads))device.findObject(downloads).click()
                }
                waitFor("project export folder"){device.hasObject(folder)}
                device.findObject(folder).click()
                waitFor("inside project folder"){device.hasObject(toolbar)}
            }
            shot(artifacts,"S07_pemilih_ekspor")
            val saveButton=By.text(Pattern.compile("(?i)simpan|save"))
            waitFor("ZIP save button"){device.hasObject(saveButton)}
            device.findObject(saveButton).click()
            waitFor("Stream ZIP exported"){vm.state.value.status=="Arsip hasil berhasil diekspor"}
            shot(artifacts,"S07_ekspor_selesai")
        }
        val documentation=JSONObject().put("representative_uuid",ids[0]).put("zip_name",archiveName)
        if(other==null) {
            write(File(output,"documentation.json"),documentation.put("comparison_order",JSONArray()))
            return
        }
        scenario.onActivity {navigate(it,R.id.comparisonFragment)}
        for(title in titles.sortedByDescending { if(it==titles[1]) 1 else 0 }){
            val row=By.text(title)
            repeat(14){if(!device.hasObject(row))scrollForward()}
            waitFor("Stream comparison row"){device.hasObject(row)}
            device.findObject(row).click()
        }
        device.findObject(By.text("Bandingkan")).click()
        waitFor("Stream comparison shown"){device.hasObject(By.text("Pilih hasil lain"))}
        shot(artifacts,"S09_komparasi")
        write(File(output,"documentation.json"),documentation.put("comparison_order",JSONArray(ids.reversed())))
    }
}
