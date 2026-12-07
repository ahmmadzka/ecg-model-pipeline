package id.ac.ecg.mobileedge.test

import android.net.Uri
import android.content.Intent
import android.graphics.Rect
import android.os.SystemClock
import android.provider.DocumentsContract
import android.view.WindowManager
import android.widget.ScrollView
import android.widget.TextView
import androidx.core.widget.NestedScrollView
import androidx.core.view.descendants
import androidx.activity.result.contract.ActivityResultContracts
import androidx.lifecycle.ViewModelProvider
import androidx.navigation.fragment.NavHostFragment
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.uiautomator.By
import androidx.test.uiautomator.UiDevice
import id.ac.ecg.mobileedge.MainActivity
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.EvaluationRepository
import id.ac.ecg.mobileedge.ui.EvaluationViewModel
import id.ac.ecg.mobileedge.ui.resultTitle
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Test
import java.io.File
import java.util.concurrent.atomic.AtomicReference
import java.util.regex.Pattern
import java.security.MessageDigest

/** Screenshots from the installed app. The measurement evaluator runs in a different test. */
class FinalBatchEvidenceTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private val device = UiDevice.getInstance(instrumentation)
    private val root = File(context.getExternalFilesDir(null), "d23_phone_targets_20261105")
    private val repo = EvaluationRepository(context)
    private val app = "id.ac.ecg.mobileedge"

    private fun waitFor(label: String, timeout: Long = 15_000, condition: () -> Boolean) {
        val limit = SystemClock.elapsedRealtime() + timeout
        while (!condition()) {
            check(SystemClock.elapsedRealtime() < limit) { "Timeout: $label" }
            Thread.sleep(40)
        }
    }

    private fun navigate(activity: MainActivity, destination: Int) {
        val nav = activity.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment
        nav.navController.navigate(destination)
    }

    private fun snap(out: File, name: String) {
        check(device.currentPackageName == app || device.currentPackageName == "com.google.android.documentsui" ||
              device.currentPackageName == "com.android.documentsui") { "Unexpected foreground app" }
        check(device.takeScreenshot(File(out, "$name.png"))) { "Screenshot failed: $name" }
    }

    private fun write(file: File, value: JSONObject) {
        val tmp = File(file.parentFile, "${file.name}.writing")
        tmp.writeText(value.toString(2))
        check(tmp.renameTo(file))
    }

    private fun job(): Pair<JSONObject, File> {
        val id = InstrumentationRegistry.getArguments().getString("job") ?: error("job required")
        require(id.matches(Regex("[A-Za-z0-9_-]+")))
        return JSONObject(File(root, "jobs/$id.json").readText()) to
            File(root, "evidence/$id").apply { mkdirs() }
    }

    private fun startScreen() {
        device.wakeUp()
        device.executeShellCommand("wm dismiss-keyguard")
    }

    private fun scrollTo(selector: androidx.test.uiautomator.BySelector): Boolean {
        repeat(14) {
            if (device.hasObject(selector)) return true
            device.swipe(device.displayWidth / 2, device.displayHeight * 4 / 5,
                device.displayWidth / 2, device.displayHeight / 3, 25)
            Thread.sleep(130)
        }
        return device.hasObject(selector)
    }

    private fun scrollPane(forward: Boolean, repeats: Int = 1) {
        val y = device.displayHeight
        repeat(repeats) {
            device.swipe(device.displayWidth / 2, if (forward) y * 3 / 4 else y / 3,
                device.displayWidth / 2, if (forward) y / 3 else y * 3 / 4, 32)
            Thread.sleep(220)
        }
    }

    @Test fun captureBatch() {
        val (job, out) = job()
        val finished = File(out, "UI_COMPLETE.json")
        if (finished.isFile) return
        val name = job.optString("display_name")
        val demo = name.isNotBlank()
        // A completed save can precede the USB receipt. Keep the saved UUID and never repeat that run.
        if (demo) {
            val previous = repo.runSummaries().singleOrNull { it.displayName == name }
            if (previous != null) {
                write(finished, JSONObject().put("status", "RECOVERED").put("run_id", previous.id)
                    .put("display_name", name))
                return
            }
        }
        startScreen()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm: EvaluationViewModel
            scenario.onActivity { activity ->
                activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                vm = ViewModelProvider(activity)[EvaluationViewModel::class.java]
                navigate(activity, R.id.evaluateFragment)
            }
            waitFor("hardware and catalogue") {
                val state = vm.state.value
                state.hardware != null && state.models.any { it.id == job.getString("model") } &&
                    state.datasets.any { it.id == job.getString("dataset") }
            }
            val wantedModel = job.getString("model")
            val wantedDataset = job.getString("dataset")
            val rejection = job.optBoolean("expect_rejection")
            waitFor("Batch preparation shown") { device.hasObject(By.text("Batch Processing")) }
            fun select() = scenario.onActivity {
                vm.chooseModel(wantedModel)
                vm.chooseDataset(wantedDataset)
                vm.configure(4, "cpu")
            }
            select()
            waitFor("configuration $wantedModel / $wantedDataset") {
                val state = vm.state.value
                val selected = state.modelId == wantedModel && state.datasetId == wantedDataset &&
                    state.threads == 4 && state.delegate == "cpu" && (state.incompatible != null) == rejection
                if (!selected) select()
                selected
            }
            Thread.sleep(350)
            if (rejection) {
                val reason = requireNotNull(vm.state.value.incompatible)
                val message = By.res(app, "compatibility").textContains("Pilih model atau paket lain.")
                check(scrollTo(message))
                check(!device.findObject(message).text.contains("D23"))
                val start = device.findObject(By.res(app, "start"))
                check(start == null || !start.isEnabled)
                snap(out, "F02_paket_ditolak")
                write(finished, JSONObject().put("status", "REJECTED_AS_EXPECTED").put("reason", reason))
                return
            }
            snap(out, "B01_persiapan")
            device.swipe(device.displayWidth / 2, device.displayHeight * 4 / 5,
                device.displayWidth / 2, device.displayHeight / 3, 20)
            Thread.sleep(300)
            snap(out, "B01_konfigurasi")
            if (job.optBoolean("presentation_only")) {
                write(finished, JSONObject().put("status", "PRESENTATION_ONLY"))
                return
            }
            scenario.onActivity { activity ->
                val state = vm.state.value
                check(state.modelId == job.getString("model") && state.datasetId == job.getString("dataset") &&
                      state.threads == 4 && state.delegate == "cpu" && state.incompatible == null)
                vm.start()
                check(vm.controller.unresolved) { "Batch did not start" }
                navigate(activity, R.id.processFragment)
            }
            var captured = false
            val progress = Pattern.compile("[1-9][0-9]* / [1-9][0-9]* rekaman")
            val before = SystemClock.elapsedRealtime()
            try {
                while (SystemClock.elapsedRealtime() - before < 180_000) {
                    val state = vm.state.value
                    if (state.busy && state.done > 0 && device.hasObject(By.text("Evaluasi berjalan")) &&
                        device.hasObject(By.text(progress))) {
                        snap(out, "B02_aktif")
                        captured = vm.state.value.busy && device.hasObject(By.text("Evaluasi berjalan"))
                        if (!captured) File(out, "B02_aktif.png").delete()
                        if (captured) {
                            write(File(out, "B02_STATE.json"), JSONObject().put("done", state.done)
                                .put("total", state.total).put("time", System.currentTimeMillis()))
                            break
                        }
                    }
                    if (!state.busy && state.temporary != null) break
                    Thread.sleep(20)
                }
            } finally {
                if (!demo || !captured) scenario.onActivity { if (vm.controller.active) vm.stop("Dokumentasi Batch") }
            }
            if (job.optBoolean("thesis_batch") && demo && captured &&
                scrollTo(By.text("Langsung")) && vm.state.value.busy) {
                snap(out, "B03_telemetri_aktif")
            }
            waitFor("terminal Batch", 180_000) { !vm.state.value.busy && vm.state.value.temporary != null }
            if (!demo || !captured) {
                val pending = vm.state.value.temporary!!
                val status = pending.json.getString("status")
                snap(out, "F04_sebelum_dibuang")
                val complete = AtomicReference(false)
                val discard = device.findObject(By.text("Buang hasil"))
                if (discard != null) {
                    discard.click()
                    waitFor("discard confirmation") { device.hasObject(By.text("Buang hasil ini?")) }
                    snap(out, "F04_konfirmasi")
                    val confirm = device.findObject(By.text(Pattern.compile("(?i)ya|buang|hapus|lanjutkan")))
                    if (confirm != null) confirm.click() else device.pressBack()
                }
                if (vm.state.value.temporary != null) scenario.onActivity { vm.discardResult { complete.set(true) } }
                waitFor("discard temporary evidence") { !pending.folder.exists() && vm.state.value.temporary == null }
                if (job.optBoolean("thesis_batch")) {
                    check(repo.runSummaries().none { it.id == pending.id })
                    scenario.onActivity { navigate(it, R.id.historyFragment) }
                    waitFor("history after discard") { device.hasObject(By.text("Komparasi hasil")) }
                    snap(out, "F04_riwayat_setelah_dibuang")
                }
                write(finished, JSONObject().put("status", if (captured) "CAPTURED" else "MISSED")
                    .put("terminal_status", status).put("run_id", pending.id).put("discarded", true))
                return
            }
            check(vm.state.value.temporary!!.json.getString("status") == "COMPLETED")
            if (job.optBoolean("thesis_batch")) scrollPane(false, 3)
            snap(out, "B04_selesai_sementara")
            if (job.optBoolean("thesis_batch")) {
                scenario.onActivity { activity ->
                    val host = activity.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment
                    val rootView = host.childFragmentManager.primaryNavigationFragment!!.requireView() as android.view.ViewGroup
                    val scroll = rootView.getChildAt(0) as ScrollView
                    val heading = scroll.descendants.filterIsInstance<TextView>().first { it.text == "Ringkasan sesi" }
                    val bounds = Rect(0, 0, heading.width, heading.height)
                    scroll.offsetDescendantRectToMyCoords(heading, bounds)
                    scroll.scrollTo(0, (bounds.top - heading.height * 2).coerceAtLeast(0))
                }
                waitFor("final summary in viewport") { device.findObject(By.text("Macro-F1"))?.visibleBounds?.height()?.let { it >= 24 } == true }
                snap(out, "B04_ringkasan_akhir")
            }
            val save = device.findObject(By.text("Simpan Hasil")) ?: error("Save control unavailable")
            save.click()
            waitFor("save dialog") { device.hasObject(By.desc("Nama hasil")) }
            device.findObject(By.desc("Nama hasil")).text = name
            waitFor("result name visible") { device.findObject(By.desc("Nama hasil"))?.text == name }
            snap(out, "B05_nama_hasil")
            device.findObject(By.text("Simpan")).click()
            var runId = ""
            waitFor("saved result") {
                runId = repo.runSummaries().singleOrNull { it.displayName == name }?.id.orEmpty()
                runId.isNotEmpty() && !vm.controller.unresolved
            }
            val run = repo.savedRun(runId)
            runBlocking {
                repo.export(run, "run_result.json", Uri.fromFile(File(out, "run_result.json")))
                repo.export(run, "predictions.csv", Uri.fromFile(File(out, "predictions.csv")))
                repo.exportArchive(run, Uri.fromFile(File(out, "batch_archive.zip")))
            }
            write(finished, JSONObject().put("status", "SAVED").put("run_id", runId).put("display_name", name))
        }
    }

    @Test fun captureCatalogue() {
        val (job, out) = job()
        startScreen()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm: EvaluationViewModel
            scenario.onActivity { vm = ViewModelProvider(it)[EvaluationViewModel::class.java] }
            waitFor("app open") { device.currentPackageName == app }
            Thread.sleep(500)
            snap(out, "A01_A02_awal_mode")
            for ((destination, prefix) in listOf(R.id.modelsFragment to "A03_model", R.id.datasetsFragment to "A05_dataset")) {
                scenario.onActivity { navigate(it, destination) }
                Thread.sleep(600)
                snap(out, prefix)
                device.swipe(device.displayWidth/2, device.displayHeight*4/5, device.displayWidth/2, device.displayHeight/3, 25)
                Thread.sleep(350)
                snap(out, "${prefix}_bawah")
                val model = destination == R.id.modelsFragment
                val titles = job.optJSONArray(if (model) "catalogue_models" else "catalogue_datasets")
                if (titles != null) for (index in 0 until titles.length()) {
                    val title = titles.getString(index)
                    device.findObject(By.res(app, "catalogueSearch")).text = title
                    waitFor("catalogue item $title") { device.hasObject(By.res(app, "itemTitle").text(title)) }
                    snap(out, "${prefix}_${index + 1}")
                }
                val id = job.optString(if (model) "example_model" else "example_dataset")
                if (id.isNotBlank()) {
                    val field = device.findObject(By.res(app, "catalogueSearch"))
                    val title = job.optString(if (model) "example_model_title" else "example_dataset_title")
                    field?.text = title
                    Thread.sleep(250)
                    if (title.isNotBlank() && device.hasObject(By.text(title))) snap(out, if (model) "A04_detail_model" else "A06_detail_dataset")
                }
                val upload = device.findObject(By.res(app, "upload"))
                if (upload != null) captureImport(scenario, vm, job, out, model, id)
            }
            val obj = JSONObject().put("status", "CAPTURED").put("model", job.optString("model"))
            write(File(out, "UI_COMPLETE.json"), obj)
        }
    }

    private fun captureImport(scenario: ActivityScenario<MainActivity>, vm: EvaluationViewModel,
                              job: JSONObject, out: File, model: Boolean, id: String) {
        val file = job.optString(if (model) "model_download" else "dataset_download")
        val cleanFolder = job.optString("downloads_folder")
        if (file.isEmpty() || cleanFolder.isEmpty()) return
        val label = if (model) "A07" else "A08"
        val initial = DocumentsContract.buildDocumentUri("com.android.externalstorage.documents",
            "primary:Download/$cleanFolder")
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).addCategory(Intent.CATEGORY_OPENABLE)
            .setType("*/*").putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("application/zip",
                "application/x-zip-compressed", "application/octet-stream"))
            .putExtra(DocumentsContract.EXTRA_INITIAL_URI, initial)
        scenario.onActivity { activity ->
            activity.isExternalPicker = true
            activity.activityResultRegistry.register("batch_zip_$label",
                ActivityResultContracts.StartActivityForResult()) { result ->
                activity.isExternalPicker = false
                result.data?.data?.let { vm.upload(it, model) }
            }.launch(intent)
        }
        waitFor("Android document picker") { device.currentPackageName?.contains("documentsui") == true }
        val match = By.text(file)
        if (device.wait(androidx.test.uiautomator.Until.hasObject(match), 8_000) &&
            device.hasObject(By.text(cleanFolder))) {
            snap(out, "${label}_pemilih_zip_proyek")
            device.findObject(match).click()
            waitFor("return from ZIP picker") { device.currentPackageName == app }
            waitFor("verified ZIP import", 30_000) { vm.state.value.status.endsWith("diterima: $id") }
            snap(out, "${label}_paket_diterima")
        } else {
            device.pressBack()
        }
        waitFor("app after picker") { device.currentPackageName == app }
    }

    @Test fun captureSaved() {
        val (job, out) = job()
        val run = repo.savedRun(job.getString("run_id"))
        val other = repo.savedRun(job.getString("other_id"))
        startScreen()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm: EvaluationViewModel
            scenario.onActivity { activity ->
                activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                vm = ViewModelProvider(activity)[EvaluationViewModel::class.java]
                navigate(activity, R.id.historyFragment)
            }
            waitFor("history entry") { device.hasObject(By.text(resultTitle(run.json))) }
            snap(out, "R01_riwayat")
            scenario.onActivity { activity -> vm.openSaved(run.id); navigate(activity, R.id.resultsFragment) }
            waitFor("result detail") { vm.state.value.run?.id == run.id }
            Thread.sleep(500)
            snap(out, "R02_hasil")
            val confusion = By.text("Confusion matrix")
            if (scrollTo(confusion)) snap(out, "R02_confusion_matrix")
            val performance = By.res(app, "togglePerformance")
            if (scrollTo(performance)) {
                snap(out, "R02_performa_ringkas")
                device.findObject(performance).click()
                if (scrollTo(By.res(app, "advancedGrid"))) snap(out, "R02_performa_detail")
            }
            val thesis = job.optBoolean("thesis_batch")
            val export = By.res(app, if (thesis) "exportArchive" else "export")
            val exportVisible = !job.optBoolean("presentation_only") && scrollTo(export)
            if (thesis && !exportVisible) error("ZIP export control not found")
            if (exportVisible) {
                snap(out, "R04_pilihan_ekspor")
                device.findObject(export).click()
                waitFor("Android export picker") { device.currentPackageName?.contains("documentsui") == true }
                if (thesis) {
                    val folder = job.getString("export_directory")
                    val docs = device.currentPackageName.orEmpty()
                    val title = By.res(docs, "toolbar").hasDescendant(By.text(folder))
                    if (!device.hasObject(title)) {
                        val target = By.text(folder)
                        if (!device.hasObject(target)) {
                            val roots = device.findObject(By.desc(Pattern.compile("(?i)show roots|tampilkan root|buka dari")))
                            roots?.click()
                            val download = By.text(Pattern.compile("(?i)downloads?|unduhan"))
                            if (device.hasObject(download)) device.findObject(download).click()
                        }
                        waitFor("project export directory") { device.hasObject(target) }
                        device.findObject(target).click()
                        waitFor("inside project export directory") { device.hasObject(title) }
                    }
                    snap(out, "R04_tujuan_ekspor")
                    val saveButton = By.text(Pattern.compile("(?i)simpan|save"))
                    waitFor("export save button") { device.hasObject(saveButton) }
                    device.findObject(saveButton).click()
                    waitFor("ZIP exported", 30_000) { vm.state.value.status == "Arsip hasil berhasil diekspor" }
                    snap(out, "R04_ekspor_selesai")
                } else {
                    snap(out, "R04_tujuan_ekspor")
                    device.pressBack()
                }
                waitFor("app after export picker") { device.currentPackageName == app }
            }
            val search = By.res(app, "predictionSearch")
            if (scrollTo(search)) {
                device.findObject(search).text = "A0143"
                val row = By.res(app, "predictions").hasDescendant(By.textContains("A0143"))
                if (scrollTo(row)) {
                    snap(out, "R03_cari_A0143")
                    device.findObject(row).findObject(By.textContains("A0143")).click()
                    waitFor("A0143 ECG detail") { device.hasObject(By.text("ECG rekaman")) &&
                        device.hasObject(By.textContains("A0143")) }
                    snap(out, "B06_detail_A0143")
                    device.pressBack()
                }
            }
            scenario.onActivity { navigate(it, R.id.comparisonFragment) }
            for (item in listOf(run, other)) {
                val selector = By.text(resultTitle(item.json))
                waitFor("comparison row") { device.hasObject(selector) }
                val node = device.findObject(selector)
                node.click()
            }
            waitFor("two checked results") { device.hasObject(By.text("2/3 dipilih")) }
            snap(out, "R05_pemilih_komparasi")
            device.findObject(By.text("Bandingkan")).click()
            waitFor("comparison layout") { device.hasObject(By.text("Pilih hasil lain")) }
            snap(out, "R06_komparasi")
            if (thesis) {
                scrollTo(By.text("Performa"))
                snap(out, "R06_performa_awal")
                for (i in 1..4) {
                    scrollPane(true)
                    snap(out, "R06_performa_$i")
                    if (device.hasObject(By.text("Ukuran model · MiB")) ||
                        device.hasObject(By.text("Ukuran model (MiB)"))) break
                }
            } else {
                scrollPane(true)
                snap(out, "R06_komparasi_bawah")
            }
            write(File(out, "UI_COMPLETE.json"), JSONObject().put("status", "CAPTURED")
                .put("run_ids", JSONArray(listOf(run.id, other.id))))
        }
    }

    @Test fun batchFollowup() {
        val (job, out) = job()
        val runs = listOf(repo.savedRun(job.getString("run_id")), repo.savedRun(job.getString("other_id")))
        val snapshot = runs.associate { it.id to checksum(File(it.folder, "run_result.json")) }
        startScreen()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var vm: EvaluationViewModel
            fun screen(activity: MainActivity): android.view.View =
                (activity.supportFragmentManager.findFragmentById(R.id.nav_host) as NavHostFragment)
                    .childFragmentManager.primaryNavigationFragment!!.requireView()
            scenario.onActivity { activity ->
                activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                vm = ViewModelProvider(activity)[EvaluationViewModel::class.java]
                navigate(activity, R.id.historyFragment)
            }
            val history = runs.map { By.text(resultTitle(it.json)) }
            waitFor("both saved results") { history.all { device.hasObject(it) } }
            snap(out, "R01_batch_riwayat_kandidat")
            scenario.onActivity { activity -> vm.openSaved(runs[0].id); navigate(activity, R.id.resultsFragment) }
            waitFor("opened GRU result") { vm.state.value.run?.id == runs[0].id }
            val search = By.res(app, "predictionSearch")
            check(scrollTo(search))
            device.findObject(search).text = "A0143"
            waitFor("GRU A0143 prediction") { device.hasObject(By.textContains("0.9706")) }
            scenario.onActivity { activity ->
                val root = screen(activity)
                val scroll = if (root is NestedScrollView) root else
                    (root as android.view.ViewGroup).descendants.filterIsInstance<NestedScrollView>().first()
                val field = scroll.findViewById<android.view.View>(R.id.predictionSearch)
                val box = Rect(0, 0, field.width, field.height)
                scroll.offsetDescendantRectToMyCoords(field, box)
                scroll.scrollTo(0, (box.top - field.height).coerceAtLeast(0))
            }
            waitFor("complete A0143 viewport") {
                device.hasObject(search) && device.hasObject(By.textContains("1 dari 200 rekaman cocok")) &&
                    device.hasObject(By.textContains("31 prediksi berbeda")) && device.hasObject(By.textContains("0.9706"))
            }
            snap(out, "R03_batch_cari_A0143")
            scenario.onActivity { navigate(it, R.id.comparisonFragment) }
            for (title in history) {
                waitFor("comparison entry") { device.hasObject(title) }
                device.findObject(title).click()
            }
            waitFor("selected pair") { device.hasObject(By.text("2/3 dipilih")) }
            device.findObject(By.text("Bandingkan")).click()
            waitFor("rendered comparison") { device.hasObject(By.text("Pilih hasil lain")) }
            snap(out, "R06_batch_klasifikasi")
            scenario.onActivity { activity ->
                val scroll = (screen(activity) as android.view.ViewGroup).descendants.filterIsInstance<ScrollView>()
                    .first { it.visibility == android.view.View.VISIBLE }
                val label = scroll.descendants.filterIsInstance<TextView>().first { it.text == "Performa" }
                val bounds = Rect(0, 0, label.width, label.height)
                scroll.offsetDescendantRectToMyCoords(label, bounds)
                scroll.scrollTo(0, bounds.top.coerceAtLeast(0))
            }
            waitFor("performance start") { device.hasObject(By.textContains("Median waktu pemrosesan per rekaman")) }
            snap(out, "R06_batch_performa_atas")
            scrollPane(true)
            waitFor("last comparison metric") { device.hasObject(By.textContains("Ukuran model")) }
            snap(out, "R06_batch_performa_lanjutan")
        }
        check(runs.all { snapshot[it.id] == checksum(File(it.folder, "run_result.json")) })
        write(File(out, "UI_COMPLETE.json"), JSONObject().put("status", "CAPTURED")
            .put("run_ids", JSONArray(runs.map { it.id })).put("source_results_unchanged", true))
    }

    private fun checksum(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(128 * 1024)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    private fun manifest(folder: File): JSONObject = JSONObject().apply {
        folder.walkTopDown().filter { it.isFile }.sortedBy { it.relativeTo(folder).invariantSeparatorsPath }.forEach { file ->
            put(file.relativeTo(folder).invariantSeparatorsPath, checksum(file))
        }
    }

    @Test fun backupCatalogue() = catalogueInventory(true)

    @Test fun snapshotCatalogue() = catalogueInventory(false)

    private fun catalogueInventory(copy: Boolean) {
        val (_, out) = job()
        val summary = JSONObject()
        val catalog = mapOf("models" to repo.modelItems().map { it.id to it.folder },
                            "datasets" to repo.datasetItems().map { it.id to it.folder },
                            "runs" to repo.runSummaries().map { it.id to File(context.filesDir, "runs/${it.id}") })
        for ((kind, folders) in catalog) {
            val records = JSONArray()
            for ((id, folder) in folders) {
                require(id.matches(Regex("[A-Za-z0-9_.-]+")) && id !in setOf(".", ".."))
                val files = manifest(folder)
                if (copy) {
                    val target = File(out, "backup/$kind/$id")
                    check(folder.copyRecursively(target, overwrite = true))
                    check(files.toString() == manifest(target).toString()) { "Backup mismatch in $kind" }
                }
                val row = JSONObject().put("id", id).put("files", files)
                if (kind == "runs") {
                    val saved = JSONObject(File(folder, "run_result.json").readText())
                    row.put("model_id", saved.optString("model_id")).put("dataset_id", saved.optString("dataset_id"))
                        .put("mode", saved.optString("mode"))
                }
                records.put(row)
            }
            summary.put(kind, records)
        }
        write(File(out, "BACKUP_INDEX.json"), summary)
        write(File(out, "UI_COMPLETE.json"), JSONObject().put("status", if (copy) "BACKED_UP" else "MANIFEST_VERIFIED"))
    }

    @Test fun deleteExactDuplicates() = runBlocking {
        val (job, out) = job()
        val candidates = job.getJSONArray("candidates")
        val referenced = repo.runSummaries()
        val prepared = (0 until candidates.length()).map { i ->
            val entry = candidates.getJSONObject(i)
            val kind = entry.getString("kind")
            val id = entry.getString("id")
            val keep = entry.getString("keep")
            require(kind == "models" || kind == "datasets")
            require(listOf(id, keep).all { it.matches(Regex("[A-Za-z0-9_-]+")) } && id != keep)
            require(referenced.none { if (kind == "models") it.modelId == id else it.datasetId == id })
            val parent = File(context.filesDir, kind)
            val folders = if (kind == "models") repo.modelItems().associate { it.id to it.folder }
                          else repo.datasetItems().associate { it.id to it.folder }
            val folder = folders.getValue(id)
            val sibling = folders.getValue(keep)
            check(folder.isDirectory && sibling.isDirectory && folder.canonicalFile.parentFile == parent.canonicalFile)
            val ignored = if (kind == "models") "model_metadata.json" else "dataset_metadata.json"
            val actual = manifest(folder)
            val expected = entry.getJSONObject("files")
            check(actual.keys().asSequence().toSet() == expected.keys().asSequence().toSet())
            check(actual.keys().asSequence().all { actual.getString(it) == expected.getString(it) })
            val retained = manifest(sibling)
            check(actual.keys().asSequence().filter { it != ignored }.all { actual.getString(it) == retained.optString(it) })
            id to folder
        }
        for ((_, folder) in prepared) {
            repo.delete(folder)
            check(!folder.exists())
        }
        write(File(out, "UI_COMPLETE.json"), JSONObject().put("status", "CLEANED")
            .put("deleted", JSONArray(prepared.map { it.first })))
    }
}
