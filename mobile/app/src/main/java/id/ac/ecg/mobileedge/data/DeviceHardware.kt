package id.ac.ecg.mobileedge.data

import android.app.ActivityManager
import android.content.Context
import android.opengl.EGL14
import android.opengl.GLES20
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class CpuCore(val id: Int, val maxKhz: Long?, val part: String?)
data class HardwareProfile(
    val model: String, val soc: String?, val socSource: String,
    val logicalPresent: Int, val logicalOnline: Int?, val availableProcessors: Int,
    val affinity: String?, val physicalCores: Int?, val cores: List<CpuCore>,
    val gpuRenderer: String?, val gpuVendor: String?, val glVersion: String?, val gpuReason: String?,
    val ramBytes: Long, val reference: String?, val capturedAt: String
) {
    val threadLimit get() = minOf(availableProcessors, logicalOnline ?: availableProcessors).coerceAtLeast(1)
    fun json() = JSONObject().put("model", model).put("soc", soc ?: JSONObject.NULL).put("soc_source", socSource)
        .put("logical_present", logicalPresent).put("logical_online", logicalOnline ?: JSONObject.NULL)
        .put("runtime_available_processors", availableProcessors).put("thread_limit", threadLimit)
        .put("process_affinity", affinity ?: JSONObject.NULL).put("physical_cores", physicalCores ?: JSONObject.NULL)
        .put("cpu_cores", JSONArray(cores.map { JSONObject().put("id", it.id).put("max_frequency_khz", it.maxKhz ?: JSONObject.NULL).put("part", it.part ?: JSONObject.NULL) }))
        .put("gpu_renderer", gpuRenderer ?: JSONObject.NULL).put("gpu_vendor", gpuVendor ?: JSONObject.NULL)
        .put("opengl_version", glVersion ?: JSONObject.NULL).put("gpu_detection_reason", gpuReason ?: JSONObject.NULL)
        .put("gpu_threads", JSONObject.NULL).put("gpu_utilization", JSONObject.NULL)
        .put("gpu_utilization_reason", "Tidak ada sumber utilization GPU terverifikasi pada build ini; renderer bukan bukti GPU menjalankan inferensi")
        .put("ram_total_bytes", ramBytes).put("reference_only", reference ?: JSONObject.NULL)
        .put("captured_at", capturedAt).put("inference_gpu_delegate_installed", false)
}

object HardwareProbe {
    private fun text(path: String) = runCatching { File(path).readText().trim() }.getOrNull()?.takeIf { it.isNotEmpty() }
    fun cpuIds(value: String?): List<Int> = value?.split(',')?.flatMap { part ->
        val p = part.trim().split('-'); val first = p.firstOrNull()?.toIntOrNull()
        if (first == null) emptyList() else if (p.size == 1) listOf(first) else {
            val last = p.getOrNull(1)?.toIntOrNull()
            if (last != null && last >= first && last - first <= 1024) (first..last).toList() else emptyList()
        }
    }?.distinct().orEmpty()
    fun availableThreadLimit(): Int {
        val runtime = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val online = cpuIds(text("/sys/devices/system/cpu/online")).size
        return if (online > 0) minOf(runtime, online) else runtime
    }
    fun inspect(context: Context): HardwareProfile {
        val runtime = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)
        val ids = cpuIds(text("/sys/devices/system/cpu/present")).ifEmpty { (0 until runtime).toList() }
        val online = cpuIds(text("/sys/devices/system/cpu/online")).size.takeIf { it > 0 }
        val affinity = text("/proc/self/status")?.lineSequence()?.firstOrNull { it.startsWith("Cpus_allowed_list:") }?.substringAfter(':')?.trim()
        val cpuInfo = text("/proc/cpuinfo").orEmpty()
        val parts = cpuInfo.split(Regex("""\n\s*\n""")).mapNotNull { block ->
            val map = block.lineSequence().filter { ':' in it }.associate { it.substringBefore(':').trim() to it.substringAfter(':').trim() }
            map["processor"]?.toIntOrNull()?.let { it to map["CPU part"] }
        }.toMap()
        val cores = ids.map { id -> CpuCore(id, text("/sys/devices/system/cpu/cpu$id/cpufreq/cpuinfo_max_freq")?.toLongOrNull(), when(parts[id]?.lowercase()) {
            "0xd0b" -> "Cortex-A76 (CPU part 0xd0b)"; "0xd05" -> "Cortex-A55 (CPU part 0xd05)"; else -> parts[id]
        }) }
        val topology = ids.map { text("/sys/devices/system/cpu/cpu$it/topology/core_cpus_list") }
        val physical = if (topology.all { it != null }) topology.distinct().size else null
        val soc = if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL.takeUnless { it.isBlank() || it == Build.UNKNOWN } else null
        val hardware = soc ?: cpuInfo.lineSequence().firstOrNull { it.startsWith("Hardware") }?.substringAfter(':')?.trim()
        val gpu = runCatching { graphics() }
        val mi = ActivityManager.MemoryInfo(); context.getSystemService(ActivityManager::class.java).getMemoryInfo(mi)
        val reference = if (Build.MODEL.startsWith("SM-A245")) "Referensi Galaxy A24 4G / Helio G99: 8 core desain, 2x Cortex-A76 hingga 2,2 GHz + 6x Cortex-A55 hingga 2,0 GHz; GPU Arm Mali-G57 MC2. Ini spesifikasi referensi, bukan pembacaan clock aktif, jumlah thread GPU, atau utilization. MediaTek: https://www.mediatek.com/products/smartphones/mediatek-helio-g99" else null
        return HardwareProfile("${Build.MANUFACTURER} ${Build.MODEL}",hardware,if(soc!=null) "Build.SOC_MODEL" else "proc/cpuinfo atau tidak tersedia",
            ids.size,online,runtime,affinity,physical,cores,gpu.getOrNull()?.get(0),gpu.getOrNull()?.get(1),gpu.getOrNull()?.get(2),
            gpu.exceptionOrNull()?.let { "Driver EGL tidak dapat dibaca: ${it.message}" },mi.totalMem,reference,java.time.Instant.now().toString())
    }
    private fun graphics(): List<String> {
        val display=EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
        require(display!=EGL14.EGL_NO_DISPLAY) { "EGL display tidak tersedia" }
        var context=EGL14.EGL_NO_CONTEXT; var surface=EGL14.EGL_NO_SURFACE
        try {
            check(EGL14.eglInitialize(display,IntArray(2),0,IntArray(2),0)) { "eglInitialize gagal" }
            val configs=arrayOfNulls<android.opengl.EGLConfig>(1);val count=IntArray(1)
            val attrs=intArrayOf(EGL14.EGL_SURFACE_TYPE,EGL14.EGL_PBUFFER_BIT,EGL14.EGL_RENDERABLE_TYPE,EGL14.EGL_OPENGL_ES2_BIT,EGL14.EGL_NONE)
            check(EGL14.eglChooseConfig(display,attrs,0,configs,0,1,count,0)&&count[0]>0)
            context=EGL14.eglCreateContext(display,configs[0],EGL14.EGL_NO_CONTEXT,intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION,2,EGL14.EGL_NONE),0)
            surface=EGL14.eglCreatePbufferSurface(display,configs[0],intArrayOf(EGL14.EGL_WIDTH,1,EGL14.EGL_HEIGHT,1,EGL14.EGL_NONE),0)
            check(context!=EGL14.EGL_NO_CONTEXT&&surface!=EGL14.EGL_NO_SURFACE&&EGL14.eglMakeCurrent(display,surface,surface,context))
            return listOf(requireNotNull(GLES20.glGetString(GLES20.GL_RENDERER)),requireNotNull(GLES20.glGetString(GLES20.GL_VENDOR)),requireNotNull(GLES20.glGetString(GLES20.GL_VERSION)))
        } finally {
            EGL14.eglMakeCurrent(display,EGL14.EGL_NO_SURFACE,EGL14.EGL_NO_SURFACE,EGL14.EGL_NO_CONTEXT)
            if(surface!=EGL14.EGL_NO_SURFACE)EGL14.eglDestroySurface(display,surface)
            if(context!=EGL14.EGL_NO_CONTEXT)EGL14.eglDestroyContext(display,context)
            EGL14.eglTerminate(display)
        }
    }
}

data class ResourceSample(val elapsedMs: Double, val processCpuPercent: Double?, val cpuCapacityPercent: Double?, val pssMib: Double, val processed: Int) {
    fun json() = JSONObject().put("elapsed_ms",elapsedMs).put("process_cpu_percent",processCpuPercent ?: JSONObject.NULL)
        .put("cpu_capacity_percent",cpuCapacityPercent ?: JSONObject.NULL).put("pss_mib",pssMib).put("processed",processed)
        .put("gpu_utilization_percent",JSONObject.NULL)
}
