package id.ac.ecg.mobileedge.ui

import android.animation.ValueAnimator
import android.view.View
import id.ac.ecg.mobileedge.data.HardwareProfile
import java.util.Locale

fun View.enterGently(){if(ValueAnimator.areAnimatorsEnabled()){alpha=0f;translationY=8*resources.displayMetrics.density;animate().alpha(1f).translationY(0f).setDuration(180).start()}}
fun cpuThreadChoices(limit:Int)=listOf(1,2,4,8).filter{it<=limit.coerceAtLeast(1)}
fun executionSummary(delegate:String,threads:Int)=if(delegate=="nnapi")"NNAPI · pengaturan otomatis" else "CPU · $threads thread"
fun hardwareFacts(h:HardwareProfile):String=buildString{
 appendLine(h.model);appendLine("Android ${android.os.Build.VERSION.RELEASE} · ${android.os.Build.SUPPORTED_ABIS.firstOrNull() ?: "—"}")
 appendLine("\nCPU");appendLine("SoC: ${h.soc ?: "Tidak terbaca"}")
 appendLine("Core fisik: ${h.physicalCores ?: "Tidak terbaca"} · CPU logis: ${h.logicalPresent}")
 h.cores.groupBy{it.part to it.maxKhz}.forEach{(spec,cores)->appendLine("${cores.size}× ${spec.first?.substringBefore(" (") ?: "Core"} · maks. ${spec.second?.let{String.format(Locale.US,"%.2f GHz",it/1e6)} ?: "—"}")}
 appendLine("\nGPU");appendLine(h.gpuRenderer ?: "Tidak terbaca");appendLine("Vendor: ${h.gpuVendor ?: "—"}")
 appendLine("Penggunaan GPU: tidak tersedia")
 appendLine("\nRAM: ${String.format(Locale.US,"%.2f GiB",h.ramBytes/1073741824.0)}")
}
fun hardwareDescription(h:HardwareProfile):String=buildString{
 appendLine(h.model);appendLine("Android ${android.os.Build.VERSION.RELEASE} · API ${android.os.Build.VERSION.SDK_INT} · ${android.os.Build.SUPPORTED_ABIS.joinToString()}")
 appendLine("\nCPU / data terdeteksi")
 appendLine("SoC: ${h.soc ?: "tidak tersedia"} · sumber: ${h.socSource}")
 appendLine("CPU logis: ${h.logicalPresent}; online: ${h.logicalOnline ?: "tidak terbaca"}; tersedia untuk runtime: ${h.availableProcessors}")
 appendLine("Core fisik: ${h.physicalCores ?: "topologi tidak terbaca; tidak diasumsikan sama dengan thread"}")
 appendLine("Affinity proses: ${h.affinity ?: "tidak tersedia"}")
 h.cores.forEach{c->appendLine("CPU ${c.id} · ${c.part ?: "arsitektur core tidak terbaca"} · maksimum ${c.maxKhz?.let{String.format(Locale.US,"%.2f GHz",it/1e6)} ?: "clock tidak tersedia"}")}
 appendLine("Maksimum clock bukan clock aktif dan bukan jaminan core digunakan.")
 appendLine("\nGPU / identitas driver EGL")
 appendLine("Renderer: ${h.gpuRenderer ?: "tidak tersedia"}");appendLine("Vendor: ${h.gpuVendor ?: "tidak tersedia"}");appendLine("OpenGL: ${h.glVersion ?: "tidak tersedia"}")
 h.gpuRenderer?.let{renderer->Regex("M[CP][0-9]+").find(renderer)?.let{appendLine("Konfigurasi core GPU menurut label driver: ${it.value}. Bukan penghitung core aktif saat inferensi.")}}
 h.gpuReason?.let{appendLine(it)}
 appendLine("Kode MC/MP pada nama GPU adalah identitas konfigurasi driver, bukan jumlah thread CPU. Jumlah thread/lane aktif dan utilization GPU tidak tersedia pada build ini.")
 appendLine("Delegate GPU tidak terpasang. NNAPI adalah permintaan backend; tidak membuktikan GPU/NPU aktif.")
 appendLine("\nRAM perangkat: ${String.format(Locale.US,"%.2f GiB",h.ramBytes/1073741824.0)} (ActivityManager)")
 h.reference?.let{appendLine("\nREFERENSI TERPISAH\n$it")}
 appendLine("\nGrafik sesi: CPU proses dan RAM PSS dari pengukuran nyata; tidak ada estimasi utilization per-core atau GPU.")
}
