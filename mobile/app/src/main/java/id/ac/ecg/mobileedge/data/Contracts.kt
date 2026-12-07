package id.ac.ecg.mobileedge.data

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.zip.ZipFile

data class ModelItem(val id: String, val folder: File, val metadata: JSONObject) {
    val variable get() = metadata.optInt("package_version",1)==2
    val classes get() = metadata.getJSONArray("class_labels_ordered").strings()
    val inputShape get() = metadata.getJSONArray("input_shape").ints()
    val outputShape get() = metadata.getJSONArray("output_shape").ints()
}
data class DatasetItem(val id: String, val folder: File, val metadata: JSONObject) {
    val variable get() = metadata.optInt("package_version",1)==2
    val classes get() = metadata.getJSONArray("class_labels_ordered").strings()
    val shape get() = metadata.getJSONArray("input_shape_per_sample").ints()
    val count get() = metadata.getInt("n_samples")
}

interface RecordReader : AutoCloseable {
    val count: Int
    val timesteps: Int
    fun sample(index: Int): FloatArray
    fun length(index: Int): Int = timesteps
    fun validateFinite() { repeat(count) { sample(it) } }
}
fun DatasetItem.openReader(): RecordReader = if(variable) RaggedNpyReader(folder,metadata) else NpyReader(File(folder,"samples.npy"))
fun DatasetItem.actualHash(): String = datasetHash(File(folder,"samples.npy"),File(folder,"labels.csv"),if(variable)File(folder,"records.csv") else null)
data class LabelRow(val id: String, val index: Int, val name: String)
data class RunItem(val folder: File, val json: JSONObject) { val id get() = json.getString("run_id") }
fun JSONArray.strings() = (0 until length()).map { require(get(it) is String) { "Nama kelas harus string" }; getString(it) }
fun JSONArray.ints() = (0 until length()).map { require(get(it) is Number && getDouble(it) == getInt(it).toDouble()) { "Shape harus bilangan bulat" }; getInt(it) }
fun JSONObject.classes(): List<String> = getJSONArray("class_labels_ordered").strings().also {
    require(it.size >= 2 && it.all { s -> s.isNotBlank() } && it.distinct().size == it.size) { "class_labels_ordered harus minimal dua nama unik nonkosong" }
}
fun sha256(file: File): String = MessageDigest.getInstance("SHA-256").let { digest ->
    file.inputStream().use { input -> val b = ByteArray(1024 * 1024); while (true) { val n = input.read(b); if (n < 0) break; digest.update(b, 0, n) } }
    digest.digest().joinToString("") { "%02x".format(it) }
}
fun datasetHash(samples: File, labels: File, records: File? = null): String = MessageDigest.getInstance("SHA-256").let { digest ->
    for (file in listOfNotNull(samples, labels, records)) {
        digest.update(ByteBuffer.allocate(8).order(ByteOrder.BIG_ENDIAN).putLong(file.length()).array())
        file.inputStream().use { input -> val b = ByteArray(1024 * 1024); while (true) { val n = input.read(b); if (n < 0) break; digest.update(b, 0, n) } }
    }
    digest.digest().joinToString("") { "%02x".format(it) }
}
fun verifyHash(expected: String, actual: String) {
    require(expected.matches(Regex("[0-9a-f]{64}"))) { "sha256 harus 64 karakter heksadesimal huruf kecil" }
    require(expected == actual) { "sha256 mismatch: metadata $expected, aktual $actual" }
}

object SafeZip {
    const val MAX_COMPRESSED = 512L * 1024 * 1024
    private const val MAX_EXPANDED = 1024L * 1024 * 1024
    // Inspect central directory, including Unix mode and encryption flags which
    // are not exposed by Android's ZipEntry, before creating any payload file.
    private fun inspect(file: File, required: Set<String>) {
        RandomAccessFile(file, "r").use { raf ->
            require(raf.length() in 22..MAX_COMPRESSED) { "ZIP kosong/terlalu besar (maksimal 512 MiB)" }
            val tailSize = minOf(raf.length(), 65557).toInt()
            val tail = ByteArray(tailSize); raf.seek(raf.length() - tailSize); raf.readFully(tail)
            val b = ByteBuffer.wrap(tail).order(ByteOrder.LITTLE_ENDIAN)
            val end = (tailSize - 22 downTo 0).firstOrNull { b.getInt(it) == 0x06054b50 && it + 22 + (b.getShort(it + 20).toInt() and 65535) == tailSize }
                ?: error("ZIP tidak valid: end-of-central-directory tidak ditemukan")
            val entries = b.getShort(end + 10).toInt() and 65535
            require(b.getShort(end + 4).toInt() == 0 && b.getShort(end + 6).toInt() == 0 && entries != 65535) { "ZIP multi-disk/ZIP64 tidak didukung" }
            val offset = b.getInt(end + 16).toLong() and 0xffffffffL
            raf.seek(offset)
            val seen = mutableSetOf<String>()
            var expanded = 0L
            repeat(entries) {
                val header = ByteArray(46); raf.readFully(header)
                val h = ByteBuffer.wrap(header).order(ByteOrder.LITTLE_ENDIAN)
                require(h.getInt(0) == 0x02014b50) { "Central directory ZIP tidak valid" }
                val flags = h.getShort(8).toInt() and 65535
                require(flags and 1 == 0) { "ZIP terenkripsi ditolak" }
                val unixMode = (h.getInt(38) ushr 16) and 0xf000
                require(unixMode != 0xa000) { "ZIP symlink ditolak" }
                val nameLength = h.getShort(28).toInt() and 65535
                val extraLength = h.getShort(30).toInt() and 65535
                val commentLength = h.getShort(32).toInt() and 65535
                val nameBytes = ByteArray(nameLength); raf.readFully(nameBytes)
                val name = String(nameBytes, Charsets.UTF_8)
                require('/' !in name && '\\' !in name && ':' !in name && name != ".." && '\u0000' !in name) { "ZIP ditolak: file harus di root, bukan subfolder/path: $name" }
                require(name in required && seen.add(name)) { "Entri ZIP tidak diizinkan/duplikat: $name" }
                val size = h.getInt(24).toLong() and 0xffffffffL
                require(size != 0xffffffffL) { "ZIP64 ditolak" }
                if (name.endsWith(".json")) require(size <= 1024 * 1024) { "Metadata JSON melebihi 1 MiB" }
                expanded += size; require(expanded <= MAX_EXPANDED) { "Ekstraksi ZIP melebihi 1 GiB" }
                raf.seek(raf.filePointer + extraLength + commentLength)
            }
            require(seen == required) { "Berkas wajib ZIP kurang: ${required - seen}" }
        }
    }
    fun extract(file: File, destination: File, required: Set<String>) {
        inspect(file, required)
        var total = 0L
        ZipFile(file).use { zip ->
            val entries = zip.entries()
            while (entries.hasMoreElements()) {
                val entry = entries.nextElement()
                require(entry.name in required && !entry.isDirectory) { "ZIP harus berkas root" }
                val out = File(destination, entry.name)
                val crc = java.util.zip.CRC32()
                zip.getInputStream(entry).use { input -> out.outputStream().use { output ->
                    val bytes = ByteArray(65536); var count = 0L
                    while (true) {
                        val n = input.read(bytes); if (n < 0) break
                        total += n; count += n; require(total <= MAX_EXPANDED) { "Ekstraksi ZIP melebihi batas" }
                        crc.update(bytes, 0, n); output.write(bytes, 0, n)
                    }
                    require(count == entry.size && crc.value == entry.crc) { "Ukuran/CRC ZIP mismatch: ${entry.name}" }
                } }
            }
        }
    }
}

class NpyReader(file: File) : RecordReader {
    private val raf = RandomAccessFile(file, "r")
    override val count: Int
    override val timesteps: Int
    private val offset: Long
    init {
        try {
            val magic = ByteArray(6); raf.readFully(magic)
            require(magic.contentEquals(byteArrayOf(0x93.toByte(), 78, 85, 77, 80, 89))) { "Magic NPY tidak valid" }
            val major = raf.readUnsignedByte(); val minor = raf.readUnsignedByte()
            require(major in 1..3 && minor == 0) { "Versi NPY tidak didukung: $major.$minor" }
            val headerLength = if (major == 1) raf.readUnsignedByte() or (raf.readUnsignedByte() shl 8) else {
                val bytes = ByteArray(4); raf.readFully(bytes); ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).int
            }
            require(headerLength in 1..65536) { "Header NPY terlalu besar/tidak valid" }
            val header = ByteArray(headerLength); raf.readFully(header)
            val text = String(header, if (major == 3) Charsets.UTF_8 else Charsets.ISO_8859_1)
            val descr = Regex("['\"]descr['\"]\\s*:\\s*['\"]([^'\"]+)['\"]").find(text)?.groupValues?.get(1)
            require(descr in listOf("<f4", "=f4")) { "NPY dtype harus little-endian float32, ditemukan $descr" }
            require(Regex("['\"]fortran_order['\"]\\s*:\\s*False").containsMatchIn(text)) { "NPY harus C-order; fortran_order ditolak" }
            val shape = Regex("['\"]shape['\"]\\s*:\\s*\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*1\\s*,?\\s*\\)").find(text)
                ?: error("NPY shape harus (N,T,1)")
            count = shape.groupValues[1].toInt(); timesteps = shape.groupValues[2].toInt()
            require(count > 0 && timesteps > 0) { "NPY N/T harus positif" }
            offset = raf.filePointer
            require(raf.length() == offset + Math.multiplyExact(count.toLong(), timesteps.toLong()) * 4) { "Panjang payload NPY tidak cocok dengan shape" }
        } catch (e: Exception) { raf.close(); throw e }
    }
    override fun sample(index: Int): FloatArray {
        require(index in 0 until count)
        val bytes = ByteArray(Math.multiplyExact(timesteps, 4))
        raf.seek(offset + index.toLong() * bytes.size); raf.readFully(bytes)
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(timesteps) { buffer.float }.also { require(it.all(Float::isFinite)) { "NPY mengandung NaN/Inf pada sampel $index" } }
    }
    override fun close() = raf.close()
}

object Csv {
    fun parse(text: String): List<List<String>> {
        val rows = mutableListOf<List<String>>(); var row = mutableListOf<String>(); val field = StringBuilder()
        var quoted = false; var endedQuote = false; var i = 0
        fun cell() { row.add(field.toString()); field.setLength(0); endedQuote = false }
        fun finishRow() { cell(); rows.add(row); row = mutableListOf() }
        val source = text.removePrefix("\uFEFF")
        while (i < source.length) {
            val c = source[i]
            if (quoted) {
                if (c == '"') { if (i + 1 < source.length && source[i + 1] == '"') { field.append('"'); i++ } else { quoted = false; endedQuote = true } }
                else field.append(c)
            } else when (c) {
                '"' -> { require(field.isEmpty() && !endedQuote) { "Kutip CSV tidak valid" }; quoted = true }
                ',' -> cell()
                '\n', '\r' -> { finishRow(); if (c == '\r' && i + 1 < source.length && source[i + 1] == '\n') i++ }
                else -> { require(!endedQuote) { "Karakter setelah penutup kutip CSV" }; field.append(c) }
            }
            i++
        }
        require(!quoted) { "Kutip CSV tidak ditutup" }
        if (field.isNotEmpty() || row.isNotEmpty() || endedQuote) finishRow()
        return rows
    }
    fun labels(file: File, classes: List<String>, expected: Int): List<LabelRow> {
        require(file.length() <= 16 * 1024 * 1024) { "labels.csv melebihi 16 MiB" }
        val rows = parse(file.readText(Charsets.UTF_8))
        require(rows.firstOrNull() == listOf("record_id", "label_index", "label_name")) { "Header labels.csv harus record_id,label_index,label_name" }
        val seen = mutableSetOf<String>()
        return rows.drop(1).mapIndexed { i, row ->
            require(row.size == 3) { "Kolom labels.csv baris ${i + 2} tidak cocok" }
            require(row[0].isNotBlank() && seen.add(row[0])) { "record_id kosong/duplikat: ${row[0]}" }
            val index = row[1].toIntOrNull()
            require(index != null && index in classes.indices && index.toString() == row[1]) { "label_index tidak valid pada ${row[0]}" }
            require(row[2] == classes[index]) { "label_name ${row[2]} tidak cocok dengan ${classes[index]}" }
            LabelRow(row[0], index, row[2])
        }.also { require(it.size == expected) { "Jumlah label ${it.size} tidak cocok n_samples $expected" } }
    }
    fun escape(s: String) = "\"" + s.replace("\"", "\"\"") + "\""
}

fun compatibility(model: ModelItem?, dataset: DatasetItem?): String? {
    if (model == null || dataset == null) return "Pilih model dan dataset"
    if(model.metadata.has("inference_profile") || dataset.metadata.has("inference_profile")) {
        if(model.metadata.optString("inference_profile")!=D23Profile.ID || dataset.metadata.optString("inference_profile")!=D23Profile.ID)return "Profil inferensi tidak didukung atau berbeda"
        return D23Profile.rejection(model,dataset)
    }
    if(model.variable != dataset.variable) return "Versi input model dan dataset berbeda."
    if (dataset.shape != model.inputShape.drop(1)) return "input_shape_per_sample: dataset ${dataset.shape}, model ${model.inputShape.drop(1)}"
    if(model.variable) {
        val prep=model.metadata.getJSONObject("preprocessing_required")
        if(prep.getString("pipeline_sha256")!=dataset.metadata.optString("pipeline_sha256") || prep.getString("statistics_sha256")!=dataset.metadata.optString("statistics_sha256") || prep.getInt("sampling_rate_hz")!=dataset.metadata.optInt("sampling_rate_hz") || prep.getString("lead")!=dataset.metadata.optString("lead")) return "Lead, frekuensi atau identitas preprocessing berbeda."
    }
    if (model.classes != dataset.classes) return "class_labels_ordered: dataset ${dataset.classes}, model ${model.classes}"
    if (model.outputShape[1] != dataset.classes.size) return "Jumlah kelas dataset ${dataset.classes.size}, output model ${model.outputShape[1]}"
    return null
}
