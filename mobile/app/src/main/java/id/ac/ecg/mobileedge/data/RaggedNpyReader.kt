package id.ac.ecg.mobileedge.data

import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Version2: flat C-order float32 (total_points,1), explicit record offsets. */
class RaggedNpyReader(folder:File, metadata:JSONObject) : RecordReader {
    private val raf=RandomAccessFile(File(folder,"samples.npy"),"r")
    private val positions:List<Pair<Long,Int>>
    private val dataOffset:Long
    override val timesteps = -1
    override val count:Int
    init {
        try {
            val magic=ByteArray(6);raf.readFully(magic)
            require(magic.contentEquals(byteArrayOf(0x93.toByte(),78,85,77,80,89))) { "Magic NPY tidak valid" }
            val major=raf.readUnsignedByte();val minor=raf.readUnsignedByte();require(major in 1..3 && minor==0)
            val size=if(major==1)raf.readUnsignedByte() or (raf.readUnsignedByte() shl 8) else ByteBuffer.wrap(ByteArray(4).also{raf.readFully(it)}).order(ByteOrder.LITTLE_ENDIAN).int
            require(size in 1..65536)
            val text=String(ByteArray(size).also{raf.readFully(it)},if(major==3)Charsets.UTF_8 else Charsets.ISO_8859_1)
            require(Regex("['\"]descr['\"]\\s*:\\s*['\"](?:<f4|=f4)['\"]").containsMatchIn(text)) { "NPY harus float32 little-endian" }
            require(Regex("['\"]fortran_order['\"]\\s*:\\s*False").containsMatchIn(text)) { "NPY harus C-order" }
            val match=Regex("['\"]shape['\"]\\s*:\\s*\\(\\s*(\\d+)\\s*,\\s*1\\s*,?\\s*\\)").find(text) ?: error("NPY v2 harus (total_points,1)")
            val total=match.groupValues[1].toLong();require(total>0 && metadata.getLong("total_points")==total);dataOffset=raf.filePointer
            require(raf.length()==Math.addExact(dataOffset,Math.multiplyExact(total,4L))) { "Payload NPY v2 tidak cocok" }
            count=metadata.getInt("n_samples");require(count>0)
            val labels=Csv.labels(File(folder,"labels.csv"),metadata.classes(),count)
            val indexFile=File(folder,"records.csv");require(indexFile.length()<=16*1024*1024)
            val rows=Csv.parse(indexFile.readText());require(rows.firstOrNull()==listOf("record_id","offset","length")) { "Header records.csv tidak valid" }
            require(rows.size==count+1) { "Jumlah indeks/label berbeda" }
            positions=RecordIndexPolicy.parse(rows.drop(1),labels.map{it.id},total)
        } catch(e:Exception) {raf.close();throw e}
    }
    override fun length(index:Int):Int {require(index in 0 until count);return positions[index].second}
    override fun sample(index:Int):FloatArray {
        require(index in 0 until count);val (start,n)=positions[index]
        val b=ByteArray(Math.multiplyExact(n,4));raf.seek(dataOffset+start*4);raf.readFully(b)
        val buffer=ByteBuffer.wrap(b).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(n){buffer.float}.also{require(it.all(Float::isFinite)){"Rekaman mengandung NaN/Inf"}}
    }
    override fun validateFinite() {
        raf.seek(dataOffset);val bytes=ByteArray(65536)
        while(raf.filePointer<raf.length()) {
            val n=minOf(bytes.size.toLong(),raf.length()-raf.filePointer).toInt();raf.readFully(bytes,0,n)
            val buffer=ByteBuffer.wrap(bytes,0,n).order(ByteOrder.LITTLE_ENDIAN)
            while(buffer.remaining()>=4)require(buffer.float.isFinite()){ "Payload mengandung NaN/Inf" }
        }
    }
    override fun close()=raf.close()
}
