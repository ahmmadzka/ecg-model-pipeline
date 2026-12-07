package id.ac.ecg.mobileedge.data
/** Pure validation policy, shared by the streaming reader and local unit tests. */
object RecordIndexPolicy {
    fun parse(rows:List<List<String>>, ids:List<String>, total:Long):List<Pair<Long,Int>> {
        require(total>0 && ids.isNotEmpty() && ids.distinct().size==ids.size)
        require(rows.size==ids.size)
        var next=0L
        val result=rows.mapIndexed { i,r ->
            require(r.size==3 && r[0]==ids[i]) { "ID atau urutan indeks/label berbeda" }
            val start=r[1].toLong();val length=r[2].toInt()
            require(start.toString()==r[1] && length.toString()==r[2] && start==next && length>0) { "Offset/panjang rekaman tidak valid atau tumpang tindih" }
            next=Math.addExact(start,length.toLong());require(next<=total)
            Math.multiplyExact(length,4);start to length
        }
        require(next==total) { "Payload tidak tercakup indeks" };return result
    }
}
