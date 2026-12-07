package id.ac.ecg.mobileedge.data

/** Display names never replace UUIDs, file paths, or measurement identity. */
object ResultNaming {
 fun next(existing:List<String>):String {
  val largest=existing.mapNotNull{Regex("H([0-9]+)").matchEntire(it)?.groupValues?.get(1)?.toLongOrNull()}.maxOrNull() ?: 0L
  require(largest<Long.MAX_VALUE){"Nomor hasil terlalu besar"}
  return "H"+(largest+1).toString().padStart(2,'0')
 }
 fun resolve(input:String,existing:List<String>):String {
  val trimmed=input.trim();require(trimmed.length<=60&&trimmed.none{it.isISOControl()}){"Nama maksimal 60 karakter dalam satu baris"}
  return trimmed.ifEmpty{next(existing)}
 }
}
