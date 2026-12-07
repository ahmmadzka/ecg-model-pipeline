package id.ac.ecg.mobileedge.stream

/** Preparation is excluded from active recording and performance measurements. */
object StreamPreparationPolicy {
 const val MIN_MS=20_000L
 const val MAX_MS=30_000L
 const val FRESH_MS=1_200L
 enum class Decision { WAIT, READY, TIMEOUT }
 fun decide(elapsed:Long, modelReady:Boolean, windowReady:Boolean, frameAge:Long):Decision = when {
  elapsed>MAX_MS || (elapsed==MAX_MS && !(modelReady && windowReady && frameAge in 0..FRESH_MS))->Decision.TIMEOUT
  elapsed>=MIN_MS && modelReady && windowReady && frameAge in 0..FRESH_MS->Decision.READY
  else->Decision.WAIT
 }
}
enum class StreamCondition(val label:String,val instruction:String) {
 SITTING("Duduk","Silakan mencari posisi duduk yang nyaman. Hindari gerakan yang tidak dibutuhkan."),
 STANDING("Berdiri","Silakan berdiri dengan nyaman dan stabil. Hindari gerakan yang tidak dibutuhkan."),
 SUPINE("Berbaring terlentang","Silakan berbaring terlentang dengan nyaman. Hindari gerakan yang tidak dibutuhkan."),
 SIDE("Berbaring menyamping","Silakan berbaring menyamping dengan nyaman. Hindari gerakan yang tidak dibutuhkan."),
 PRONE("Berbaring tengkurap","Silakan berbaring tengkurap dengan nyaman. Hindari gerakan yang tidak dibutuhkan."),
 EXERCISE("Berolahraga","Silakan bersiap untuk aktivitas olahraga Anda. Pastikan strap terpasang dengan baik.");
 companion object { fun parse(value:String)=entries.firstOrNull{it.label.equals(value.trim(),true)} }
}
