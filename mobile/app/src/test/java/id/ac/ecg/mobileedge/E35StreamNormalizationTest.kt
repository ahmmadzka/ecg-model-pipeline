package id.ac.ecg.mobileedge
import id.ac.ecg.mobileedge.stream.StreamPreprocessor
import org.junit.Assert.*
import org.junit.Test
class E35StreamNormalizationTest {
 @Test fun sameResamplerUsesExplicitFrozenE35Statistics(){
  val x=DoubleArray(1300){200*kotlin.math.sin(it*.05)+50}
  val old=StreamPreprocessor().transform(x)
  val prep=StreamPreprocessor(StreamPreprocessor.E35_MEAN,StreamPreprocessor.E35_SD,StreamPreprocessor.E35_PROFILE)
  val current=prep.transform(x)
  repeat(1000){i->assertEquals((old[i]*StreamPreprocessor.SD+StreamPreprocessor.MEAN-StreamPreprocessor.E35_MEAN)/StreamPreprocessor.E35_SD,current[i].toDouble(),1e-5)}
  assertEquals("h10_130_100_e35_source_stats_v1",prep.profile)
  assertThrows(IllegalArgumentException::class.java){StreamPreprocessor(0.0,0.0)}
 }
}
