package id.ac.ecg.mobileedge

import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.stream.*
import org.junit.Assert.*
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class SessionAndStreamTest {
    @Test fun cannotStartTwiceOrLoseUnsavedResult(){
        val c=EvaluationSessionController();c.begin()
        assertTrue(c.active)
        assertThrows(IllegalStateException::class.java){c.begin()}
        c.running();c.stop("background");c.finish()
        assertEquals(SessionPhase.INTERRUPTED,c.phase)
        assertThrows(IllegalStateException::class.java){c.begin()}
        c.saved();c.begin();c.finish();c.discard();assertFalse(c.unresolved)
    }
    @Test fun liveMetricsUseAllClassesIncludingAbsentOnes(){
        val m=MetricsAccumulator(3);assertNull(m.accuracy);assertNull(m.macroF1)
        m.add(0,0);assertEquals(1.0,m.accuracy!!,0.0);assertEquals(1.0/3,m.macroF1!!,1e-12)
        m.add(1,2);m.add(1,1);m.add(2,1)
        // matrix [[1,0,0],[0,1,1],[0,1,0]] -> (1 + .5 + 0)/3
        assertEquals(.5,m.accuracy!!,1e-12);assertEquals(.5,m.macroF1!!,1e-12)
    }
    @Test fun scipyResamplingParityTwentyWindowsIncludingEdges(){
        fun bytes(name:String)=javaClass.getResourceAsStream("/stream/$name")!!.use{it.readBytes()}
        val raw=ByteBuffer.wrap(bytes("raw_f64.bin")).order(ByteOrder.LITTLE_ENDIAN)
        val ref=ByteBuffer.wrap(bytes("expected_f32.bin")).order(ByteOrder.LITTLE_ENDIAN)
        val pre=StreamPreprocessor();var delta=0.0
        repeat(20){
            val out=pre.transform(DoubleArray(1300){raw.double});assertEquals(1000,out.size)
            out.forEach{delta=maxOf(delta,kotlin.math.abs(it-ref.float).toDouble())}
        }
        assertTrue("max delta=$delta",delta<=1e-5)
        assertThrows(IllegalArgumentException::class.java){pre.transform(DoubleArray(1300))}
    }
    @Test fun bufferIsBoundedAndRequiresFreshWindowAfterGap(){
        val b=StreamBuffer()
        repeat(2600){b.add(EcgPoint(it*1_000_000_000L/130,it.toDouble()))}
        assertEquals(1300,b.size);assertEquals(1300.0,b.snapshot()!![0],0.0)
        b.add(EcgPoint(30_000_000_000L,5.0));assertNull(b.snapshot());assertEquals(1,b.gaps)
        repeat(1300){b.add(EcgPoint(30_000_000_000L+(it+1)*1_000_000_000L/130,it.toDouble()))}
        assertNotNull(b.snapshot())
        b.add(EcgPoint(0,Double.NaN));assertNull(b.snapshot())
    }
}
