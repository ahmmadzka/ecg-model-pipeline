package id.ac.ecg.mobileedge
import id.ac.ecg.mobileedge.stream.*
import org.junit.Assert.*
import org.junit.Test
class StreamPreparationTest {
 @Test fun noEarlyStartEvenWhenEverythingReady(){for(t in listOf(0L,1000L,19999L))assertEquals(StreamPreparationPolicy.Decision.WAIT,StreamPreparationPolicy.decide(t,true,true,0))}
 @Test fun waitsForFullWindowAndModel(){assertEquals(StreamPreparationPolicy.Decision.WAIT,StreamPreparationPolicy.decide(20000,true,false,0));assertEquals(StreamPreparationPolicy.Decision.WAIT,StreamPreparationPolicy.decide(25000,false,true,0))}
 @Test fun physicalPacketCadenceDoesNotRejectNormalFrames(){assertEquals(StreamPreparationPolicy.Decision.READY,StreamPreparationPolicy.decide(20000,true,true,560));assertEquals(StreamPreparationPolicy.Decision.READY,StreamPreparationPolicy.decide(25000,true,true,1122));assertEquals(StreamPreparationPolicy.Decision.WAIT,StreamPreparationPolicy.decide(25000,true,true,1201))}
 @Test fun preparationDeadlineCannotBeExtended(){assertEquals(StreamPreparationPolicy.Decision.TIMEOUT,StreamPreparationPolicy.decide(30000,true,false,0));assertEquals(StreamPreparationPolicy.Decision.READY,StreamPreparationPolicy.decide(30000,true,true,0));assertEquals(StreamPreparationPolicy.Decision.TIMEOUT,StreamPreparationPolicy.decide(30001,true,true,0))}
 @Test fun conditionsAreExplicitAndLegacySittingStillWorks(){assertEquals(6,StreamCondition.entries.size);assertEquals(StreamCondition.SITTING,StreamCondition.parse(" duduk "));assertNull(StreamCondition.parse("custom"));StreamCondition.entries.forEach{assertTrue(it.instruction.length>40);assertEquals(it,StreamCondition.parse(it.label))}}
}
