package id.ac.ecg.mobileedge

import id.ac.ecg.mobileedge.data.BatchExecutionPolicy
import org.junit.Assert.*
import org.junit.Test

class BatchExecutionPolicyTest {
    @Test fun e35AcceptsOnlySupportedSettings() {
        assertEquals(listOf(1,2,4),BatchExecutionPolicy.threadChoices(true,8))
        for(n in listOf(1,2,4)) assertNull(BatchExecutionPolicy.rejection(true,n,"cpu",8))
        assertNotNull(BatchExecutionPolicy.rejection(true,8,"cpu",8))
        assertTrue(BatchExecutionPolicy.rejection(true,1,"nnapi",8)!!.contains("CPU"))
    }
    @Test fun hardwareAndLegacyChoicesRemainBounded() {
        assertEquals(listOf(1,2),BatchExecutionPolicy.threadChoices(true,2))
        assertNotNull(BatchExecutionPolicy.rejection(true,4,"cpu",2))
        assertEquals(listOf(1,2,4,8),BatchExecutionPolicy.threadChoices(false,8))
        assertNull(BatchExecutionPolicy.rejection(false,8,"cpu",8))
        assertNull(BatchExecutionPolicy.rejection(false,1,"nnapi",8))
        assertNotNull(BatchExecutionPolicy.rejection(false,1,"gpu",8))
    }
}
