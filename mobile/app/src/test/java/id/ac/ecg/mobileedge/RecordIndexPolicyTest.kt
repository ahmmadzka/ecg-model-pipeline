package id.ac.ecg.mobileedge
import id.ac.ecg.mobileedge.data.RecordIndexPolicy
import org.junit.Assert.*
import org.junit.Test
class RecordIndexPolicyTest {
    private fun parse(rows:List<List<String>>,ids:List<String> = listOf("short","long"),total:Long=1060)=RecordIndexPolicy.parse(rows,ids,total)
    @Test fun variableRecordsCoverPayloadExactly(){assertEquals(listOf(0L to 60,60L to 1000),parse(listOf(listOf("short","0","60"),listOf("long","60","1000"))))}
    @Test fun rejectsOverlapGapAndNonpositiveLengths(){
        for(start in listOf("59","61","-1","060"))assertThrows(IllegalArgumentException::class.java){parse(listOf(listOf("short","0","60"),listOf("long",start,"1000")))}
        for(n in listOf("0","-1"))assertThrows(IllegalArgumentException::class.java){parse(listOf(listOf("short","0",n),listOf("long","60","1000")))}
    }
    @Test fun rejectsIdOrderAndDuplicateLabels(){
        assertThrows(IllegalArgumentException::class.java){parse(listOf(listOf("long","0","60"),listOf("short","60","1000")))}
        assertThrows(IllegalArgumentException::class.java){parse(listOf(listOf("short","0","60"),listOf("short","60","1000")),listOf("short","short"))}
    }
    @Test fun rejectsUncoveredOrTruncatedPayload(){
        for(n in listOf(1059L,1061L))assertThrows(IllegalArgumentException::class.java){parse(listOf(listOf("short","0","60"),listOf("long","60","1000")),total=n)}
    }
}
