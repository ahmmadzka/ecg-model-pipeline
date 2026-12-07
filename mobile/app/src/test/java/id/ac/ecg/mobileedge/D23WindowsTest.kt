package id.ac.ecg.mobileedge
import org.junit.Test
import org.junit.Assert.*
import id.ac.ecg.mobileedge.data.D23Profile
class D23WindowsTest {
 @Test fun tailsAreEndAlignedAndNotPadded(){assertEquals(listOf(0),D23Profile.starts(1000));assertEquals(listOf(0,1),D23Profile.starts(1001));assertEquals(listOf(0,999),D23Profile.starts(1999));assertEquals(listOf(0,1000),D23Profile.starts(2000));assertEquals(listOf(0,1000,1500),D23Profile.starts(2500))}
 @Test fun shortRecordsAreRejected(){assertTrue(runCatching{D23Profile.starts(999)}.isFailure)}
}
