package id.ac.ecg.mobileedge
import id.ac.ecg.mobileedge.data.ResultNaming
import org.junit.Assert.*
import org.junit.Test
class ResultNamingTest {
 @Test fun blankUsesNextNumber(){assertEquals("H01",ResultNaming.resolve("  ",emptyList()));assertEquals("H10",ResultNaming.resolve("",listOf("H09","H02","Uji model")))}
 @Test fun customNameKeepsReadableText(){assertEquals("ResNet target",ResultNaming.resolve("  ResNet target  ",listOf("H99")));assertEquals("H100",ResultNaming.next(listOf("H99")))}
 @Test(expected=IllegalArgumentException::class) fun rejectsMultiline(){ResultNaming.resolve("Nama\nhasil",emptyList())}
 @Test(expected=IllegalArgumentException::class) fun rejectsOversized(){ResultNaming.resolve("x".repeat(61),emptyList())}
}
