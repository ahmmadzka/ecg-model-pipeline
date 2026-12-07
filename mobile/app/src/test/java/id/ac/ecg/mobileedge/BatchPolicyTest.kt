package id.ac.ecg.mobileedge

import id.ac.ecg.mobileedge.data.*
import id.ac.ecg.mobileedge.ui.*
import org.junit.Assert.*
import org.junit.Test

class BatchPolicyTest {
    private val identity=ComparisonIdentity("a".repeat(64),listOf("AF","PVC"),1,"cpu",BatchComparison.protocol,"SM-A245F","2.18.0")
    @Test fun acceptsTwoOrThreeMatchingResults() {
        assertNull(BatchComparison.rejection(listOf(identity,identity)))
        assertNull(BatchComparison.rejection(listOf(identity,identity,identity)))
    }
    @Test fun rejectsDifferentMeasurementsAndMissingIdentity() {
        val variants=listOf(identity.copy(datasetHash="b".repeat(64)),identity.copy(classes=listOf("PVC","AF")),
            identity.copy(threads=4),identity.copy(backend="nnapi"),identity.copy(protocol="old"),
            identity.copy(protocol=""),identity.copy(device="other"),identity.copy(runtime="other"))
        variants.forEach{assertNotNull(BatchComparison.rejection(listOf(identity,it)))}
        assertNotNull(BatchComparison.rejection(listOf(identity)))
        assertNotNull(BatchComparison.rejection(List(4){identity}))
    }
}
