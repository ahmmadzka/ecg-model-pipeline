package id.ac.ecg.mobileedge.data

import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.Process
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.*
import org.json.JSONArray
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.TensorFlowLite
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.time.Instant
import java.util.UUID
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.round

class TfliteSession(file: File, private val metadata: JSONObject, threads: Int = 1, delegate: String = "cpu") : AutoCloseable {
    val interpreter = Interpreter(file, Interpreter.Options().apply {
        setNumThreads(threads); setUseXNNPACK(delegate == "cpu"); setUseNNAPI(delegate == "nnapi")
    })
    private var input: ByteBuffer
    private var output: ByteBuffer
    private val variable = metadata.optInt("package_version",1)==2
    init {
        try {
            val shape = metadata.getJSONArray("input_shape").ints().toIntArray()
            if(variable) {
                require(interpreter.getInputTensor(0).shapeSignature().toList()==listOf(1,-1,1)) { "Model v2 harus batch1 dan panjang dinamis" }
                interpreter.resizeInput(0,intArrayOf(1,1000,1),true)
            } else if (interpreter.getInputTensor(0).shapeSignature().firstOrNull() == -1) interpreter.resizeInput(0, shape)
            interpreter.allocateTensors()
            input = ByteBuffer.allocateDirect(interpreter.getInputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
            output = ByteBuffer.allocateDirect(interpreter.getOutputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
            Log.i("EcgRuntime", "native_version=${TensorFlowLite.runtimeVersion()} threads=$threads xnnpack_requested=${delegate == "cpu"} nnapi_requested=${delegate == "nnapi"}; installed nodes not exposed by public Java API")
        } catch (e: Exception) { interpreter.close(); throw e }
    }
    fun verifyShapeAndType() {
        require(interpreter.inputTensorCount == 1 && interpreter.outputTensorCount == 1) { "Model harus satu input dan satu output" }
        val it = interpreter.getInputTensor(0); val ot = interpreter.getOutputTensor(0)
        val expectedInput = metadata.getJSONArray("input_shape").ints()
        val expectedOutput = metadata.getJSONArray("output_shape").ints()
        if(variable) require(it.shapeSignature().toList()==expectedInput && it.shape()[0]==1 && it.shape()[2]==1)
        else require(it.shape().toList() == expectedInput) { "input_shape: metadata $expectedInput, model ${it.shape().toList()}" }
        require(ot.shape().toList() == expectedOutput) { "output_shape: metadata $expectedOutput, model ${ot.shape().toList()}" }
        val dtype = metadata.getString("input_dtype")
        require((dtype == "float32" && it.dataType() == DataType.FLOAT32) || (dtype == "int8" && it.dataType() == DataType.INT8)) { "input_dtype: metadata $dtype, model ${it.dataType()}" }
        when (metadata.getString("quantization")) {
            "float32", "dynamic_range" -> require(it.dataType() == DataType.FLOAT32 && ot.dataType() == DataType.FLOAT32 && metadata.isNull("quantization_params_if_int8")) { "Format float32/dynamic_range harus I/O float32 dan quantization_params_if_int8 null" }
            "full_int8" -> {
                require(it.dataType() == DataType.INT8 && ot.dataType() == DataType.INT8) { "full_int8 harus I/O int8" }
                val p = metadata.getJSONObject("quantization_params_if_int8")
                for ((tensor, name) in listOf(it to "input", ot to "output")) {
                    val scale = tensor.quantizationParams().scale; val zero = tensor.quantizationParams().zeroPoint
                    require(scale.isFinite() && scale > 0 && zero in -128..127) { "Parameter kuantisasi $name tidak valid" }
                    require(p.getDouble("${name}_scale").isFinite() && abs(p.getDouble("${name}_scale") - scale) <= 1e-6 && p.getInt("${name}_zero_point") == zero) { "quantization_params_if_int8 $name mismatch" }
                }
            }
            else -> error("quantization tidak didukung")
        }
    }
    data class InvocationTiming(val setInputMs: Double, val runMs: Double, val getOutputMs: Double, val nativeMs: Double?, val resizeMs:Double=0.0, val resetMs:Double=0.0, val pureRunMs:Double=0.0)
    // Opt-in diagnosis only: ordinary evaluation does not take these extra timestamps.
    fun invoke(values: FloatArray, probabilities: Boolean = true, timing: ((InvocationTiming) -> Unit)? = null): DoubleArray {
        if(variable)require(values.isNotEmpty() && values.all(Float::isFinite)) { "Input kosong atau non-finite" }
        val t0 = if (timing != null) SystemClock.elapsedRealtimeNanos() else 0L
        if(variable && interpreter.getInputTensor(0).shape()[1]!=values.size) {
            interpreter.resizeInput(0,intArrayOf(1,values.size,1),true);interpreter.allocateTensors()
            input=ByteBuffer.allocateDirect(interpreter.getInputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
            output=ByteBuffer.allocateDirect(interpreter.getOutputTensor(0).numBytes()).order(ByteOrder.nativeOrder())
        }
        val resized = if (timing != null) SystemClock.elapsedRealtimeNanos() else 0L
        require(interpreter.getInputTensor(0).numElements()==values.size) { "Panjang input berbeda dari tensor" }
        val it = interpreter.getInputTensor(0); val ot = interpreter.getOutputTensor(0)
        input.clear(); output.clear()
        if (it.dataType() == DataType.INT8) {
            val q = it.quantizationParams()
            for (x in values) input.put(round(x.toDouble() / q.scale + q.zeroPoint).coerceIn(-128.0, 127.0).toInt().toByte())
        } else for (x in values) input.putFloat(x)
        input.rewind()
        val t1 = if (timing != null) SystemClock.elapsedRealtimeNanos() else 0L
        interpreter.resetVariableTensors()
        val resetDone = if(timing!=null)SystemClock.elapsedRealtimeNanos() else 0L
        interpreter.run(input, output)
        val t2 = if (timing != null) SystemClock.elapsedRealtimeNanos() else 0L
        output.rewind()
        val count = metadata.getJSONArray("output_shape").ints()[1]
        val result = if (ot.dataType() == DataType.INT8) {
            val q = ot.quantizationParams(); DoubleArray(count) { (output.get().toInt() - q.zeroPoint) * q.scale.toDouble() }
        } else DoubleArray(count) { output.float.toDouble() }
        require(result.all(Double::isFinite)) { "output mengandung nilai non-finite" }
        if (probabilities) {
            require(abs(result.sum() - 1) <= .02) { "Output bukan probabilitas softmax valid" }
            if (ot.dataType() == DataType.INT8) {
                for (i in result.indices) result[i] = result[i].coerceIn(0.0, 1.0)
                val sum = result.sum(); require(sum > 0) { "Jumlah probabilitas nol" }
                for (i in result.indices) result[i] /= sum
            }
        }
        if (timing != null) {
            val t3 = SystemClock.elapsedRealtimeNanos()
            timing(InvocationTiming((t1-resized)/1e6, (t2-t1)/1e6, (t3-t2)/1e6,
                interpreter.lastNativeInferenceDurationNanoseconds?.let { it / 1e6 },(resized-t0)/1e6,(resetDone-t1)/1e6,(t2-resetDone)/1e6))
        }
        return result
    }
    override fun close() = interpreter.close()
}

