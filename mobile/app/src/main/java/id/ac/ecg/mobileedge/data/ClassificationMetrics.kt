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

object Metrics {
    fun classification(labels: List<LabelRow>, predictions: List<DoubleArray>, classes: List<String>): JSONObject {
        require(labels.size == predictions.size)
        val c = classes.size; val matrix = Array(c) { IntArray(c) }
        val rows = JSONArray()
        labels.zip(predictions).forEach { (truth, prob) ->
            require(prob.size == c && prob.all(Double::isFinite))
            var best = 0; for (i in 1 until c) if (prob[i] > prob[best]) best = i
            matrix[truth.index][best]++
            rows.put(JSONObject().put("record_id", truth.id).put("true_label", truth.name).put("pred_label", classes[best]).put("probabilities", JSONArray(prob.toList())))
        }
        val perClass = JSONArray(); var precisionSum = 0.0; var recallSum = 0.0; var f1Sum = 0.0
        for (i in 0 until c) {
            val tp = matrix[i][i]; val support = matrix[i].sum(); val predicted = matrix.sumOf { it[i] }
            val precision = if (predicted > 0) tp.toDouble() / predicted else 0.0
            val recall = if (support > 0) tp.toDouble() / support else 0.0
            val f1 = if (precision + recall > 0) 2 * precision * recall / (precision + recall) else 0.0
            precisionSum += precision; recallSum += recall; f1Sum += f1
            perClass.put(JSONObject().put("label", classes[i]).put("precision", precision).put("recall", recall).put("f1", f1).put("support", support))
        }
        return JSONObject().put("accuracy", if(labels.isEmpty()) JSONObject.NULL else matrix.indices.sumOf { matrix[it][it] }.toDouble() / labels.size)
            .put("macro_precision", if(labels.isEmpty())JSONObject.NULL else precisionSum / c).put("macro_recall", if(labels.isEmpty())JSONObject.NULL else recallSum / c).put("macro_f1", if(labels.isEmpty())JSONObject.NULL else f1Sum / c)
            .put("per_class", perClass).put("confusion_matrix", JSONArray(matrix.map { it.toList() })).put("predictions", rows)
    }
    fun percentile(values: List<Double>, q: Double): Double {
        require(values.isNotEmpty()); val sorted = values.sorted(); val pos = (sorted.size - 1) * q
        val low = floor(pos).toInt(); val high = minOf(low + 1, sorted.lastIndex)
        return sorted[low] + (sorted[high] - sorted[low]) * (pos - low)
    }
}

