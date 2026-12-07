package id.ac.ecg.mobileedge.ui
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View

/** Legacy placeholder, intentionally never draws fabricated ECG samples. */
@Deprecated("Use measured session charts; no raw ECG source is attached to this view")
class EcgWaveView(context: Context, attrs: AttributeSet?) : View(context, attrs) {
 private val paint=Paint(Paint.ANTI_ALIAS_FLAG).apply { color=android.graphics.Color.rgb(186,201,222);textSize=12*resources.displayMetrics.scaledDensity }
 override fun onDraw(canvas:Canvas){super.onDraw(canvas);canvas.drawText("Data ECG tidak tersedia",0f,height*.5f,paint);contentDescription="Tidak ada sumber pengukuran ECG"}
}