package id.ac.ecg.mobileedge.ui

import android.app.Dialog
import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.*
import android.widget.*
import androidx.core.content.ContextCompat
import id.ac.ecg.mobileedge.ui.BlurDialogBuilder as MaterialAlertDialogBuilder
import id.ac.ecg.mobileedge.R
import java.util.Locale
import kotlin.math.*

data class WaveRecord(val index: Int, val id: String, val actual: String, val predicted: String?,
    val values: FloatArray, val rate: Double, val count: Int)

class RecordWaveView(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    var emptyMessage="Sumber tidak tersedia"
    var traceColor=ContextCompat.getColor(context,R.color.batch)
    private var record: WaveRecord? = null
    private var zoom = 1f
    private var offset = 0f
    private var downX = 0f
    private var downY = 0f
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val path = Path()
    private val density = resources.displayMetrics.density
    private val scale = ScaleGestureDetector(context, object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
        override fun onScale(detector: ScaleGestureDetector): Boolean {
            val old = zoom; zoom = (zoom * detector.scaleFactor).coerceIn(1f, 20f)
            val focus = ((detector.focusX - 44*density) / max(1f, width - 60*density)).coerceIn(0f,1f)
            offset += focus / old - focus / zoom
            clamp(); invalidate(); return true
        }
    })
    fun show(value: WaveRecord?) {
        if(record === value)return
        if (record?.id != value?.id) reset()
        record = value
        contentDescription = value?.let { "ECG ${it.id}, ${it.values.size} sampel, amplitudo ternormalisasi. Prediksi per rekaman." } ?: "Sumber ECG tidak tersedia"
        invalidate()
    }
    fun reset() { zoom=1f; offset=0f; invalidate() }
    private fun clamp() { offset=offset.coerceIn(0f, 1f-1f/zoom) }
    override fun performClick(): Boolean { super.performClick(); return true }
    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val r=record; val left=44*density; val top=26*density; val right=width-12*density; val bottom=height-36*density
        paint.textSize=11*resources.displayMetrics.scaledDensity; paint.strokeWidth=density
        paint.color=ContextCompat.getColor(context,R.color.muted); paint.style=Paint.Style.FILL
        canvas.drawText("Amplitudo ternormalisasi",left,16*density,paint)
        if(r==null || r.values.isEmpty()) { canvas.drawText(emptyMessage,left,(top+bottom)/2,paint); return }
        val lo=r.values.minOrNull()!!.toDouble(); val hi=r.values.maxOrNull()!!.toDouble()
        val span=max(hi-lo,.001); val minY=lo-span*.1; val maxY=hi+span*.1
        val start=offset*r.values.size; val visible=r.values.size/zoom
        for(i in 0..4) {
            paint.textAlign=Paint.Align.LEFT
            val y=top+(bottom-top)*i/4
            paint.color=ContextCompat.getColor(context,R.color.card_alt); canvas.drawLine(left,y,right,y,paint)
            paint.color=ContextCompat.getColor(context,R.color.muted)
            canvas.drawText(String.format(Locale.US,"%.1f",maxY-(maxY-minY)*i/4),0f,y,paint)
            val x=left+(right-left)*i/4
            paint.textAlign=if(i==0)Paint.Align.LEFT else if(i==4)Paint.Align.RIGHT else Paint.Align.CENTER
            canvas.drawText(String.format(Locale.US,"%.1f",(start+visible*i/4)/r.rate),x,bottom+18*density,paint)
        }
        paint.textAlign=Paint.Align.LEFT
        canvas.drawText("Waktu (s)",left,bottom+32*density,paint)
        canvas.save(); canvas.clipRect(left,top,right,bottom); path.reset()
        val first=floor(start).toInt().coerceIn(0,r.values.lastIndex)
        val last=ceil(start+visible).toInt().coerceIn(first,r.values.lastIndex)
        for(i in first..last) {
            val x=left+(i-start)/visible*(right-left)
            val y=bottom-((r.values[i]-minY)/(maxY-minY)*(bottom-top)).toFloat()
            if(i==first) path.moveTo(x,y) else path.lineTo(x,y)
        }
        paint.color=traceColor; paint.strokeWidth=1.4f*density; paint.style=Paint.Style.STROKE
        canvas.drawPath(path,paint); paint.style=Paint.Style.FILL; canvas.restore()
    }
}

class WavePanel(context:Context,attrs:AttributeSet?=null):LinearLayout(context,attrs){
 private val info=TextView(context)
 private val badges=LinearLayout(context).apply{orientation=HORIZONTAL}
 private val actual=TextView(context);private val predicted=TextView(context)
 private val wave=RecordWaveView(context)
 private val previous=com.google.android.material.button.MaterialButton(context).apply{text="‹";isAllCaps=false;contentDescription="Rekaman sebelumnya"}
 private val next=com.google.android.material.button.MaterialButton(context).apply{text="›";isAllCaps=false;contentDescription="Rekaman berikutnya"}
 private val controls=LinearLayout(context).apply{orientation=HORIZONTAL}
 private var record:WaveRecord?=null
 private var previousBusy:Boolean?=null;private var previousMessage:String?=null
 var streamMode=false
 var accentColor=context.tone(R.color.batch)
 var onSelect:((Int)->Unit)?=null
 init{
  orientation=VERTICAL
  info.textSize=12f;info.setTextColor(context.tone(R.color.muted));info.maxLines=2

  for(t in listOf(actual,predicted)){t.textSize=14f;t.setTypeface(t.typeface,Typeface.BOLD);t.setPadding(context.dp(10),context.dp(10),context.dp(10),context.dp(10));badges.addView(t,LayoutParams(0,-1,1f).apply{if(t===actual)marginEnd=context.dp(8)})}
  addView(badges);addView(wave,LayoutParams(-1,context.dp(170)).apply{topMargin=context.dp(12)})
  for(b in listOf(previous,next)){b.textSize=20f;b.minWidth=0;b.minHeight=context.dp(48);b.cornerRadius=context.dp(14);b.backgroundTintList=android.content.res.ColorStateList.valueOf(context.tone(R.color.popup));b.setTextColor(context.tone(R.color.bg))}
  controls.addView(previous,LayoutParams(context.dp(48),context.dp(48)))
  controls.addView(info,LayoutParams(0,-2,1f).apply{gravity=Gravity.CENTER_VERTICAL;marginStart=context.dp(8);marginEnd=context.dp(8)})
  info.gravity=Gravity.CENTER
  controls.addView(next,LayoutParams(context.dp(48),context.dp(48)))
  addView(controls,0)
  previous.setOnClickListener{record?.let{onSelect?.invoke(it.index-1)}};next.setOnClickListener{record?.let{onSelect?.invoke(it.index+1)}}
  show(null,false)
 }
 private fun classColor(label:String?):Int=when(label){"Normal"->context.tone(R.color.batch);"LBBB"->context.tone(R.color.stream);"RBBB"->context.tone(R.color.blue);else->context.tone(R.color.muted)}
 fun show(value:WaveRecord?,busy:Boolean,message:String?=null){
  if(record===value&&previousBusy==busy&&previousMessage==message)return
  record=value;previousBusy=busy;previousMessage=message
  info.text=when{value==null->message?:"Menunggu rekaman";streamMode->value.id;else->"Rekaman ${value.index+1}/${value.count}\n${value.id.substringAfterLast('/')}"}
  actual.visibility=if(streamMode)View.GONE else View.VISIBLE
  actual.text="Aktual\n${value?.actual?:"—"}";predicted.text="Prediksi\n${value?.predicted?:"—"}"
  for((v,name)in listOf(actual to value?.actual,predicted to value?.predicted)){val color=classColor(name);v.setTextColor(color);v.rounded(androidx.core.graphics.ColorUtils.setAlphaComponent(color,18),12,androidx.core.graphics.ColorUtils.setAlphaComponent(color,100))}
  wave.emptyMessage=if(busy)if(streamMode)"Menunggu ECG" else "Menunggu rekaman" else "Sumber tidak tersedia"
  wave.traceColor=accentColor;wave.show(value)
  previous.visibility=if(streamMode)View.GONE else View.VISIBLE;next.visibility=if(streamMode)View.GONE else View.VISIBLE
  previous.isEnabled=!busy&&value!=null&&value.index>0;next.isEnabled=!busy&&value!=null&&value.index<value.count-1
 }
}
