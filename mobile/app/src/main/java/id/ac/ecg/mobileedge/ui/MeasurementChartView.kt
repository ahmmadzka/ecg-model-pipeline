package id.ac.ecg.mobileedge.ui

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.View
import java.util.Locale

/** Only measured points are rendered. Empty/missing data is never a synthetic waveform. */
class MeasurementChartView(context: Context, attrs: AttributeSet? = null) : View(context,attrs) {
    var lineColor:Int?=null
    private var points=emptyList<Pair<Double,Double>>()
    private var title="Pengukuran";private var unit="";private var minimumTop=1.0
    private val paint=Paint(Paint.ANTI_ALIAS_FLAG)
    private val density=resources.displayMetrics.density
    fun show(title:String,unit:String,values:List<Pair<Double,Double>>,minimumTop:Double=1.0){
        this.title=title;this.unit=unit;this.minimumTop=minimumTop
        points=values.filter{it.first.isFinite()&&it.second.isFinite()};contentDescription="$title, ${points.size} sampel terukur, satuan $unit"
        invalidate()
    }
    override fun onDraw(canvas:Canvas){
        super.onDraw(canvas);val left=46*density;val top=30*density;val bottom=height-22*density;val right=width-8*density
        if(right<=left||bottom<=top)return
        paint.style=Paint.Style.FILL;paint.textSize=11*resources.displayMetrics.scaledDensity;paint.color=Color.rgb(186,201,222)
        canvas.drawText(title,0f,17*density,paint)
        if(points.isEmpty()){canvas.drawText("—",left,top+24*density,paint);return}
        val maxY=maxOf(minimumTop,points.maxOf{it.second}*1.12);val minX=points.first().first;val maxX=points.last().first
        paint.strokeWidth=density;paint.color=Color.rgb(62,85,116)
        for(i in 0..2){val y=bottom-(bottom-top)*i/2;canvas.drawLine(left,y,right,y,paint)}
        paint.color=Color.rgb(186,201,222);paint.textSize=9*resources.displayMetrics.scaledDensity
        canvas.drawText(String.format(Locale.US,"%.0f",maxY),0f,top+4*density,paint);canvas.drawText("0",0f,bottom,paint)
        canvas.drawText(unit,left,bottom+16*density,paint)
        canvas.drawText(if(maxX>=1000)String.format(Locale.US,"%.2f s",maxX/1000.0)else String.format(Locale.US,"%.1f ms",maxX),right-65*density,bottom+16*density,paint)
        val path=Path()
        points.forEachIndexed{i,p->val x=if(maxX==minX)left else left+((p.first-minX)/(maxX-minX)*(right-left)).toFloat();val y=bottom-(p.second/maxY*(bottom-top)).toFloat();if(i==0)path.moveTo(x,y)else path.lineTo(x,y)}
        paint.style=Paint.Style.STROKE;paint.strokeWidth=2*density;paint.color=lineColor ?: if(unit=="MiB")Color.rgb(117,207,255)else Color.rgb(190,255,66)
        if(points.size==1){paint.style=Paint.Style.FILL;canvas.drawCircle(left,bottom-(points[0].second/maxY*(bottom-top)).toFloat(),3*density,paint)}else canvas.drawPath(path,paint)
    }
}
