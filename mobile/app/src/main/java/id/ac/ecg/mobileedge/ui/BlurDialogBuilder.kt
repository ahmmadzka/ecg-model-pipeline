package id.ac.ecg.mobileedge.ui
import id.ac.ecg.mobileedge.R

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.graphics.Bitmap
import android.graphics.Canvas
import android.view.View
import android.widget.ImageView
import androidx.appcompat.app.AlertDialog
import com.google.android.material.dialog.MaterialAlertDialogBuilder

/** One small snapshot per modal, compatible with API26; no continuous blur cost. */
class BlurDialogBuilder(context:Context):MaterialAlertDialogBuilder(context) {
    override fun create():AlertDialog {
        val dialogShape=com.google.android.material.shape.MaterialShapeDrawable(com.google.android.material.shape.ShapeAppearanceModel.builder().setAllCornerSizes(context.dp(28).toFloat()).build()).apply{fillColor=android.content.res.ColorStateList.valueOf(context.tone(R.color.card))}
        setBackground(dialogShape);setBackgroundInsetStart(context.dp(20));setBackgroundInsetEnd(context.dp(20))
        val dialog=super.create()
        var ctx:Context?=context
        while(ctx is ContextWrapper && ctx !is Activity)ctx=ctx.baseContext
        val activity=ctx as? Activity ?: return dialog
        val source=activity.window.decorView as? android.view.ViewGroup ?: return dialog
        var overlay:ImageView?=null
        dialog.window?.decorView?.addOnAttachStateChangeListener(object:View.OnAttachStateChangeListener {
            override fun onViewAttachedToWindow(v:View){
                dialog.findViewById<android.widget.TextView>(androidx.appcompat.R.id.alertTitle)?.apply{textSize=20f;setTypeface(typeface,android.graphics.Typeface.BOLD)}
                dialog.findViewById<android.widget.TextView>(android.R.id.message)?.textSize=14f
                // Reset inherited end margins so actions align with the shared 24dp content edge.
                val actionPanel=dialog.findViewById<View>(androidx.appcompat.R.id.buttonPanel)
                actionPanel?.setPadding(context.dp(24),context.dp(12),context.dp(24),context.dp(20))
                // Material wraps ButtonBarLayout in a ScrollView with another 8dp inset.
                // Keep one content gutter; preserve the bar's automatic narrow-screen stacking.
                listOf(-1,-2,-3).mapNotNull{dialog.getButton(it)?.parent as? View}.distinct().forEach{bar->
                    if(bar!==actionPanel)bar.setPadding(0,0,0,0)
                }
                for(which in listOf(-1,-2,-3))dialog.getButton(which)?.apply{
                    isAllCaps=false;setTextColor(context.tone(R.color.bg));minHeight=context.dp(48);textSize=15f;setTypeface(typeface,android.graphics.Typeface.BOLD)
                    background=android.graphics.drawable.GradientDrawable().apply{setColor(android.graphics.Color.WHITE);cornerRadius=context.dp(14).toFloat()}
                    backgroundTintList=android.content.res.ColorStateList.valueOf(android.graphics.Color.WHITE)
                    androidx.core.view.ViewCompat.setBackgroundTintList(this,android.content.res.ColorStateList.valueOf(android.graphics.Color.WHITE))
                    if(this is com.google.android.material.button.MaterialButton){cornerRadius=context.dp(14);strokeWidth=0}
                    setPadding(context.dp(18),context.dp(10),context.dp(18),context.dp(10))
                    (layoutParams as? android.view.ViewGroup.MarginLayoutParams)?.let{it.marginStart=context.dp(8);it.marginEnd=0;it.topMargin=0;it.bottomMargin=0;layoutParams=it}
                }
                if(source.width<=0 || source.height<=0)return
                val width=maxOf(1,source.width/16);val height=maxOf(1,source.height/16)
                val bitmap=Bitmap.createBitmap(width,height,Bitmap.Config.ARGB_8888)
                val canvas=Canvas(bitmap);canvas.scale(width.toFloat()/source.width,height.toFloat()/source.height);source.draw(canvas)
                val pixels=IntArray(width*height);bitmap.getPixels(pixels,0,width,0,0,width,height)
                repeat(3){
                    val previous=pixels.copyOf()
                    for(y in 0 until height)for(x in 0 until width){
                        var r=0;var g=0;var b=0;var n=0
                        for(dy in -1..1)for(dx in -1..1){val c=previous[(y+dy).coerceIn(0,height-1)*width+(x+dx).coerceIn(0,width-1)];r+=(c shr 16)and 255;g+=(c shr 8)and 255;b+=c and 255;n++}
                        pixels[y*width+x]=android.graphics.Color.rgb(r/n,g/n,b/n)
                    }
                }
                bitmap.setPixels(pixels,0,width,0,0,width,height)
                overlay=ImageView(context).apply{setImageBitmap(bitmap);scaleType=ImageView.ScaleType.FIT_XY;layout(0,0,source.width,source.height);isClickable=false}
                source.overlay.add(overlay!!)
            }
            override fun onViewDetachedFromWindow(v:View){overlay?.let{source.overlay.remove(it);it.setImageDrawable(null)};overlay=null}
        })
        return dialog
    }
}

class BlurSpinner @JvmOverloads constructor(context:Context,attrs:android.util.AttributeSet?=null):androidx.appcompat.widget.AppCompatSpinner(context,attrs){
 override fun performClick():Boolean {
  if(!isEnabled)return false
  val a=adapter ?: return false
  BlurDialogBuilder(context).setTitle(prompt ?: "Pilih item").setSingleChoiceItems((0 until a.count).map{a.getItem(it).toString()}.toTypedArray(),selectedItemPosition){dialog,index->setSelection(index);dialog.dismiss()}.setNegativeButton("Batal",null).show()
  return true
 }
}
