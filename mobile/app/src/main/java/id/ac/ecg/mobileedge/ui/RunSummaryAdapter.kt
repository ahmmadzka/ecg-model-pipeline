package id.ac.ecg.mobileedge.ui

import android.graphics.Typeface
import android.view.View
import android.view.ViewGroup
import android.widget.CheckBox
import android.widget.LinearLayout
import android.widget.TextView
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.ListAdapter
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.card.MaterialCardView
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.data.RunSummary

/** Recycles header rows; no RunItem or detailed evaluation data is held by the list. */
internal class RunSummaryAdapter(
    private val selected:Set<String>?=null,
    private val open:(RunSummary)->Unit={},
    private val select:(String,Boolean)->Boolean={_,_->true}
):ListAdapter<RunSummary,RunSummaryAdapter.Holder>(object:DiffUtil.ItemCallback<RunSummary>(){
    override fun areItemsTheSame(a:RunSummary,b:RunSummary)=a.id==b.id
    override fun areContentsTheSame(a:RunSummary,b:RunSummary)=a==b
}) {
    class Holder(val card:MaterialCardView,val title:TextView,val subtitle:TextView,val source:TextView,
        val time:TextView,val status:TextView):RecyclerView.ViewHolder(card){var binding=false}
    override fun onCreateViewHolder(parent:ViewGroup,type:Int):Holder {
        val ctx=parent.context
        val card=MaterialCardView(ctx).apply{
            radius=ctx.dp(18).toFloat();setCardBackgroundColor(ctx.tone(R.color.card));cardElevation=0f
            strokeWidth=ctx.dp(1);isClickable=true;isFocusable=true
            layoutParams=RecyclerView.LayoutParams(-1,-2).apply{bottomMargin=ctx.dp(10)}
        }
        val body=LinearLayout(ctx).apply{orientation=LinearLayout.VERTICAL;setPadding(ctx.dp(16),ctx.dp(10),ctx.dp(16),ctx.dp(12))}
        val title=if(selected==null)TextView(ctx)else CheckBox(ctx).apply{buttonTintList=android.content.res.ColorStateList.valueOf(ctx.tone(R.color.accent))}
        title.textSize=20f;title.setTypeface(title.typeface,Typeface.BOLD);title.setTextColor(ctx.tone(R.color.text));body.addView(title,LinearLayout.LayoutParams(-1,-2))
        val subtitle=body.label("",14f).apply{setTypeface(typeface,Typeface.BOLD);setTextColor(ctx.tone(R.color.text))}
        val source=body.label("",13f);val time=body.label("",12f);val status=body.label("",12f)
        card.addView(body)
        return Holder(card,title,subtitle,source,time,status)
    }
    override fun onBindViewHolder(holder:Holder,position:Int){
        val run=getItem(position);val j=run.json();val ctx=holder.card.context
        holder.binding=true
        holder.title.text=resultTitle(j)
        holder.subtitle.text="${modelTitle(run.modelId)} · ${resultMode(j)}"
        holder.source.text=resultSource(j);holder.time.text=resultMoment(j)
        holder.status.text=if(run.status!="COMPLETED")"Tidak lengkap" else run.accuracy?.let{"Akurasi ${pct(it)}"}.orEmpty()
        holder.status.visibility=if(holder.status.text.isBlank())View.GONE else View.VISIBLE
        holder.status.setTextColor(ctx.tone(if(run.status!="COMPLETED")R.color.error else R.color.muted))
        holder.card.strokeColor=ctx.tone(if(selected?.contains(run.id)==true)R.color.accent else R.color.border)
        if(holder.title is CheckBox){
            holder.title.isChecked=run.id in selected.orEmpty();holder.title.contentDescription="Pilih ${resultTitle(j)}"
            holder.title.setOnCheckedChangeListener{button,checked->if(!holder.binding){
                if(!select(run.id,checked)){holder.binding=true;button.isChecked=!checked;holder.binding=false}
                holder.card.strokeColor=ctx.tone(if(run.id in selected.orEmpty())R.color.accent else R.color.border)
            }}
            holder.card.setOnClickListener{holder.title.isChecked=!holder.title.isChecked}
        }else holder.card.setOnClickListener{open(run)}
        holder.binding=false
    }
}
