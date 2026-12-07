package id.ac.ecg.mobileedge.ui
import android.os.Bundle
import android.view.*
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.view.isVisible
import androidx.core.widget.doAfterTextChanged
import androidx.fragment.app.Fragment
import androidx.fragment.app.activityViewModels
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.recyclerview.widget.*
import id.ac.ecg.mobileedge.ui.BlurDialogBuilder as MaterialAlertDialogBuilder
import id.ac.ecg.mobileedge.R
import id.ac.ecg.mobileedge.databinding.FragmentCatalogueBinding
import id.ac.ecg.mobileedge.databinding.ItemCatalogueBinding
import kotlinx.coroutines.launch
import java.io.File
import java.util.Locale

data class CatalogueRow(val id: String, val title: String, val description: String, val folder: File)
private fun packageSourceLabel(id: String): String? = when {
    id.startsWith("d23_phone1124_") -> "Paket benchmark ponsel · 24 November"
    id.startsWith("d23_local1122_") || id.startsWith("d23_final1130_") -> "Paket kampanye kohort penuh"
    id.startsWith("d23_gru_") -> "Paket evaluasi GRU"
    id.startsWith("d23_e35_") || id in setOf("d23_sph", "d23_cpsc2018", "d23_sph_profile200", "d23_cpsc2018_profile200") -> "Paket arsip"
    else -> null
}
class CatalogueAdapter(private val delete: (CatalogueRow) -> Unit) : ListAdapter<CatalogueRow, CatalogueAdapter.Holder>(object : DiffUtil.ItemCallback<CatalogueRow>() {
    override fun areItemsTheSame(a: CatalogueRow, b: CatalogueRow) = a.id == b.id
    override fun areContentsTheSame(a: CatalogueRow, b: CatalogueRow) = a == b
}) {
    var deletionsEnabled:Boolean=true
        set(value){if(field!=value){field=value;notifyItemRangeChanged(0,itemCount)}}
    class Holder(val binding: ItemCatalogueBinding) : RecyclerView.ViewHolder(binding.root)
    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int) = Holder(ItemCatalogueBinding.inflate(LayoutInflater.from(parent.context), parent, false))
    override fun onBindViewHolder(holder: Holder, position: Int) {
        val row = getItem(position); holder.binding.itemTitle.text = row.title; holder.binding.details.text = row.description
        holder.binding.delete.isEnabled=deletionsEnabled
        holder.binding.delete.contentDescription = "Hapus ${row.title}"
        holder.binding.delete.setOnClickListener { delete(row) }
    }
}
abstract class CatalogueFragment : Fragment() {
    abstract val isModel: Boolean
    private val vm: EvaluationViewModel by activityViewModels()
    private var binding: FragmentCatalogueBinding? = null
    private val picker = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri -> (activity as? id.ac.ecg.mobileedge.MainActivity)?.isExternalPicker=false;if (uri != null) vm.upload(uri, isModel) }
    override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?) = FragmentCatalogueBinding.inflate(inflater, container, false).also { binding = it }.root
    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        val b = binding!!
        view.enterGently()
        b.title.text = if (isModel) "Kelola Model" else "Kelola Dataset"
        b.subtitle.text = if (isModel) "Paket TFLite tervalidasi, siap digunakan offline." else "Tensor ECG siap inferensi dan label referensi."
        b.upload.text = if (isModel) "Unggah Model" else "Unggah Dataset"
        b.upload.setOnClickListener { (activity as? id.ac.ecg.mobileedge.MainActivity)?.isExternalPicker=true;picker.launch(arrayOf("application/zip", "application/x-zip-compressed", "application/octet-stream")) }
        val adapter = CatalogueAdapter { row -> if(!vm.controller.unresolved) MaterialAlertDialogBuilder(requireContext()).setTitle("Hapus item?").setMessage(row.title)
            .setNegativeButton("Batal", null).setPositiveButton("Hapus") { _, _ -> vm.remove(row.folder) }.show() }
        b.list.layoutManager = LinearLayoutManager(requireContext()); b.list.adapter = adapter
        var allRows = emptyList<CatalogueRow>()
        fun filter() {
            val q=b.catalogueSearch.text.toString().trim()
            val shown=allRows.filter{q.isEmpty()||it.id.contains(q,true)||it.title.contains(q,true)||it.description.contains(q,true)}
            adapter.submitList(shown)
            b.itemCount.text=if(allRows.isEmpty())"Belum ada paket. Unggah ZIP untuk memulai." else "${shown.size} dari ${allRows.size} paket · offline"
        }
        b.catalogueSearch.doAfterTextChanged { filter() }
        viewLifecycleOwner.lifecycleScope.launch { viewLifecycleOwner.repeatOnLifecycle(Lifecycle.State.STARTED) {
            vm.state.collect { state ->
                adapter.deletionsEnabled=!state.busy&&!vm.controller.unresolved
                b.upload.isEnabled = !state.busy && !vm.controller.unresolved; b.loading.isVisible = state.busy
                val prefix = if (isModel) "Model diterima: " else "Dataset diterima: "
                b.status.text = if (state.status.startsWith(prefix)) {
                    val id = state.status.removePrefix(prefix)
                    prefix + if (isModel) modelTitle(id) else datasetTitle(id)
                } else if (state.status.startsWith("Model diterima: ") || state.status.startsWith("Dataset diterima: ")) "" else state.status
                val rows = if (isModel) state.models.map { m -> CatalogueRow(m.id, modelTitle(m.id),
                    "${if(m.metadata.getString("quantization")=="float32")"FP32" else m.metadata.getString("quantization")}\n" +
                    "%.2f MiB · %d kelas\n%s".format(Locale.US, File(m.folder, "model.tflite").length() / 1048576.0,m.classes.size,m.classes.joinToString(" · ")) +
                    (packageSourceLabel(m.id)?.let{"\n$it"} ?: ""), m.folder) }
                else state.datasets.map { d -> CatalogueRow(d.id, datasetTitle(d.id), "${d.count} rekaman · ${d.classes.size} kelas\n" +
                    "%.2f MiB · %s\n%s".format(Locale.US, File(d.folder, "samples.npy").length() / 1048576.0,if(d.variable)"panjang rekaman bervariasi" else d.shape.toString(),d.classes.joinToString(" · ")) +
                    (packageSourceLabel(d.id)?.let{"\n$it"} ?: ""), d.folder) }
                allRows=rows;filter()
                state.error?.let { error -> vm.clearError(); MaterialAlertDialogBuilder(requireContext()).setTitle("Paket ditolak").setMessage(error).setPositiveButton("OK", null).show() }
            }
        } }
    }
    override fun onDestroyView() { binding = null; super.onDestroyView() }
}
class ModelsFragment : CatalogueFragment() { override val isModel = true }
class DatasetsFragment : CatalogueFragment() { override val isModel = false }
