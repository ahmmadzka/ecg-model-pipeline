package id.ac.ecg.mobileedge.test;
import java.io.File;
/** New fixture root; original fixture provider and storage are unchanged. */
public class RecordDocumentsProvider extends DummyDocumentsProvider {
    @Override protected String assetFolder() { return "record3"; }
    @Override protected String rootTitle() { return "ECG Full Record Tests"; }
    @Override protected String storageFolder() { return "record3_saf"; }
    @Override protected File directory() {
        File f=new File(getContext().getExternalFilesDir(null),storageFolder()); f.mkdirs(); return f;
    }
}
