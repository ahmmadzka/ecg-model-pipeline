package id.ac.ecg.mobileedge.test;

import android.database.Cursor;
import android.database.MatrixCursor;
import android.os.CancellationSignal;
import android.os.ParcelFileDescriptor;
import android.provider.DocumentsContract.Document;
import android.provider.DocumentsContract.Root;
import android.provider.DocumentsProvider;
import java.io.*;
import java.util.Arrays;

/** Test APK only; Java avoids relying on libraries deduplicated into the target APK. */
public class DummyDocumentsProvider extends DocumentsProvider {
    protected String assetFolder() { return "v2210"; }
    protected String rootTitle() { return "ECG V2210 Tests"; }
    protected String storageFolder() { return "v2210_saf"; }
    protected File directory() { File f = new File(getContext().getFilesDir(), storageFolder()); f.mkdirs(); return f; }
    @Override public boolean onCreate() {
        try {
            for (String name : getContext().getAssets().list(assetFolder())) {
                File file = new File(directory(), name);
                if (!file.exists()) try (InputStream in = getContext().getAssets().open(assetFolder() + "/" + name); OutputStream out = new FileOutputStream(file)) {
                    byte[] b = new byte[65536]; int n; while ((n = in.read(b)) >= 0) out.write(b, 0, n);
                }
            }
            return true;
        } catch (IOException e) { throw new IllegalStateException(e); }
    }
    private File file(String id) {
        if (id.contains("/") || id.contains("\\") || id.equals("..")) throw new IllegalArgumentException("Invalid document ID");
        return new File(directory(), id);
    }
    @Override public Cursor queryRoots(String[] projection) {
        String[] columns = projection == null ? new String[]{Root.COLUMN_ROOT_ID, Root.COLUMN_TITLE, Root.COLUMN_FLAGS, Root.COLUMN_DOCUMENT_ID, Root.COLUMN_MIME_TYPES, Root.COLUMN_AVAILABLE_BYTES} : projection;
        MatrixCursor cursor = new MatrixCursor(columns);
        cursor.newRow().add(Root.COLUMN_ROOT_ID, "dummy").add(Root.COLUMN_TITLE, rootTitle())
            .add(Root.COLUMN_FLAGS, Root.FLAG_SUPPORTS_CREATE | Root.FLAG_SUPPORTS_IS_CHILD)
            .add(Root.COLUMN_DOCUMENT_ID, "root").add(Root.COLUMN_MIME_TYPES, "*/*").add(Root.COLUMN_AVAILABLE_BYTES, 1024L * 1024 * 1024);
        return cursor;
    }
    private MatrixCursor cursor(String[] projection) {
        return new MatrixCursor(projection == null ? new String[]{Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE, Document.COLUMN_FLAGS, Document.COLUMN_SIZE, Document.COLUMN_LAST_MODIFIED} : projection);
    }
    private void row(MatrixCursor cursor, String id) {
        boolean root = id.equals("root"); File f = root ? directory() : file(id);
        String mime = root ? Document.MIME_TYPE_DIR : f.getName().endsWith(".zip") ? "application/zip" : f.getName().endsWith(".json") ? "application/json" : "text/csv";
        cursor.newRow().add(Document.COLUMN_DOCUMENT_ID, id).add(Document.COLUMN_DISPLAY_NAME, root ? rootTitle() : f.getName())
            .add(Document.COLUMN_MIME_TYPE, mime).add(Document.COLUMN_FLAGS, root ? Document.FLAG_DIR_SUPPORTS_CREATE : Document.FLAG_SUPPORTS_WRITE)
            .add(Document.COLUMN_SIZE, root ? 0 : f.length()).add(Document.COLUMN_LAST_MODIFIED, f.lastModified());
    }
    @Override public Cursor queryDocument(String id, String[] projection) { MatrixCursor c = cursor(projection); row(c, id); return c; }
    @Override public Cursor queryChildDocuments(String parent, String[] projection, String sortOrder) {
        if (!parent.equals("root")) throw new IllegalArgumentException("Invalid parent");
        MatrixCursor c = cursor(projection); File[] files = directory().listFiles();
        Arrays.sort(files, (a,b) -> a.getName().compareTo(b.getName()));
        // Keep imports visible despite exports accumulated by repeated test runs.
        // Created exports remain addressable through their real document URIs.
        for (File f : files) if (f.getName().endsWith(".zip")) row(c, f.getName()); return c;
    }
    @Override public ParcelFileDescriptor openDocument(String id, String mode, CancellationSignal signal) throws FileNotFoundException {
        return ParcelFileDescriptor.open(file(id), ParcelFileDescriptor.parseMode(mode));
    }
    @Override public String createDocument(String parent, String mimeType, String displayName) throws FileNotFoundException {
        if (!parent.equals("root")) throw new IllegalArgumentException("Invalid parent"); File f = file(displayName);
        try { if (!f.createNewFile()) throw new IOException("File already exists"); return f.getName(); }
        catch (IOException e) { throw new FileNotFoundException(e.getMessage()); }
    }
    @Override public boolean isChildDocument(String parent, String id) { return parent.equals("root") && !id.equals("root"); }
}
