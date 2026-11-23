package org.citridistill.demo;

import android.Manifest;
import android.content.pm.PackageManager;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.activity.ComponentActivity;
import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.ImageProxy;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.content.ContextCompat;

import com.google.common.util.concurrent.ListenableFuture;

import org.tensorflow.lite.Interpreter;

import java.io.FileInputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Live camera and photo classifier for the distilled AgriVision-L5 model (TensorFlow Lite, on the phone, offline). */
public class MainActivity extends ComponentActivity {
    private static final String[] CLASSES = {"blackspot", "canker", "dieback", "healthy"};
    private static final int SIZE = 256;                       // model input 256 x 256 x 3, RGB 0-255 (scaling is inside the model)

    private Interpreter tflite;
    private final ExecutorService cameraExecutor = Executors.newSingleThreadExecutor();
    private PreviewView preview;
    private ImageView photo;
    private TextView top, probs;
    private volatile boolean liveMode = true;
    private ProcessCameraProvider cameraProvider;

    private final ActivityResultLauncher<String> askCamera =
            registerForActivityResult(new ActivityResultContracts.RequestPermission(), granted -> {
                if (granted) startCamera(); else top.setText("Camera permission needed for live mode");
            });
    private final ActivityResultLauncher<String> pickImage =
            registerForActivityResult(new ActivityResultContracts.GetContent(), this::classifyPhoto);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);
        preview = findViewById(R.id.preview);
        photo = findViewById(R.id.photo);
        top = findViewById(R.id.top);
        probs = findViewById(R.id.probs);
        try {
            tflite = new Interpreter(loadModel("citridistill_agrivision_l5.tflite"), new Interpreter.Options().setNumThreads(4));
        } catch (Exception e) {
            top.setText("Model could not be loaded: " + e.getMessage());
            return;
        }
        ((Button) findViewById(R.id.pick)).setOnClickListener(v -> pickImage.launch("image/*"));
        ((Button) findViewById(R.id.live)).setOnClickListener(v -> {
            liveMode = true; photo.setVisibility(View.GONE); preview.setVisibility(View.VISIBLE);
            if (cameraProvider == null) requestCamera();
        });
        requestCamera();
    }

    private void requestCamera() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera();
        else askCamera.launch(Manifest.permission.CAMERA);
    }

    private MappedByteBuffer loadModel(String name) throws Exception {
        AssetFileDescriptor fd = getAssets().openFd(name);
        try (FileInputStream in = new FileInputStream(fd.getFileDescriptor())) {
            return in.getChannel().map(FileChannel.MapMode.READ_ONLY, fd.getStartOffset(), fd.getDeclaredLength());
        }
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> future = ProcessCameraProvider.getInstance(this);
        future.addListener(() -> {
            try {
                cameraProvider = future.get();
                Preview p = new Preview.Builder().build();
                p.setSurfaceProvider(preview.getSurfaceProvider());
                ImageAnalysis analysis = new ImageAnalysis.Builder()
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .build();
                analysis.setAnalyzer(cameraExecutor, this::analyzeFrame);
                cameraProvider.unbindAll();
                cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, p, analysis);
                top.setText("Point at a citrus fruit");
            } catch (Exception e) {
                top.setText("Camera error: " + e.getMessage());
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private void analyzeFrame(ImageProxy image) {
        try {
            if (!liveMode) return;
            Bitmap bmp = image.toBitmap();
            int rot = image.getImageInfo().getRotationDegrees();
            if (rot != 0) {
                Matrix m = new Matrix(); m.postRotate(rot);
                bmp = Bitmap.createBitmap(bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), m, true);
            }
            float[] p = new float[4];
            long ms = classify(bmp, p);
            runOnUiThread(() -> { if (liveMode) show(p, ms); });
        } finally {
            image.close();
        }
    }

    private void classifyPhoto(Uri uri) {
        if (uri == null) return;
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            Bitmap bmp = BitmapFactory.decodeStream(in);
            if (bmp == null) { top.setText("Could not read this photo"); return; }
            liveMode = false;
            photo.setImageBitmap(bmp); photo.setVisibility(View.VISIBLE); preview.setVisibility(View.INVISIBLE);
            float[] p = new float[4];
            long ms = classify(bmp, p);
            show(p, ms);
        } catch (Exception e) {
            top.setText("Photo error: " + e.getMessage());
        }
    }

    /** Centre square crop, resize to 256 x 256, RGB floats 0-255, run the model. Returns milliseconds. */
    private synchronized long classify(Bitmap src, float[] out) {
        int s = Math.min(src.getWidth(), src.getHeight());
        Bitmap sq = Bitmap.createBitmap(src, (src.getWidth() - s) / 2, (src.getHeight() - s) / 2, s, s);
        Bitmap in = Bitmap.createScaledBitmap(sq, SIZE, SIZE, true);
        int[] px = new int[SIZE * SIZE];
        in.getPixels(px, 0, SIZE, 0, 0, SIZE, SIZE);
        ByteBuffer buf = ByteBuffer.allocateDirect(4 * SIZE * SIZE * 3).order(ByteOrder.nativeOrder());
        for (int v : px) {
            buf.putFloat((v >> 16) & 0xFF); buf.putFloat((v >> 8) & 0xFF); buf.putFloat(v & 0xFF);
        }
        buf.rewind();
        float[][] res = new float[1][4];
        long t0 = System.nanoTime();
        tflite.run(buf, res);
        long ms = (System.nanoTime() - t0) / 1_000_000;
        System.arraycopy(res[0], 0, out, 0, 4);
        return ms;
    }

    private void show(float[] p, long ms) {
        int best = 0;
        for (int i = 1; i < 4; i++) if (p[i] > p[best]) best = i;
        top.setText(String.format(Locale.US, "%s  %.1f %%", CLASSES[best], 100 * p[best]));
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 4; i++) {
            int bars = Math.round(p[i] * 20);
            sb.append(String.format(Locale.US, "%-10s %5.1f %% ", CLASSES[i], 100 * p[i]));
            for (int b = 0; b < bars; b++) sb.append('#');
            sb.append('\n');
        }
        sb.append(String.format(Locale.US, "model time %d ms on this phone", ms));
        probs.setText(sb.toString());
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        cameraExecutor.shutdown();
        if (tflite != null) tflite.close();
    }
}
