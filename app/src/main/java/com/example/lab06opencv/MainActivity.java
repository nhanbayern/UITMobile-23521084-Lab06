package com.example.lab06opencv;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.HorizontalScrollView;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.Core;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfRect;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.CLAHE;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.CascadeClassifier;
import org.opencv.objdetect.Objdetect;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String TAG = "Lab06OpenCV";
    private static final int REQUEST_PICK_IMAGE = 1001;
    private static final int MAX_IMAGE_SIDE = 1800;
    private static final String CASCADE_ASSET = "haarcascade_frontalface_default.xml";
    private static final double FACE_SCALE_FACTOR = 1.1;
    private static final int FACE_MIN_NEIGHBORS = 5;
    private static final int FACE_MIN_SIZE_DIVISOR = 10;
    private static final int FACE_MIN_SIZE_FLOOR = 48;
    private static final int DOCUMENT_MORPH_SIZE_MIN = 21;
    private static final int DOCUMENT_MORPH_SIZE_MAX = 101;
    private static final int DOCUMENT_MORPH_SIZE_DIVISOR = 32;
    private static final double DOCUMENT_BACKGROUND_SIGMA_DIVISOR = 10.0;
    private static final double DOCUMENT_BACKGROUND_SIGMA_MIN = 25.0;
    private static final double DOCUMENT_BACKGROUND_SIGMA_MAX = 90.0;
    private static final double DOCUMENT_GAMMA = 0.72;
    private static final double DOCUMENT_LIGHT_GAIN = 1.14;
    private static final double DOCUMENT_LIGHT_BIAS = 12.0;
    private static final double DOCUMENT_CHROMA_KEEP = 0.45;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());

    private ImageView imageView;
    private TextView statusText;
    private Button importButton;
    private Button faceButton;
    private Button shadowButton;
    private Button resetButton;

    private Bitmap sourceBitmap;
    private Bitmap displayedBitmap;
    private CascadeClassifier faceCascade;
    private boolean openCvReady;
    private boolean busy;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        logDebug("onCreate: starting UI and OpenCV initialization");
        buildUi();
        logDebug("onCreate: UI created");
        openCvReady = OpenCVLoader.initLocal();
        logDebug("onCreate: OpenCVLoader.initLocal()=" + openCvReady);
        if (openCvReady) {
            faceCascade = loadFaceCascade();
            logDebug("onCreate: faceCascade loaded=" + (faceCascade != null));
            setStatus(faceCascade == null
                    ? "OpenCV ready. Face cascade could not be loaded."
                    : "OpenCV ready. Import an image to start.");
        } else {
            setStatus("OpenCV could not be loaded on this device.");
        }
        updateButtons();
    }

    @Override
    protected void onDestroy() {
        logDebug("onDestroy: shutting down executor and recycling bitmaps");
        executor.shutdownNow();
        if (sourceBitmap != null && sourceBitmap != displayedBitmap) {
            logDebug("onDestroy: recycling sourceBitmap " + describeBitmap(sourceBitmap));
            sourceBitmap.recycle();
        }
        if (displayedBitmap != null) {
            logDebug("onDestroy: recycling displayedBitmap " + describeBitmap(displayedBitmap));
            displayedBitmap.recycle();
        }
        super.onDestroy();
    }

    @Override
    @SuppressWarnings("deprecation")
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        logDebug("onActivityResult: requestCode=" + requestCode
                + ", resultCode=" + resultCode
                + ", hasData=" + (data != null));
        if (requestCode != REQUEST_PICK_IMAGE || resultCode != RESULT_OK || data == null) {
            logDebug("onActivityResult: ignored result");
            return;
        }

        Uri imageUri = data.getData();
        if (imageUri == null) {
            logDebug("onActivityResult: imageUri=null");
            setStatus("No image selected.");
            return;
        }
        logDebug("onActivityResult: selected uri=" + imageUri
                + ", type=" + getContentResolver().getType(imageUri)
                + ", flags=" + data.getFlags());

        int takeFlags = data.getFlags() & Intent.FLAG_GRANT_READ_URI_PERMISSION;
        if (takeFlags != 0) {
            try {
                getContentResolver().takePersistableUriPermission(imageUri, takeFlags);
                logDebug("onActivityResult: persisted read permission for uri");
            } catch (SecurityException ignored) {
                // Some gallery providers grant a one-time read URI instead of a persistable one.
                logError("onActivityResult: persistable URI permission was not granted", ignored);
            }
        }

        try {
            Bitmap bitmap = decodeBitmapFromUri(imageUri);
            logDebug("onActivityResult: decoded bitmap " + describeBitmap(bitmap));
            replaceSourceBitmap(bitmap);
            setStatus("Image loaded: " + bitmap.getWidth() + " x " + bitmap.getHeight());
        } catch (IOException | IllegalArgumentException exception) {
            logError("onActivityResult: could not load image", exception);
            setStatus("Could not load image: " + exception.getMessage());
        }
    }

    private void buildUi() {
        int background = getColorCompat(R.color.app_background);
        int primary = getColorCompat(R.color.app_primary);
        int textColor = getColorCompat(R.color.app_text);
        int mutedColor = getColorCompat(R.color.app_muted);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(background);
        root.setPadding(dp(16), dp(16), dp(16), dp(12));

        TextView title = new TextView(this);
        title.setText("Lab06 OpenCV");
        title.setTextColor(primary);
        title.setTextSize(24);
        title.setGravity(Gravity.START);
        title.setTypeface(null, android.graphics.Typeface.BOLD);
        root.addView(title, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        ));

        statusText = new TextView(this);
        statusText.setTextColor(mutedColor);
        statusText.setTextSize(14);
        statusText.setPadding(0, dp(6), 0, dp(10));
        root.addView(statusText, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        ));

        HorizontalScrollView buttonScroller = new HorizontalScrollView(this);
        buttonScroller.setHorizontalScrollBarEnabled(false);
        LinearLayout buttonRow = new LinearLayout(this);
        buttonRow.setOrientation(LinearLayout.HORIZONTAL);

        importButton = createButton("Import Image");
        faceButton = createButton("Detect Faces");
        shadowButton = createButton("Remove Shadow");
        resetButton = createButton("Reset");

        buttonRow.addView(importButton);
        buttonRow.addView(faceButton);
        buttonRow.addView(shadowButton);
        buttonRow.addView(resetButton);
        buttonScroller.addView(buttonRow);
        root.addView(buttonScroller, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        ));

        imageView = new ImageView(this);
        imageView.setBackgroundColor(Color.WHITE);
        imageView.setScaleType(ImageView.ScaleType.FIT_CENTER);
        imageView.setAdjustViewBounds(true);
        imageView.setContentDescription("Selected image preview");
        imageView.setImageResource(android.R.drawable.ic_menu_gallery);
        LinearLayout.LayoutParams imageParams = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f
        );
        imageParams.topMargin = dp(14);
        root.addView(imageView, imageParams);

        importButton.setOnClickListener(view -> openImagePicker());
        faceButton.setOnClickListener(view -> detectFaces());
        shadowButton.setOnClickListener(view -> removeDocumentShadow());
        resetButton.setOnClickListener(view -> resetPreview());

        setContentView(root);
    }

    private Button createButton(String text) {
        Button button = new Button(this);
        button.setText(text);
        button.setAllCaps(false);
        button.setMinHeight(dp(44));
        button.setMinWidth(dp(112));
        LinearLayout.LayoutParams params = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
        );
        params.setMarginEnd(dp(8));
        button.setLayoutParams(params);
        return button;
    }

    @SuppressWarnings("deprecation")
    private int getColorCompat(int resourceId) {
        return getResources().getColor(resourceId);
    }

    private void openImagePicker() {
        logDebug("openImagePicker: launching ACTION_OPEN_DOCUMENT image picker");
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("image/*");
        intent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        startActivityForResult(intent, REQUEST_PICK_IMAGE);
    }

    private void detectFaces() {
        logDebug("detectFaces: requested, hasImage=" + hasImage()
                + ", faceCascadeLoaded=" + (faceCascade != null)
                + ", openCvReady=" + openCvReady
                + ", busy=" + busy);
        if (!hasImage() || faceCascade == null) {
            logDebug("detectFaces: skipped because image or cascade is missing");
            setStatus("Import an image and check the face cascade first.");
            return;
        }

        runImageTask("Detecting faces...", () -> {
            logDebug("detectFaces: task started with source " + describeBitmap(sourceBitmap));
            Bitmap input = sourceBitmap.copy(Bitmap.Config.ARGB_8888, false);
            logDebug("detectFaces: copied source bitmap " + describeBitmap(input));
            Mat rgba = new Mat();
            Mat gray = new Mat();
            MatOfRect faces = new MatOfRect();
            try {
                Utils.bitmapToMat(input, rgba);
                logDebug("detectFaces: bitmapToMat -> " + describeMat("rgba", rgba));
                Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY);
                logDebug("detectFaces: cvtColor RGBA2GRAY -> " + describeMat("gray", gray));
                Imgproc.equalizeHist(gray, gray);
                logDebug("detectFaces: equalizeHist complete -> " + describeMat("gray", gray));

                int minFace = Math.max(
                        FACE_MIN_SIZE_FLOOR,
                        Math.min(gray.rows(), gray.cols()) / FACE_MIN_SIZE_DIVISOR
                );
                logDebug("detectFaces: detectMultiScale params scaleFactor=" + FACE_SCALE_FACTOR
                        + ", minNeighbors=" + FACE_MIN_NEIGHBORS + ","
                        + " flags=CASCADE_SCALE_IMAGE, minFace=" + minFace + "x" + minFace
                        + ", maxFace=unbounded");
                faceCascade.detectMultiScale(
                        gray,
                        faces,
                        FACE_SCALE_FACTOR,
                        FACE_MIN_NEIGHBORS,
                        Objdetect.CASCADE_SCALE_IMAGE,
                        new Size(minFace, minFace),
                        new Size()
                );

                Rect[] detections = faces.toArray();
                logDebug("detectFaces: detectMultiScale result count=" + detections.length
                        + ", rects=" + describeRects(detections));
                int thickness = Math.max(4, Math.max(rgba.rows(), rgba.cols()) / 250);
                logDebug("detectFaces: drawing rectangles thickness=" + thickness);
                for (Rect face : detections) {
                    logDebug("detectFaces: drawing face rect x=" + face.x
                            + ", y=" + face.y
                            + ", width=" + face.width
                            + ", height=" + face.height);
                    Imgproc.rectangle(
                            rgba,
                            face.tl(),
                            face.br(),
                            new Scalar(0, 210, 120, 255),
                            thickness
                    );
                }

                Bitmap result = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888);
                logDebug("detectFaces: result bitmap allocated " + describeBitmap(result));
                Utils.matToBitmap(rgba, result);
                logDebug("detectFaces: matToBitmap complete " + describeBitmap(result));
                return new ImageResult(result, detections.length + " face(s) detected.");
            } finally {
                logDebug("detectFaces: releasing mats and input bitmap");
                rgba.release();
                gray.release();
                faces.release();
                input.recycle();
            }
        });
    }

    private void removeDocumentShadow() {
        logDebug("removeDocumentShadow: requested, hasImage=" + hasImage()
                + ", openCvReady=" + openCvReady
                + ", busy=" + busy);
        if (!hasImage()) {
            logDebug("removeDocumentShadow: skipped because image is missing");
            setStatus("Import a document or book image first.");
            return;
        }

        runImageTask("Removing document shadow...", () -> {
            logDebug("removeDocumentShadow: task started with source " + describeBitmap(sourceBitmap));
            Bitmap input = sourceBitmap.copy(Bitmap.Config.ARGB_8888, false);
            logDebug("removeDocumentShadow: copied source bitmap " + describeBitmap(input));
            Mat rgba = new Mat();
            Mat rgb = new Mat();
            Mat correctedRgb = new Mat();
            Mat outputRgba = new Mat();
            try {
                Utils.bitmapToMat(input, rgba);
                logDebug("removeDocumentShadow: bitmapToMat -> " + describeMat("rgba", rgba));
                Imgproc.cvtColor(rgba, rgb, Imgproc.COLOR_RGBA2RGB);
                logDebug("removeDocumentShadow: cvtColor RGBA2RGB -> " + describeMat("rgb", rgb));
                correctedRgb = enhanceDocumentLighting(rgb);
                logDebug("removeDocumentShadow: enhanceDocumentLighting -> "
                        + describeMat("correctedRgb", correctedRgb));
                Imgproc.cvtColor(correctedRgb, outputRgba, Imgproc.COLOR_RGB2RGBA);
                logDebug("removeDocumentShadow: cvtColor RGB2RGBA -> "
                        + describeMat("outputRgba", outputRgba));

                Bitmap result = Bitmap.createBitmap(outputRgba.cols(), outputRgba.rows(), Bitmap.Config.ARGB_8888);
                logDebug("removeDocumentShadow: result bitmap allocated " + describeBitmap(result));
                Utils.matToBitmap(outputRgba, result);
                logDebug("removeDocumentShadow: matToBitmap complete " + describeBitmap(result));
                return new ImageResult(result, "Document shadow removed.");
            } finally {
                logDebug("removeDocumentShadow: releasing mats and input bitmap");
                rgba.release();
                rgb.release();
                correctedRgb.release();
                outputRgba.release();
                input.recycle();
            }
        });
    }

    private Mat enhanceDocumentLighting(Mat rgb) {
        logDebug("enhanceDocumentLighting: start " + describeMat("rgb", rgb));
        Mat lab = new Mat();
        List<Mat> channels = new ArrayList<>();
        Mat background = new Mat();
        Mat light32 = new Mat();
        Mat background32 = new Mat();
        Mat corrected32 = new Mat();
        Mat correctedLight = new Mat();
        Mat gammaLut = new Mat();
        Mat correctedLab = new Mat();
        Mat correctedRgb = new Mat();
        CLAHE clahe = Imgproc.createCLAHE(1.8, new Size(8, 8));
        try {
            Imgproc.cvtColor(rgb, lab, Imgproc.COLOR_RGB2Lab);
            logDebug("enhanceDocumentLighting: cvtColor RGB2Lab -> " + describeMat("lab", lab));
            Core.split(lab, channels);
            logDebug("enhanceDocumentLighting: split Lab channels count=" + channels.size());

            Mat light = channels.get(0);
            estimateDocumentBackground(light, background);
            light.convertTo(light32, CvType.CV_32F);
            background.convertTo(background32, CvType.CV_32F);
            Core.add(background32, Scalar.all(1.0), background32);
            Core.divide(light32, background32, corrected32, 255.0);
            Core.normalize(corrected32, corrected32, 0, 255, Core.NORM_MINMAX);
            corrected32.convertTo(correctedLight, CvType.CV_8U);
            logDebug("enhanceDocumentLighting: divide background -> "
                    + describeMat("correctedLight", correctedLight));

            clahe.apply(correctedLight, correctedLight);
            logDebug("enhanceDocumentLighting: CLAHE applied -> "
                    + describeMat("correctedLight", correctedLight));
            gammaLut = createGammaLut(DOCUMENT_GAMMA);
            Core.LUT(correctedLight, gammaLut, correctedLight);
            correctedLight.convertTo(correctedLight, CvType.CV_8U, DOCUMENT_LIGHT_GAIN, DOCUMENT_LIGHT_BIAS);
            logDebug("enhanceDocumentLighting: gamma and light lift -> "
                    + describeMat("correctedLight", correctedLight));

            correctedLight.copyTo(light);
            reduceDocumentColorCast(channels.get(1));
            reduceDocumentColorCast(channels.get(2));
            Core.merge(channels, correctedLab);
            Imgproc.cvtColor(correctedLab, correctedRgb, Imgproc.COLOR_Lab2RGB);
            logDebug("enhanceDocumentLighting: Lab2RGB -> " + describeMat("correctedRgb", correctedRgb));
            return correctedRgb;
        } finally {
            for (Mat channel : channels) {
                channel.release();
            }
            clahe.collectGarbage();
            gammaLut.release();
            correctedLab.release();
            correctedLight.release();
            corrected32.release();
            background32.release();
            light32.release();
            background.release();
            lab.release();
        }
    }

    private void estimateDocumentBackground(Mat light, Mat background) {
        int minSide = Math.min(light.rows(), light.cols());
        int morphSize = chooseOddKernel(
                minSide,
                DOCUMENT_MORPH_SIZE_DIVISOR,
                DOCUMENT_MORPH_SIZE_MIN,
                DOCUMENT_MORPH_SIZE_MAX
        );
        double sigma = Math.max(
                DOCUMENT_BACKGROUND_SIGMA_MIN,
                Math.min(DOCUMENT_BACKGROUND_SIGMA_MAX, minSide / DOCUMENT_BACKGROUND_SIGMA_DIVISOR)
        );
        Mat kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, new Size(morphSize, morphSize));
        Mat closed = new Mat();
        try {
            Imgproc.morphologyEx(light, closed, Imgproc.MORPH_CLOSE, kernel);
            Imgproc.GaussianBlur(closed, background, new Size(0, 0), sigma);
            logDebug("estimateDocumentBackground: morphSize=" + morphSize
                    + ", sigma=" + sigma
                    + ", background=" + describeMat("background", background));
        } finally {
            closed.release();
            kernel.release();
        }
    }

    private void reduceDocumentColorCast(Mat chroma) {
        Mat neutral = new Mat(chroma.size(), chroma.type(), Scalar.all(128));
        Mat softened = new Mat();
        try {
            Core.addWeighted(
                    chroma,
                    DOCUMENT_CHROMA_KEEP,
                    neutral,
                    1.0 - DOCUMENT_CHROMA_KEEP,
                    0.0,
                    softened
            );
            softened.copyTo(chroma);
        } finally {
            softened.release();
            neutral.release();
        }
    }

    private Mat createGammaLut(double gamma) {
        Mat lut = new Mat(1, 256, CvType.CV_8U);
        byte[] values = new byte[256];
        for (int i = 0; i < values.length; i++) {
            int value = (int) Math.round(255.0 * Math.pow(i / 255.0, gamma));
            values[i] = (byte) (Math.max(0, Math.min(255, value)) & 0xFF);
        }
        lut.put(0, 0, values);
        return lut;
    }

    private int chooseOddKernel(int imageSide, int divisor, int minimum, int maximum) {
        int preferred = Math.max(minimum, imageSide / divisor);
        int kernel = Math.min(preferred, maximum);
        if (kernel % 2 == 0) {
            kernel++;
        }
        int result = Math.max(3, kernel);
        logDebug("chooseOddKernel: imageSide=" + imageSide
                + ", divisor=" + divisor
                + ", minimum=" + minimum
                + ", maximum=" + maximum
                + ", preferred=" + preferred
                + ", result=" + result);
        return result;
    }

    private void runImageTask(String busyMessage, ImageTask task) {
        logDebug("runImageTask: starting task, message=\"" + busyMessage + "\"");
        busy = true;
        setStatus(busyMessage);
        updateButtons();

        executor.execute(() -> {
            try {
                ImageResult result = task.run();
                logDebug("runImageTask: task completed, result=\"" + result.message + "\"");
                mainHandler.post(() -> {
                    logDebug("runImageTask: applying result on UI thread");
                    setDisplayedBitmap(result.bitmap);
                    setStatus(result.message);
                    busy = false;
                    updateButtons();
                });
            } catch (Exception exception) {
                logError("runImageTask: task failed", exception);
                mainHandler.post(() -> {
                    setStatus("Processing failed: " + exception.getMessage());
                    busy = false;
                    updateButtons();
                });
            }
        });
    }

    private CascadeClassifier loadFaceCascade() {
        logDebug("loadFaceCascade: start asset=" + CASCADE_ASSET);
        File cascadeDir = getDir("cascades", Context.MODE_PRIVATE);
        File cascadeFile = new File(cascadeDir, CASCADE_ASSET);
        logDebug("loadFaceCascade: cascadeDir=" + cascadeDir.getAbsolutePath()
                + ", cascadeFile=" + cascadeFile.getAbsolutePath());
        try (InputStream inputStream = getAssets().open(CASCADE_ASSET);
             FileOutputStream outputStream = new FileOutputStream(cascadeFile)) {
            byte[] buffer = new byte[4096];
            int read;
            long totalBytes = 0;
            while ((read = inputStream.read(buffer)) != -1) {
                outputStream.write(buffer, 0, read);
                totalBytes += read;
            }
            logDebug("loadFaceCascade: copied asset bytes=" + totalBytes
                    + ", fileLength=" + cascadeFile.length());
        } catch (IOException exception) {
            logError("loadFaceCascade: could not copy face cascade", exception);
            setStatus("Could not copy face cascade: " + exception.getMessage());
            return null;
        }

        CascadeClassifier classifier = new CascadeClassifier(cascadeFile.getAbsolutePath());
        boolean empty = classifier.empty();
        logDebug("loadFaceCascade: classifier.empty()=" + empty);
        return empty ? null : classifier;
    }

    private Bitmap decodeBitmapFromUri(Uri uri) throws IOException {
        logDebug("decodeBitmapFromUri: start uri=" + uri
                + ", type=" + getContentResolver().getType(uri));
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        try (InputStream stream = getContentResolver().openInputStream(uri)) {
            BitmapFactory.decodeStream(stream, null, bounds);
        }
        logDebug("decodeBitmapFromUri: bounds width=" + bounds.outWidth
                + ", height=" + bounds.outHeight
                + ", mimeType=" + bounds.outMimeType);

        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            logDebug("decodeBitmapFromUri: invalid bounds");
            throw new IllegalArgumentException("unsupported image format");
        }

        BitmapFactory.Options decodeOptions = new BitmapFactory.Options();
        decodeOptions.inPreferredConfig = Bitmap.Config.ARGB_8888;
        decodeOptions.inSampleSize = chooseSampleSize(bounds.outWidth, bounds.outHeight);
        logDebug("decodeBitmapFromUri: decode inSampleSize=" + decodeOptions.inSampleSize
                + ", preferredConfig=" + decodeOptions.inPreferredConfig);

        Bitmap decoded;
        try (InputStream stream = getContentResolver().openInputStream(uri)) {
            decoded = BitmapFactory.decodeStream(stream, null, decodeOptions);
        }

        if (decoded == null) {
            logDebug("decodeBitmapFromUri: decoder returned null");
            throw new IllegalArgumentException("image decoder returned no bitmap");
        }
        logDebug("decodeBitmapFromUri: decoded " + describeBitmap(decoded));
        Bitmap copy = decoded.copy(Bitmap.Config.ARGB_8888, false);
        logDebug("decodeBitmapFromUri: copied to ARGB_8888 " + describeBitmap(copy));
        if (copy != decoded) {
            decoded.recycle();
            logDebug("decodeBitmapFromUri: recycled intermediate decoded bitmap");
        }
        return copy;
    }

    private int chooseSampleSize(int width, int height) {
        int sampleSize = 1;
        int largestSide = Math.max(width, height);
        while (largestSide / sampleSize > MAX_IMAGE_SIDE) {
            sampleSize *= 2;
        }
        logDebug("chooseSampleSize: width=" + width
                + ", height=" + height
                + ", largestSide=" + largestSide
                + ", maxImageSide=" + MAX_IMAGE_SIDE
                + ", sampleSize=" + sampleSize);
        return sampleSize;
    }

    private void replaceSourceBitmap(Bitmap bitmap) {
        logDebug("replaceSourceBitmap: new bitmap " + describeBitmap(bitmap)
                + ", oldSource=" + describeBitmap(sourceBitmap)
                + ", oldDisplayed=" + describeBitmap(displayedBitmap));
        Bitmap oldSource = sourceBitmap;
        Bitmap oldDisplayed = displayedBitmap;
        sourceBitmap = bitmap;
        displayedBitmap = bitmap;
        imageView.setImageBitmap(bitmap);
        if (oldDisplayed != null && oldDisplayed != oldSource && !oldDisplayed.isRecycled()) {
            logDebug("replaceSourceBitmap: recycling oldDisplayed " + describeBitmap(oldDisplayed));
            oldDisplayed.recycle();
        }
        if (oldSource != null && !oldSource.isRecycled()) {
            logDebug("replaceSourceBitmap: recycling oldSource " + describeBitmap(oldSource));
            oldSource.recycle();
        }
        updateButtons();
    }

    private void setDisplayedBitmap(Bitmap bitmap) {
        logDebug("setDisplayedBitmap: new bitmap " + describeBitmap(bitmap)
                + ", oldDisplayed=" + describeBitmap(displayedBitmap));
        recycleIfOwned(displayedBitmap);
        displayedBitmap = bitmap;
        imageView.setImageBitmap(bitmap);
        updateButtons();
    }

    private void recycleIfOwned(Bitmap bitmap) {
        if (bitmap != null && bitmap != sourceBitmap && !bitmap.isRecycled()) {
            logDebug("recycleIfOwned: recycling " + describeBitmap(bitmap));
            bitmap.recycle();
        }
    }

    private void resetPreview() {
        logDebug("resetPreview: requested, hasSource=" + (sourceBitmap != null));
        if (sourceBitmap == null) {
            return;
        }
        recycleIfOwned(displayedBitmap);
        displayedBitmap = sourceBitmap;
        imageView.setImageBitmap(sourceBitmap);
        setStatus("Original image restored.");
        updateButtons();
    }

    private boolean hasImage() {
        boolean result = sourceBitmap != null && !sourceBitmap.isRecycled();
        logDebug("hasImage: " + result + ", source=" + describeBitmap(sourceBitmap));
        return result;
    }

    private void updateButtons() {
        boolean ready = openCvReady && hasImage() && !busy;
        importButton.setEnabled(!busy);
        faceButton.setEnabled(ready && faceCascade != null);
        shadowButton.setEnabled(ready);
        resetButton.setEnabled(ready && displayedBitmap != sourceBitmap);
        logDebug("updateButtons: ready=" + ready
                + ", importEnabled=" + importButton.isEnabled()
                + ", faceEnabled=" + faceButton.isEnabled()
                + ", shadowEnabled=" + shadowButton.isEnabled()
                + ", resetEnabled=" + resetButton.isEnabled());
    }

    private void setStatus(String message) {
        logDebug("setStatus: " + message);
        statusText.setText(message);
    }

    private void logDebug(String message) {
        Log.d(TAG, message);
    }

    private void logError(String message, Throwable throwable) {
        Log.e(TAG, message, throwable);
    }

    private String describeBitmap(Bitmap bitmap) {
        if (bitmap == null) {
            return "null";
        }
        return bitmap.getWidth() + "x" + bitmap.getHeight()
                + ", config=" + bitmap.getConfig()
                + ", recycled=" + bitmap.isRecycled();
    }

    private String describeMat(String name, Mat mat) {
        if (mat == null) {
            return name + "=null";
        }
        return name + "{rows=" + mat.rows()
                + ", cols=" + mat.cols()
                + ", type=" + mat.type()
                + ", channels=" + mat.channels()
                + ", empty=" + mat.empty()
                + "}";
    }

    private String describeRects(Rect[] rects) {
        if (rects == null || rects.length == 0) {
            return "[]";
        }
        StringBuilder builder = new StringBuilder("[");
        for (int i = 0; i < rects.length; i++) {
            Rect rect = rects[i];
            if (i > 0) {
                builder.append(", ");
            }
            builder.append("{x=").append(rect.x)
                    .append(", y=").append(rect.y)
                    .append(", w=").append(rect.width)
                    .append(", h=").append(rect.height)
                    .append("}");
        }
        builder.append("]");
        return builder.toString();
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }

    private interface ImageTask {
        ImageResult run() throws Exception;
    }

    private static final class ImageResult {
        final Bitmap bitmap;
        final String message;

        ImageResult(Bitmap bitmap, String message) {
            this.bitmap = bitmap;
            this.message = message;
        }
    }
}
