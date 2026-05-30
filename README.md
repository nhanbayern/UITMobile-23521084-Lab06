# Lab06 OpenCV Android

<p align="center">
  <img src="https://img.shields.io/badge/Android-Lab06-3DDC84?style=for-the-badge&logo=android&logoColor=white" alt="Android">
  <img src="https://img.shields.io/badge/Java-17-ED8B00?style=for-the-badge&logo=openjdk&logoColor=white" alt="Java 17">
  <img src="https://img.shields.io/badge/OpenCV-4.13.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV 4.13.0">
  <img src="https://img.shields.io/badge/Gradle-9.1.0-02303A?style=for-the-badge&logo=gradle&logoColor=white" alt="Gradle 9.1.0">
</p>

<p align="center">
  <b>Android image-processing app using OpenCV for face detection and document shadow removal.</b>
</p>

<p align="center">
  <a href="https://github.com/nhanbayern/UITMobile-23521084-Lab06">
    GitHub Repository
  </a>
</p>

## Overview

This Lab06 project implements two OpenCV image-processing features in one Android application:

- Import an image from the Android file picker.
- Detect frontal faces in the selected image.
- Remove shadows from book, paper, or document photos to improve readability.

Repository: [nhanbayern/UITMobile-23521084-Lab06](https://github.com/nhanbayern/UITMobile-23521084-Lab06)

The app uses the official OpenCV Android AAR from Maven Central, so it does not require manually importing the old OpenCV SDK module or installing OpenCV Manager.

## Tech Stack

| Layer | Technology |
| --- | --- |
| Language | Java 17 |
| Platform | Android |
| Computer Vision | OpenCV Android `4.13.0` |
| Face Detection | Haar Cascade `haarcascade_frontalface_default.xml` |
| Build System | Gradle Wrapper `9.1.0` |
| Android Gradle Plugin | `9.0.1` |
| SDK | `compileSdk 36`, `targetSdk 36`, `minSdk 23` |

## Features

### Face Detection

- Loads `haarcascade_frontalface_default.xml` from app assets.
- Converts the selected image to grayscale.
- Applies histogram equalization to improve contrast.
- Runs `CascadeClassifier.detectMultiScale(...)`.
- Draws green bounding boxes around detected faces.

### Document Shadow Removal

- Works with photos of books, notes, paper, and printed documents.
- Estimates uneven lighting/background for each RGB channel.
- Normalizes the original image using the estimated background.
- Applies CLAHE contrast enhancement to make the document easier to read.

## Results

### Face Detection

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./results/face-detection-1.png" alt="Face Detection 1" width="100%">
      <br>
      <b>Face Detection 1</b>
    </td>
    <td width="50%" align="center">
      <img src="./results/face-detection-2.png" alt="Face Detection 2" width="100%">
      <br>
      <b>Face Detection 2</b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./results/face-detection-brazil.png" alt="Face Detection Brazil" width="100%">
      <br>
      <b>Face Detection Brazil</b>
    </td>
    <td width="50%" align="center">
      <img src="./results/face-detection-portugal.png" alt="Face Detection Portugal" width="100%">
      <br>
      <b>Face Detection Portugal</b>
    </td>
  </tr>
</table>

### Remove Shadow - Before / After

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./results/removeshadow-1-before.png" alt="Remove Shadow 1 Before" width="100%">
      <br>
      <b>Before 1</b>
    </td>
    <td width="50%" align="center">
      <img src="./results/removeshadow-1-after.png" alt="Remove Shadow 1 After" width="100%">
      <br>
      <b>After 1</b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./results/removeshadow-2-before.png" alt="Remove Shadow 2 Before" width="100%">
      <br>
      <b>Before 2</b>
    </td>
    <td width="50%" align="center">
      <img src="./results/removeshadow-2-after.png" alt="Remove Shadow 2 After" width="100%">
      <br>
      <b>After 2</b>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./results/removeshadow-3-before.png" alt="Remove Shadow 3 Before" width="100%">
      <br>
      <b>Before 3</b>
    </td>
    <td width="50%" align="center">
      <img src="./results/removeshadow-3-after.png" alt="Remove Shadow 3 After" width="100%">
      <br>
      <b>After 3</b>
    </td>
  </tr>
</table>

## Project Structure

```text
Lab06/
+-- app/
|   +-- build.gradle
|   +-- src/main/
|       +-- AndroidManifest.xml
|       +-- assets/
|       |   +-- haarcascade_frontalface_default.xml
|       +-- java/com/example/lab06opencv/
|       |   +-- MainActivity.java
|       +-- res/values/
+-- results/
|   +-- face-detection-1.png
|   +-- face-detection-2.png
|   +-- face-detection-brazil.png
|   +-- face-detection-portugal.png
|   +-- removeshadow-1-before.png
|   +-- removeshadow-1-after.png
|   +-- removeshadow-2-before.png
|   +-- removeshadow-2-after.png
|   +-- removeshadow-3-before.png
|   +-- removeshadow-3-after.png
+-- build.gradle
+-- gradle.properties
+-- settings.gradle
+-- README.md
```

## Build APK

Run from PowerShell:

```powershell
$env:JAVA_HOME='D:\UIT_LEARNING_MATERIAL\IT software\AndroidStudio\AdroidStudioInstall\jbr'
.\gradlew.bat assembleDebug
```

The generated APK is located at:

```text
app/build/outputs/apk/debug/app-debug.apk
```

## How To Use

1. Open the project in Android Studio.
2. Build and install the app on an Android device.
3. Tap `Import Image` to select an image.
4. Tap `Detect Faces` to run face detection.
5. Tap `Remove Shadow` to remove shadows from a document image.
6. Tap `Reset` to restore the original imported image.

## Notes

- The app intentionally uses imported images instead of live camera frames so both lab features can be tested quickly.
- Face detection works best with clear, front-facing faces.
- Shadow removal works best on document/book photos where the page is visible and the shadow changes gradually across the image.
