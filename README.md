# PosePop — Real-Time Hand Gesture Recognition

A desktop computer vision application that recognizes custom, static hand poses from a webcam and displays an associated image or GIF. The pipeline combines **MediaPipe Tasks**, geometric landmark features, and distance-based template matching.

The desktop window is called **Gesture Meme Studio**. Images provide visual feedback for recognized poses; the core implementation focuses on landmark extraction, feature normalization, and custom gesture classification.

## Pipeline

```text
Webcam frame -> mirror + RGB conversion -> MediaPipe hand landmarks
            -> normalized shape + position features
            -> comparison with recorded pose samples
            -> threshold + ambiguity rejection + temporal confirmation
            -> associated image / GIF
```

## Features

- Detects 21 landmarks per hand, for up to two hands.
- Records custom poses with 18 landmark samples per image.
- Normalizes hand shape relative to the wrist and hand size.
- Incorporates hand position relative to a detected face, with a frame-position fallback.
- Rejects weak matches and close ties between saved poses.
- Requires five consecutive matching processed frames before triggering an image.
- Provides a dark Tkinter interface with live video, thumbnail selection, image/GIF preview, and deletion controls.
- Downloads the pretrained model on first use and initializes devices in a background thread.
- Stores the image library and landmark samples locally. The application does not save webcam video.

## Installation and usage

The application is intended for a local desktop with a webcam and Tkinter. Windows is the primary development target. Start with Python 3.11 or 3.12; dependencies are currently unpinned, so the repository does not provide a locked environment.

From the project folder, run these commands in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements_meme.txt
.\.venv\Scripts\python.exe gesture_meme.py
```

The first launch downloads `gesture_recognizer.task`. Keep the internet connection available until setup finishes. Once the model is present, recognition runs locally without an internet connection. VLC is not required.

1. Wait for **Ready** and the webcam preview.
2. Choose **Add meme & record pose**, select an image or GIF, and name the pose.
3. After the three-second countdown, hold the pose until 18 samples have been collected.
4. Move away from the pose, then repeat it to trigger its image.
5. Select a saved row to preview or delete that entry. Double-click a row to preview its image.

## Recognition method

### Landmark extraction

`HandDetector` uses `mp.tasks.vision.GestureRecognizer` in `VIDEO` mode with increasing millisecond timestamps. The application uses the returned `hand_landmarks`; it does **not** use the model's built-in gesture labels to classify custom poses.

An OpenCV Haar cascade provides a face bounding box as a positional reference. This is not face-landmark extraction or facial-expression recognition.

### Geometric features

For each hand, the implementation:

1. Converts normalized x/y landmarks into pixel coordinates, accounting for frame aspect ratio.
2. Subtracts the wrist position and divides by a hand-size estimate, producing 42 shape values.
3. Computes a palm center from landmarks 0, 5, 9, 13, and 17.
4. Stores the palm center relative to the frame, and relative to the face when a face is detected.

Hands are ordered by wrist x-coordinate before comparison. Current and saved poses must contain the same number of hands.

### Template matching

The distance combines shape root-mean-square error and positional Euclidean distance:

- With face-relative coordinates on both samples: `0.65 * shape_error + 0.35 * position_error`.
- Otherwise: `0.65 * shape_error + 1.4 * frame_position_error + 0.035`.

Distances are averaged across hands. Each saved pose is scored by averaging its three closest recorded samples. Lower scores indicate a closer match; scores are **distances, not confidence probabilities**.

The best pose is rejected if its score exceeds `0.34`, or if the gap to the second-best pose is below `0.045`. Accepted matches must persist for five processed frames before display. This is a custom template-based classifier; it does not train a Random Forest or a new neural network.

## Code structure

| File | Responsibility |
| --- | --- |
| `gesture_meme.py` | MediaPipe setup, landmark features, distance calculation, and pose selection. Application entry point. |
| `meme_gui.py` | Frame processing loop, sample recording, persistence, temporal confirmation, and image/GIF playback. |
| `meme_layout.py` | Widget layout, dark theme, thumbnails, and landmark drawing. |
| `meme_startup.py` | Model download, background initialization, retry handling, and resource cleanup. |
| `requirements_meme.txt` | Runtime dependencies. |
| `README_AR.txt` | Arabic usage and study notes. |

At runtime, `meme_library/poses.json` stores pose identifiers, names, image filenames, and samples (`shape`, `pos`, and `rel`). Imported images are copied into `meme_library/`. This local library is not distributed with the source; create your own entries after installation.

## Limitations and evaluation

- Recognizes static poses, not movement sequences or full sign language.
- Unusual rotations, occluded fingers, poor lighting, and changes in face visibility can reduce reliability.
- Left/right mirroring is not normalized. Crossing hands can change their comparison order.
- Similar saved poses may be rejected as ambiguous. Use visually distinct poses.
- Recording samples from one short hold does not establish generalization to other people or environments.
- Camera reading and inference run synchronously during the frame loop. A slow camera or model call can delay the interface.
- No benchmark accuracy, cross-user validation, or measured FPS is claimed. Scheduling a callback every 30 ms does not establish a 30 FPS processing rate.

For evaluation, record poses and then test them in separate trials. Measure correct recognitions, wrong triggers, no-match cases, time to trigger, and actual processed frames per second. Include unseen poses and vary lighting, distance, and participants. Keep enrollment samples separate from evaluation trials.

## Troubleshooting

- **Download failed:** check the connection and use **Retry startup**. Incomplete downloads are not used as the final model.
- **Cannot open webcam:** close other applications using the camera and check operating-system camera permissions. The application opens camera index `0`.
- **Pose does not trigger:** reproduce the recorded hand count, finger configuration, orientation, and position. Keep the face visible consistently and hold the pose briefly.
- **Preview/Delete disabled:** select an entry first. These controls are disabled during pose recording.

## Project scope

This is an educational prototype for real-time landmark detection and gesture recognition. The pretrained model is downloaded from the Google-hosted URL in `meme_startup.py`; custom pose features and matching are implemented in this repository. No pretrained model weights, third-party meme assets, or personal pose library are bundled.
