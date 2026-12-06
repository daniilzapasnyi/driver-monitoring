# Driver Monitoring

A stationary webcam demonstration accompanying the ČVUT semester paper *Driver Fatigue and Drowsiness Monitoring Systems: Current Methods and Practical Demonstration*.

The program uses MediaPipe Face Landmarker and OpenCV to measure the eye aspect ratio (EAR) for both eyes. It displays the eye landmarks and monitoring status, detects prolonged closure, and reports a rolling EAR-based estimate of eye closure. The estimate uses a personal geometric reference. The demonstration is intended for stationary use and has no validation for detecting actual drowsiness.

## Install

1. Download or clone this repository. Open a terminal in the project directory.
2. With Python 3.12, create a virtual environment and install the dependencies.

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

   On macOS or Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`. The tested desktop setup was Windows with Python 3.12.
3. Download the [Face Landmarker model bundle](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) and save it alongside `main.py` as `face_landmarker.task`. See the [official MediaPipe documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker).

## Run and calibrate

```powershell
.\.venv\Scripts\python.exe main.py --model face_landmarker.task --camera 0
```

- Sit facing the webcam in even light with one face in view. Keep your eyes naturally open for at least 20 seconds, then press **C** in the camera window. The application also needs at least 30 valid samples.
- Close both eyes for about a second, then press **S** while they are still closed. The program needs at least five valid closed-eye samples. If the calibration fails, repeat the closed-eye reference.
- Reopen your eyes. While stationary, blink normally, close both eyes for about two seconds, and then move out of frame. Look for `COLLECTING DATA` or `NO CLOSURE ALERT`, then `PROLONGED CLOSURE`, then `TRACKING UNAVAILABLE`. The rolling estimate first becomes available after a full 60-second window with at least 80% valid coverage. Press **Q** to quit.
- If the camera fails to open, check camera permissions, close other camera apps, and try a different camera index.

Each camera run creates or replaces `monitor.csv` in the working directory. It contains timestamps, eye measurements, tracking coverage and status. The program displays frames locally and writes only numerical and status data.

## Test without a camera

```powershell
.\.venv\Scripts\python.exe main.py --test
```

The test mode also runs with plain Python before installing the webcam dependencies. It checks generated sequences for normal blinking, a sustained closure, repeated closures, tracking gaps and recovery. These checks cover software timing and state transitions. Results from a webcam depend on lighting, head angle, glasses and tracking quality. The application measures eye opening and has no gaze-direction output.
