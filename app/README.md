# app/: PC application

C++17 + OpenCV + Qt 6 program for the ERNEST 6 camera. Plan and tech stack, proposed to the
professor: [App_Plan.pdf](App_Plan.pdf) (source: `App_Plan.html`).

Phase 1 (now): the processing core and a viewer window, run on a recorded clip. No camera yet.

| Folder | What |
|---|---|
| `core/` | `thermal_core` library: BPR, Adaptive LMS, shutter NUC, AGC, enhancement, colour, zoom, reticle. No UI code, so it can also run on a Jetson later. |
| `gui/main.cpp` | `thermal_viewer`: Qt 6 window. Plays a folder of raw frames through the core, with the controls from the plan's wireframe. |
| `tools/bench.cpp` | `thermal_bench`: runs the core on a clip and prints the time of each step. |
| `tools/compare_python.py` | Checks the C++ output against the Python reference (`software/bench_bpr.py`, `reference/NUC/algorithms/lmsSBNUC.py`). |

## Build (Windows)

Needs Visual Studio 2022 (C++), CMake 3.20+, OpenCV 4.x (we use the official 4.14.0 build at
`D:\Tools\opencv`) and, for the window, Qt 6 (6.8.3 MSVC 2022 at `D:\Tools\Qt`). Without Qt only the
core and benchmark are built.

```
cmake -S app -B app/build -G "Visual Studio 17 2022" -A x64 -DOpenCV_DIR=D:/Tools/opencv/build -DCMAKE_PREFIX_PATH=D:/Tools/Qt/6.8.3/msvc2022_64
cmake --build app/build --config Release
```

Copy the DLLs next to the viewer once:

```
D:/Tools/Qt/6.8.3/msvc2022_64/bin/windeployqt.exe --release --no-translations app/build/Release/thermal_viewer.exe
cp D:/Tools/opencv/build/x64/vc16/bin/opencv_world4140.dll app/build/Release/
```

## Viewer

```
app/build/Release/thermal_viewer.exe data/davis_seq2_camB
```

![Viewer, raw vs corrected, Inferno, 2x zoom](plan_img/viewer_first_run.jpg)

- Toolbar: open folder, play/pause, step, restart, snapshot (saves view, raw and corrected PNGs).
  Shutter NUC is greyed out until the camera is connected.
- Right panel: BPR, NUC (none / Adaptive LMS), raw | corrected compare, polarity, 7 colour maps, zoom
  1/2/4× (click the image to move the centre), brightness, contrast, histogram equalization (global /
  CLAHE), edge enhancement, reticle, boresight offset, text, frame/time/FPS overlay, grid, playback speed.
- Status bar: time of each step for the current frame. Log below the video.
- Not yet: object detection, recording to video, the live camera.
- Playback reached about 22 fps of the 30 asked, because each PNG is read from disk on the UI thread
  (processing itself is ~9-11 ms). This goes away when frames come from the camera.

## Benchmark

OpenCV's DLL folder must be on PATH (`D:\Tools\opencv\build\x64\vc16\bin`).

```
app/build/Release/thermal_bench.exe data/davis_seq2_camB 121 app/build/out
python app/tools/compare_python.py data/davis_seq2_camB app/build/out
```

## Results (5 Dec 2026, laptop, 16 threads, 640×480, average of frames 10-120)

| Setting | BPR | NUC | rest | Total |
|---|---|---|---|---|
| BPR + Adaptive LMS + AGC, grey | 0.9-1.0 ms | 8.6-9.9 ms | ~1 ms | **10.6-11.9 ms** |
| Same + CLAHE, edge, Inferno, 2× zoom, grid, text | 1.1-1.4 ms | 10.0-10.6 ms | ~3 ms | **13.7-15.0 ms** |
| BPR + AGC only (no NUC) | 1.0-1.3 ms | - | ~1 ms | **2.1-2.4 ms** |

- All three runs fit in 16.7 ms (60 fps). Python took 44-50 ms for the LMS step alone.
- One run while the laptop was busy reached 32 ms with everything on, so timing depends on load.
- C++ matches Python: same 16,214 bad pixels at 10σ, and frame 100 after BPR + LMS differs by at most
  0.001 raw counts.
- The clip is the BU-TIV DAVIS camera (640×512, cropped to 480 rows), not the ERNEST 6.
