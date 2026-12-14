# VisionLab

VisionLab is a webcam experiment that makes a red object appear transparent by replacing its pixels with a previously captured view of the room. I built it to see how far color thresholding and simple mask operations could go, where the effect breaks down, and how the processing cost changes with frame size.

## Old Demo

![Webcam result showing the doorway and shelving through the area held in front of the camera](assets/demo/webcam-result.jpg)

*Live result from a webcam run. The rectangle across the jacket shows the room captured before the target entered the scene.*

![Webcam still, raw HSV mask, refined mask and composited output in a two-by-two grid](assets/demo/pipeline.jpg)

*Offline replay of a separate webcam still with the default HSV settings. The last panel uses a flat gray background plate to make the blend and the missed parts of the shirt visible.*

## How it works

1. **Capture the background.** Compute the per-pixel, per-channel median of 60 webcam frames with the scene clear.
2. **Segment red pixels.** Convert BGR to HSV and combine the hue bands at both ends of OpenCV’s 0–179 scale. The default bands are 0–12 and 165–179, with minimum saturation and value of 130 and 30.
3. **Refine the mask.** A 3×3 opening removes speckles, then closing fills small gaps. Connected-component labeling keeps the largest foreground region.
4. **Composite.** Dilate the selected mask to cover the color fringe, then blur it to soften the boundary. Normalize it to α ∈ [0, 1] and blend the captured background and current frame as `α × background + (1 − α) × frame`.

[`main.py`](visionlab/main.py) owns the camera and preview loop. Capture, calibration, segmentation, compositing, and timing each live in a small module under [`visionlab/`](visionlab/). The image-processing functions work on arrays, so the benchmark and tests run without a camera or desktop session.

## Performance

![Mean and p95 processing latency by resolution, with a 33.3 ms reference line](assets/benchmarks/latency.png)

<details>
<summary>Throughput and pixel scaling plots</summary>

![Processing-only throughput by resolution on a log scale](assets/benchmarks/throughput.png)

![Mean and p95 processing time against megapixels per frame](assets/benchmarks/scaling.png)

</details>

| Resolution | Mean (ms) | Std. dev. (ms) | p95 (ms) | Processing FPS |
| --- | ---: | ---: | ---: | ---: |
| 320 × 240 | 1.16 | 0.30 | 1.54 | 864.1 |
| 640 × 480 | 4.63 | 1.15 | 6.54 | 216.0 |
| 960 × 540 | 7.78 | 1.08 | 9.48 | 128.6 |
| 1280 × 720 | 14.76 | 2.12 | 18.81 | 67.8 |
| 1920 × 1080 | 37.97 | 1.11 | 39.12 | 26.3 |
| 2560 × 1440 | 65.83 | 2.08 | 68.22 | 15.2 |

Measured on an Intel Core i7-12700H running Ubuntu 24.04.3 with Python 3.12.3, OpenCV 5.1.0, and NumPy 2.5.5. The benchmark uses one OpenCV thread with OpenCL disabled. It times segmentation through compositing on a repeated synthetic frame with a red rectangle and a smaller red distractor. Each resolution gets three rounds of 30 warm-up calls and 100 timed calls, with the resolution order rotated each round. The timer excludes input generation, initial background capture, and all webcam and display work. [Raw timings and environment](benchmarks/results.json)

Latency grew roughly with pixel count. From 720p to 1080p, the frame grew 2.25× and mean processing time grew 2.57×. A separate 1080p run with 30 warm-up frames and 100 timed frames averaged 12.78 ms for segmentation and 25.21 ms for compositing. The blend creates several full-frame floating-point arrays, making allocations and memory traffic worth measuring next.

The 720p p95 fits a 33.3 ms frame budget. At 1080p even the mean exceeds it. Processing FPS is the reciprocal of mean processing time. In a separate live check, a 640 × 480 webcam configured for 30 FPS sustained 29.89 preview-loop FPS over 110 frames after startup, including capture and display.

## Run locally

Use Python 3.10 or later and run from the repository root. The live preview needs a webcam and a graphical desktop.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m visionlab.main
```

Leave the scene clear at startup, then hold a red object in view. Use **Color Palette** to tune the hue bounds, saturation, and value while watching **Selected Mask**. Press `r` with the scene clear to recapture the background, or `q` to quit.

To run the tests and regenerate the measurements and plots:

```sh
python -m pip install '.[dev]'
python -m pytest -q
python -m benchmarks.benchmark
python -m benchmarks.plot_results
```

## Limitations and next experiments

The demo still shows gaps where the shirt falls outside the HSV ranges. Changes in lighting or white balance can shift those ranges, and a larger red object can take over the selected mask. The fixed background can also leave seams or stale objects when the camera or scene moves. Expanding the mask can also replace nearby pixels.

I’d like to label a short set of frames across different lighting conditions, then compare mask IoU and edge artifacts before and after refinement. On the performance side, I’d compare the current blend with reused buffers and time each version at the same resolutions.
