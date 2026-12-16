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

[`main.py`](visionlab/main.py) owns the camera and preview loop. It uses region-of-interest (ROI) compositing, which blends only within the bounding box of the dilated and blurred mask. Capture, calibration, segmentation, compositing, and timing each live in a small module under [`visionlab/`](visionlab/). The image-processing functions work on arrays, so the benchmark and tests run without a camera or desktop session.

## Performance

### ROI compositing experiment

The maximum median compositing speedup was **7.96×** at 1920 × 1080 with a nominal 10% mask (37.39 to 4.69 ms). The isolated blend benchmark collected **720 measurements** across three resolutions, four mask coverages, and two implementations. The gain depends on the area of the bounding box after mask expansion and blur. At full-frame coverage, the measured speedup was 1.10–1.22×.

![Median full-frame and ROI compositing latency by nominal mask coverage at three resolutions](benchmarks/results/roi/comparison.png)

A separate **300-measurement** pipeline comparison timed segmentation through compositing on a synthetic scene at the same three resolutions. At 1080p, ROI cut mean processing latency from **36.97 to 19.84 ms** (46.33%), and p95 fell from **42.35 to 21.65 ms**. Both benchmark drivers used `np.array_equal` to check every output pixel and color channel before timing each case. Unit tests also cover empty, full, partial, edge-touching, and disconnected masks.

![Full-frame and ROI pipeline mean and p95 processing latency at three resolutions](assets/benchmarks/roi-pipeline.png)

The pipeline timer covers in-memory processing. Processing throughput is the reciprocal of mean processing time. Webcam FPS also depends on capture, display, and the camera's frame rate. [Methodology, raw data, and reproduction commands](benchmarks/README.md)

### Original full-frame baseline

![Mean and p95 processing latency by resolution, with a 33.3 ms reference line](assets/benchmarks/latency.png)

![Processing-only throughput by resolution on a log scale](assets/benchmarks/throughput.png)

![Mean and p95 processing time against megapixels per frame](assets/benchmarks/scaling.png)

| Resolution | Mean (ms) | Std. dev. (ms) | p95 (ms) | Processing frames/s |
| --- | ---: | ---: | ---: | ---: |
| 320 × 240 | 1.16 | 0.30 | 1.54 | 864.1 |
| 640 × 480 | 4.63 | 1.15 | 6.54 | 216.0 |
| 960 × 540 | 7.78 | 1.08 | 9.48 | 128.6 |
| 1280 × 720 | 14.76 | 2.12 | 18.81 | 67.8 |
| 1920 × 1080 | 37.97 | 1.11 | 39.12 | 26.3 |
| 2560 × 1440 | 65.83 | 2.08 | 68.22 | 15.2 |

The original run contains **1,800 measurements** from six resolutions with full-frame compositing. Its 37.97 ms mean at 1080p comes from three rounds of 100 timed calls per resolution. The 36.97 ms mean above is the full-frame result from the later paired comparison. [Original raw timings and environment](benchmarks/results.json)

## Run locally

Use Python 3.10 or later and run from the repository root. The live preview needs a webcam and a graphical desktop.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m visionlab.main
```

Leave the scene clear at startup, then hold a red object in view. Use **Color Palette** to tune the hue bounds, saturation, and value while watching **Selected Mask**. Press `r` with the scene clear to recapture the background, or `q` to quit.

To run the tests, install the development dependencies and invoke pytest.

```sh
python -m pip install '.[dev]'
python -m pytest -q
```

The [benchmark guide](benchmarks/README.md#reproduce) shows how to rerun all three experiments and generate their plots in a separate directory.

## Limitations and next experiments

The demo still shows gaps where the shirt falls outside the HSV ranges. Changes in lighting or white balance can shift those ranges, and a larger red object can take over the selected mask. The fixed background can also leave seams or stale objects when the camera or scene moves. Expanding the mask can also replace nearby pixels.

I’d like to label a short set of frames across different lighting conditions, then compare mask IoU, edge artifacts, and ROI size before and after refinement.
