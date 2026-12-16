# VisionLab benchmarks

The original full-frame benchmark contains 1,800 measurements. The ROI experiment adds 720 compositing measurements and 300 pipeline measurements. All three datasets contain timed calls, with warm-ups counted separately.

## What changed

Both compositors dilate the selected mask twice with a 3 × 3 kernel and blur it with a 5 × 5 Gaussian filter over the full frame. The ROI version finds the bounding box of the nonzero blurred mask, so the box includes the softened edges. It uses the same float32 alpha blend and uint8 conversion within that box and copies the original pixels elsewhere. An empty mask returns a frame copy. A full-frame box returns the blended array directly.

Before any warm-ups or timed calls, both ROI drivers use `np.array_equal` to compare the complete output arrays, including every pixel and color channel. The compositing driver checks all 12 resolution and coverage combinations. The pipeline driver checks all three resolutions after segmentation and compositing. [Unit tests](../tests/test_compositing.py) also compare the implementations on seeded uint8 inputs with empty, full, partial, edge-touching, and disconnected masks.

## Compositing only

The [compositing driver](benchmark_roi.py) generates seeded random uint8 frames and matching background images (NumPy seed 42). It supplies a centered binary rectangle at nominal 10%, 25%, 50%, or 100% frame coverage. Integer rounding makes the actual rectangle area approximate. Each resolution, coverage, and implementation gets five warm-up calls and 30 timed calls. The driver alternates which implementation runs first on each iteration. Three resolutions × four masks × two implementations × 30 calls gives **720 measurements**. Each timer covers mask dilation, blur, and the blend. The saved compositing files contain timing samples and summaries. The driver uses the OpenCV thread and OpenCL defaults and saves no environment metadata for this run.

Speedup is full-frame median latency divided by ROI median latency, calculated before rounding. All latencies are in milliseconds. [Raw samples](results/roi/samples.csv) · [Summary](results/roi/summary.csv)

| Resolution | Nominal coverage | Full-frame median | ROI median | Full-frame p95 | ROI p95 | Median speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 640 × 480 | 10% | 6.16 | 0.81 | 8.23 | 1.10 | 7.60× |
| 640 × 480 | 25% | 6.90 | 1.69 | 8.64 | 2.73 | 4.07× |
| 640 × 480 | 50% | 6.32 | 3.09 | 7.06 | 3.82 | 2.05× |
| 640 × 480 | 100% | 5.50 | 4.49 | 9.40 | 7.05 | 1.22× |
| 1280 × 720 | 10% | 12.67 | 1.87 | 18.81 | 2.41 | 6.77× |
| 1280 × 720 | 25% | 16.06 | 4.49 | 18.45 | 6.22 | 3.58× |
| 1280 × 720 | 50% | 12.03 | 7.90 | 17.77 | 10.64 | 1.52× |
| 1280 × 720 | 100% | 12.37 | 11.14 | 17.56 | 16.17 | 1.11× |
| 1920 × 1080 | 10% | 37.39 | 4.69 | 40.23 | 5.61 | **7.96×** |
| 1920 × 1080 | 25% | 35.64 | 9.69 | 39.62 | 12.24 | 3.68× |
| 1920 × 1080 | 50% | 26.12 | 17.46 | 39.17 | 23.70 | 1.50× |
| 1920 × 1080 | 100% | 26.50 | 24.01 | 40.81 | 36.06 | 1.10× |

![Median compositing latency of each implementation across four nominal mask coverages](results/roi/comparison.png)

The amount of blending work follows the bounding-box area after dilation and blur. A thin or disconnected mask can contain few foreground pixels and still span most of the image. Full-frame mask filtering and bounding-box detection still incur work, and a partial ROI also requires a frame copy. The centered solid rectangles show how speedup changes with coverage for compact masks. Live scenes can have different mask sizes and shapes.

## Segmentation through compositing

The [pipeline driver](benchmark_roi_pipeline.py) reuses the original synthetic scene with a centered red rectangle covering 25% of the frame and a smaller red distractor. Both implementations run the same default HSV segmentation, morphological filtering, and largest-component selection. The timer starts at segmentation and ends at the composited array. Input generation, webcam capture, and display sit outside that interval. Each implementation gets 10 warm-up calls and 50 timed calls per resolution, alternating order for each iteration. Three resolutions × two implementations × 50 calls gives **300 measurements**.

The saved report records an Intel Core i7-12700H on Ubuntu 24.04.3 with Python 3.12.3, OpenCV 5.1.0, NumPy 2.5.5, one OpenCV thread, and OpenCL disabled. Pipeline speedup uses the mean latency ratio. All latencies are in milliseconds. [Raw samples, summaries, and environment](results/roi_pipeline/comparison.json)

| Resolution | Full-frame mean | ROI mean | Full-frame p95 | ROI p95 | Mean speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 640 × 480 | 6.38 | 3.01 | 7.64 | 3.62 | 2.12× |
| 1280 × 720 | 18.90 | 9.92 | 25.08 | 12.61 | 1.91× |
| 1920 × 1080 | 36.97 | **19.84** | 42.35 | **21.65** | 1.86× |

![Full-frame and ROI pipeline mean and p95 processing latency at three resolutions](../assets/benchmarks/roi-pipeline.png)

At 1080p the mean fell by 46.33%. The reported processing throughput is `1000 / mean_ms` in frames per second. Webcam FPS also depends on the camera rate, capture and display overhead, and the preview loop.

## Original full-frame run

The [original driver](benchmark.py) uses the full-frame compositor at six resolutions from 320 × 240 through 2560 × 1440. Each of three rounds rotates the resolution order and runs 30 warm-up calls and 100 timed calls per resolution. The saved file contains **1,800 measurements** and records the same software and thread settings as the later pipeline comparison. Its 37.97 ms mean and 39.12 ms p95 at 1080p come from this separate run. [Original raw timings and environment](results.json) · [Latency plot](../assets/benchmarks/latency.png) · [Throughput plot](../assets/benchmarks/throughput.png) · [Scaling plot](../assets/benchmarks/scaling.png)

## Reproduce

Run from the repository root with Python 3.10 or later. Each driver writes to its output paths, so the commands run on a temporary copy and preserve the saved datasets.

```sh
python -m pip install '.[dev]'
python -m pytest -q

repro_dir="$(mktemp -d)"
cp -R benchmarks visionlab "$repro_dir/"
python_bin="$(python -c 'import sys; print(sys.executable)')"
(
    set -e
    cd "$repro_dir"
    export MPLBACKEND=Agg
    "$python_bin" -m benchmarks.benchmark
    "$python_bin" -m benchmarks.benchmark_roi
    "$python_bin" -m benchmarks.benchmark_roi_pipeline
    "$python_bin" -m benchmarks.plot_results
)
printf '%s\n' "$repro_dir"
```

The compositing driver generates its coverage plot from its own samples. The plotting module reads the two pipeline reports and writes the latency, throughput, scaling, and ROI comparison plots. Both ROI drivers check exact output equality on each input. The original driver checks the center, the top-left pixel, and the distractor against their expected colors. Timing values can vary with hardware, software versions, and system load.
