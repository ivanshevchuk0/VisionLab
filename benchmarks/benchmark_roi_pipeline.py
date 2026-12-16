import json
from pathlib import Path
from time import perf_counter_ns

import cv2 as cv
import numpy as np

from benchmarks.benchmark import (
    generate_input, statistics, environment
)
from visionlab.segmentation import DEFAULT_HSV, detect_color
from visionlab.compositing import apply_cloak, apply_cloak_roi


cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)

algorithms = {
    "baseline": apply_cloak,
    "roi": apply_cloak_roi
}

resolutions = [(640, 480), (1280, 720), (1920, 1080)]
results = []


def process_frame(frame, background, compositing):
    mask = detect_color(frame, *DEFAULT_HSV)
    return compositing(frame, background, mask)


for width, height in resolutions:
    frame, background = generate_input(width, height)

    assert np.array_equal(
        process_frame(frame, background, apply_cloak),
        process_frame(frame, background, apply_cloak_roi)
    )

    timings = {"baseline": [], "roi": []}

    for function in algorithms.values():
        for _ in range(10):
            process_frame(frame, background, function)

    for i in range(50):
        order = list(algorithms)

        if i % 2:
            order.reverse()

        for name in order:
            start = perf_counter_ns()

            process_frame(frame, background, algorithms[name])

            elapsed = (perf_counter_ns() - start) / 1_000_000
            timings[name].append(elapsed)

    baseline = statistics(timings["baseline"])
    roi = statistics(timings["roi"])

    speedup = baseline["mean_ms"] / roi["mean_ms"]

    print(
        f"{width}x{height} | "
        f"{baseline['mean_ms']:.2f} -> {roi['mean_ms']:.2f} ms | "
        f"{speedup:.2f}x speedup | "
        f"p95: {roi['p95_ms']:.2f} ms"
    )

    results.append({
        "width": width,
        "height": height,
        "baseline": baseline,
        "roi": roi,
        "speedup": speedup,
        "raw_timings": timings
    })


output = Path("benchmarks/results/roi_pipeline")
output.mkdir(parents=True, exist_ok=True)

report = {
    "environment": environment(),
    "method": {
        "iterations": 50,
        "warmup": 10,
        "hsv": DEFAULT_HSV
    },
    "results": results
}

(output / "comparison.json").write_text(
    json.dumps(report, indent=2)
)