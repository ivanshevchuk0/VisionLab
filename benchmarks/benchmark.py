from time import perf_counter

import numpy as np
import cv2 as cv
import json
from pathlib import Path

from visionlab.segmentation import detect_color, refine_mask, filter_components
from visionlab.compositing import apply_cloak


def generate_input(width, height):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    background = np.zeros_like(frame)

    cv.rectangle(
        frame,
        (width // 4, height // 4),
        (3 * width // 4 - 1, 3 * height // 4 - 1),
        (0, 0, 255),
        -1,
    )  # filled

    return frame, background


def process_frame(frame, background):
    mask = detect_color(frame, 12, 165, 130, 30)
    result = apply_cloak(frame, background, mask)
    return result


def benchmark(width, height, iterations=300, warmup=30):
    frame, background = generate_input(width, height)

    # Warm-up
    for _ in range(warmup):
        process_frame(frame, background)

    latencies = []

    # Benchmark
    for _ in range(iterations):
        start = perf_counter()

        process_frame(frame, background)

        end = perf_counter()

        latency = (end - start) * 1000
        latencies.append(latency)

    return latencies


def statistics(latencies):
    mean = np.mean(latencies)
    median = np.median(latencies)
    p95 = np.percentile(
        latencies, 95
    )  # estimates the latency threshold below which approximately 95% of observations fall
    maximum = np.max(latencies)
    throughput = 1000 / mean  # fps
    return mean, median, p95, maximum, throughput


def main():
    resolutions = [(640, 480), (1280, 720), (1920, 1080)]

    results = {}

    for width, height in resolutions:
        latencies = benchmark(width, height)

        mean, median, p95, maximum, throughput = statistics(latencies)

        resolution = f"{width}x{height}"
        results[resolution] = {
            "width": width,
            "height": height,
            "latencies_ms": latencies,
            "mean_ms": float(mean),
            "median_ms": median,
            "p95_ms": p95,
            "max_ms": maximum,
            "throughput_fps": throughput
        }
        print("=" * 45)
        print(f"Resolution:       {width}x{height}")
        print(f"Mean latency:     {mean:.2f} ms")
        print(f"Median latency:   {median:.2f} ms")
        print(f"P95 latency:      {p95:.2f} ms")
        print(f"Maximum latency:  {maximum:.2f} ms")
        print(f"Throughput:       {throughput:.2f} FPS")
        print("=" * 45)
        print()

    output_path = Path(__file__).parent / "results.json"
    with output_path.open("w") as file:
        json.dump(results, file, indent=4)

if __name__ == "__main__":
    main()
