import json
import platform
from pathlib import Path
from time import perf_counter_ns

import cv2 as cv
import numpy as np

from visionlab.compositing import apply_cloak
from visionlab.segmentation import DEFAULT_HSV, detect_color

RESOLUTIONS = [
    (320, 240),
    (640, 480),
    (960, 540),
    (1280, 720),
    (1920, 1080),
    (2560, 1440),
]
ROUNDS = 3
ITERATIONS = 100
WARMUP = 30


def generate_input(width, height):
    frame = np.full((height, width, 3), (112, 90, 72), dtype=np.uint8)
    background = np.full_like(frame, (85, 105, 120))

    cv.rectangle(
        frame,
        (width // 4, height // 4),
        (3 * width // 4 - 1, 3 * height // 4 - 1),
        (0, 0, 255),
        -1,
    )
    cv.circle(frame, (width // 8, height // 8), height // 24, (20, 0, 210), -1)
    return frame, background


def process_frame(frame, background):
    mask = detect_color(frame, *DEFAULT_HSV)
    return apply_cloak(frame, background, mask)


def benchmark(frame, background):
    for _ in range(WARMUP):
        process_frame(frame, background)

    latencies = []
    for _ in range(ITERATIONS):
        start = perf_counter_ns()
        process_frame(frame, background)
        latencies.append((perf_counter_ns() - start) / 1_000_000)
    return latencies


def statistics(latencies):
    mean = float(np.mean(latencies))
    return {
        "mean_ms": mean,
        "median_ms": float(np.median(latencies)),
        "std_ms": float(np.std(latencies, ddof=1)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "max_ms": max(latencies),
        "throughput_fps": 1000 / mean,
    }


def environment():
    cpu = platform.processor() or platform.machine()
    os_name = platform.system()
    if platform.system() == "Linux":
        os_name = platform.freedesktop_os_release().get("PRETTY_NAME", os_name)
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.partition(":")[2].strip()
                    break
    return {
        "os": os_name,
        "kernel": platform.release(),
        "arch": platform.machine(),
        "cpu": cpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv.__version__,
        "opencv_threads": cv.getNumThreads(),
        "opencl": cv.ocl.useOpenCL(),
    }


def main():
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)

    results = {
        (width, height): {"width": width, "height": height, "rounds_ms": []}
        for width, height in RESOLUTIONS
    }
    for round_index in range(ROUNDS):
        order = RESOLUTIONS[round_index:] + RESOLUTIONS[:round_index]
        for width, height in order:
            frame, background = generate_input(width, height)
            sample = process_frame(frame, background)
            center = (height // 2, width // 2)
            assert np.array_equal(sample[center], background[center])
            assert np.array_equal(sample[0, 0], frame[0, 0])
            distractor = (height // 8, width // 8)
            assert np.array_equal(sample[distractor], frame[distractor])

            latencies = benchmark(frame, background)
            results[width, height]["rounds_ms"].append(latencies)

    for result in results.values():
        latencies = [sample for block in result["rounds_ms"] for sample in block]
        result.update(statistics(latencies))
        print(
            f"{result['width']}x{result['height']}  "
            f"{result['mean_ms']:6.2f} ms mean  "
            f"{result['p95_ms']:6.2f} ms p95  "
            f"{result['throughput_fps']:7.1f} processing FPS"
        )

    report = {
        "environment": environment(),
        "method": {
            "rounds": ROUNDS,
            "samples_per_round": ITERATIONS,
            "warmup_per_round": WARMUP,
            "hsv": DEFAULT_HSV,
        },
        "results": list(results.values()),
    }
    output_path = Path(__file__).with_name("results.json")
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
