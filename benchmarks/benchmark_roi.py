import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from visionlab.compositing import apply_cloak, apply_cloak_roi


output_dir = Path("benchmarks/results/roi")
output_dir.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

resolutions = [(640, 480), (1280, 720), (1920, 1080)]
coverages = [0.10, 0.25, 0.50, 1.00]

algorithms = {
    "baseline": apply_cloak,
    "roi": apply_cloak_roi,
}

results = []
iterations = 30
warmup = 5

for width, height in resolutions:
    shape = (height, width, 3)

    frame = rng.integers(0, 256, shape, dtype=np.uint8)
    background = rng.integers(0, 256, shape, dtype=np.uint8)

    for coverage in coverages:
        mask = np.zeros((height, width), dtype=np.uint8)

        h = int(height * np.sqrt(coverage))
        w = int(width * np.sqrt(coverage))

        y = (height - h) // 2
        x = (width - w) // 2

        mask[y:y + h, x:x + w] = 255

        # Exact correctness comparison.
        assert np.array_equal(
            apply_cloak(frame, background, mask),
            apply_cloak_roi(frame, background, mask)
        )

        for function in algorithms.values():
            for _ in range(warmup):
                function(frame, background, mask)

        for i in range(iterations):
            order = list(algorithms)

            if i % 2:
                order.reverse()

            for name in order:
                start = perf_counter()
                algorithms[name](frame, background, mask)
                elapsed = (perf_counter() - start) * 1000

                results.append([
                    width, height, coverage, i, name, elapsed
                ])

        print(f"Completed {width}x{height}, coverage={coverage:.0%}")


with open(output_dir / "samples.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "width", "height", "coverage", "iteration",
        "algorithm", "latency_ms"
    ])
    writer.writerows(results)


groups = defaultdict(list)

for width, height, coverage, _, name, latency in results:
    groups[width, height, coverage, name].append(latency)


summary = {}

for key, values in groups.items():
    summary[key] = (
        np.median(values),
        np.percentile(values, 95)
    )


with open(output_dir / "summary.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "width", "height", "coverage", "algorithm",
        "median_ms", "p95_ms"
    ])

    for key, values in sorted(summary.items()):
        writer.writerow([*key, *values])


for width, height in resolutions:
    for coverage in coverages:
        baseline = summary[width, height, coverage, "baseline"][0]
        roi = summary[width, height, coverage, "roi"][0]

        print(
            f"{width}x{height} | {coverage:.0%} coverage | "
            f"{baseline:.2f} -> {roi:.2f} ms | "
            f"{baseline / roi:.2f}x speedup"
        )


fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, (width, height) in zip(axes, resolutions):
    for name in algorithms:
        values = [
            summary[width, height, c, name][0]
            for c in coverages
        ]

        ax.plot(
            [c * 100 for c in coverages],
            values, marker="o", label=name
        )

    ax.set_title(f"{width}x{height}")
    ax.set_xlabel("Nominal mask coverage (%)")
    ax.set_ylabel("Median compositing latency (ms)")
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()
fig.savefig(output_dir / "comparison.png", dpi=200)