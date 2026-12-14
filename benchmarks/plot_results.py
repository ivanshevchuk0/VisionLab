import json
from pathlib import Path
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).parent

with (BASE_DIR / "results.json").open("r") as file:
    results = json.load(file)

resolutions = []
latencies = []
fps = []
pixels = []

for resolution, result in results.items():
    width, height = map(int, resolution.split("x"))
    latency = result["mean_ms"]

    resolutions.append(resolution)
    latencies.append(latency)
    fps.append(1000 / latency)
    pixels.append(width * height)


def save_graph(x, y, title, xlabel, ylabel, filename):
    plt.figure(figsize=(9, 5))
    plt.plot(x, y, marker="o", linewidth=2)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(BASE_DIR / filename, dpi=300)
    plt.close()


# 1. Processing latency
save_graph(
    resolutions,
    latencies,
    "Processing Latency vs Resolution",
    "Resolution",
    "Mean Latency (ms)",
    "latency.png",
)

# 2. Processing throughput
save_graph(
    resolutions,
    fps,
    "Processing Throughput vs Resolution",
    "Resolution",
    "Estimated FPS",
    "throughput.png",
)

# 3. Computational scaling
save_graph(
    pixels,
    latencies,
    "Processing Time vs Pixel Count",
    "Number of Pixels",
    "Mean Latency (ms)",
    "scaling.png",
)

print("All benchmark graphs generated successfully!")