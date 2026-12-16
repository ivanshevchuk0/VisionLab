import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

RESULTS = Path(__file__).with_name("results.json")
OUTPUT = Path(__file__).resolve().parents[1] / "assets" / "benchmarks"
MEAN = "#126579"
P95 = "#bc5429"
GUIDE = "#667386"


def make_plot(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", pad=14)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#e2e8ef")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#aebac7")
    return fig, ax


def save_plot(fig, filename):
    fig.savefig(OUTPUT / filename, dpi=180, facecolor="white")
    plt.close(fig)


def plot_roi_pipeline():
    path = RESULTS.parent / "results" / "roi_pipeline" / "comparison.json"
    results = json.loads(path.read_text(encoding="utf-8"))["results"]
    resolutions = [f"{row['width']}×{row['height']}" for row in results]
    positions = range(len(resolutions))

    fig, ax = make_plot("ROI pipeline comparison", "Frame size", "Processing latency (ms)")
    for algorithm, label, color in (
        ("baseline", "Full-frame", MEAN),
        ("roi", "ROI", P95),
    ):
        for metric, marker, style in (("mean", "o", "-"), ("p95", "D", "--")):
            ax.plot(
                positions,
                [row[algorithm][f"{metric}_ms"] for row in results],
                color=color,
                marker=marker,
                linestyle=style,
                label=f"{label} {metric}",
            )
    ax.set_xticks(positions, resolutions)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False, ncol=2)
    save_plot(fig, "roi-pipeline.png")


def main():
    report = json.loads(RESULTS.read_text(encoding="utf-8"))
    results = sorted(report["results"], key=lambda row: row["width"] * row["height"])
    resolutions = [f"{row['width']}×{row['height']}" for row in results]
    positions = range(len(resolutions))
    megapixels = [row["width"] * row["height"] / 1_000_000 for row in results]
    mean = [row["mean_ms"] for row in results]
    p95 = [row["p95_ms"] for row in results]
    throughput = [row["throughput_fps"] for row in results]

    OUTPUT.mkdir(parents=True, exist_ok=True)

    fig, ax = make_plot("Processing latency by resolution", "Frame size", "Latency (ms)")
    ax.plot(positions, mean, marker="o", color=MEAN, label="Mean")
    ax.plot(positions, p95, marker="D", color=P95, linestyle="--", label="p95")
    ax.axhline(1000 / 30, color=GUIDE, linestyle=":", label="30 FPS frame budget")
    ax.set_xticks(positions, resolutions)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", frameon=False)
    save_plot(fig, "latency.png")

    fig, ax = make_plot(
        "Processing throughput by resolution", "Frame size", "Processing FPS (log scale)"
    )
    ax.plot(positions, throughput, marker="o", color=MEAN, label="1 / mean processing time")
    ax.axhline(30, color=GUIDE, linestyle=":", label="30 FPS reference")
    ax.set_xticks(positions, resolutions)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 3)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.legend(loc="upper right", frameon=False)
    save_plot(fig, "throughput.png")

    fig, ax = make_plot("Processing time by pixel count", "Megapixels per frame", "Latency (ms)")
    ax.plot(megapixels, mean, marker="o", color=MEAN, label="Mean")
    ax.plot(megapixels, p95, marker="D", color=P95, linestyle="--", label="p95")
    ax.set(xlim=(0, max(megapixels) * 1.05), ylim=(0, None))
    ax.legend(loc="upper left", frameon=False)
    save_plot(fig, "scaling.png")

    plot_roi_pipeline()


if __name__ == "__main__":
    main()
