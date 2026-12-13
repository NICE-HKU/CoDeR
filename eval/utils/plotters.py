from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PRIMARY_K = 5
TARGET_CATEGORIES = ("negation", "exclusion", "numeric", "antonym")


def method_display_name(method_name: str) -> str:
    display_names = {
        "BM25": "BM25",
        "BGE": "BGE",
        "Contriever": "CT",
        "BGE-TrainTriplets": "BT",
        "BGE-RetrievalTriplets": "BR",
        "BGE-AntsyncTriplets": "BA",
        "BGE-ExclusionTriplets": "BE",
        "CoDeR": "C",
        "CoDeR_v1": "C1",
        "CoDeR_v2": "C2",
        "CoDeR_v3": "C3",
        "CoDeR_v4": "C4",
        "NS-IR": "NS",
        "HyDE": "HyDE",
    }
    return display_names.get(method_name, method_name)


def plot_violation_rate_curves(summary: dict, out_path: Path) -> None:
    ks = sorted(
        int(metric.split("@", 1)[1])
        for metric in next(iter(summary.values()))["overall"]
        if metric.startswith("v@")
    )
    styles = {
        "BM25": {"color": "#333333", "linestyle": "--", "marker": "o"},
        "BGE": {"color": "#1f77b4", "linestyle": "-", "marker": "s"},
        "BGE-RetrievalTriplets": {"color": "#17becf", "linestyle": "-", "marker": "h"},
        "BGE-TrainTriplets": {"color": "#bcbd22", "linestyle": "-", "marker": "*"},
        "BGE-AntsyncTriplets": {"color": "#7f7fdd", "linestyle": "-", "marker": "o"},
        "BGE-ExclusionTriplets": {"color": "#8dd3c7", "linestyle": "-", "marker": "p"},
        "Contriever": {"color": "#ff7f0e", "linestyle": "-", "marker": "^"},
        "CoDeR": {"color": "#d62728", "linestyle": "-", "marker": "X"},
        "CoDeR_v1": {"color": "#e15759", "linestyle": "-", "marker": "X"},
        "CoDeR_v2": {"color": "#ff9d9a", "linestyle": "-", "marker": "X"},
        "CoDeR_v3": {"color": "#6a3d9a", "linestyle": "-", "marker": "X"},
        "CoDeR_v4": {"color": "#66c2a5", "linestyle": "-", "marker": "X"},
        "NS-IR": {"color": "#8c564b", "linestyle": "-", "marker": "v"},
        "HyDE": {"color": "#2ca02c", "linestyle": "-", "marker": "D"},
    }

    plt.figure(figsize=(7.8, 4.8))
    for method_name, report in summary.items():
        y = [report["overall"][f"v@{k}"] for k in ks]
        style = styles.get(method_name, {})
        plt.plot(ks, y, label=method_display_name(method_name), linewidth=2, markersize=7, **style)

    plt.xlabel("k")
    plt.ylabel("Violation@k")
    plt.title("Constraint-Violating Evidence Exposure Probability in Top-k")
    plt.xticks(ks)
    plt.ylim(bottom=0.0)
    plt.grid(alpha=0.25, linestyle=":")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_first_violating_rank_boxplot(summary: dict, out_path: Path) -> None:
    labels = list(summary.keys())
    display_labels = [method_display_name(label) for label in labels]
    values = [summary[label]["first_violating_rank"]["values"] for label in labels]
    palette = {
        "BM25": "#bbbbbb",
        "BGE": "#9ecae1",
        "BGE-RetrievalTriplets": "#9edae5",
        "BGE-TrainTriplets": "#dbdb8d",
        "BGE-AntsyncTriplets": "#c7b9ff",
        "BGE-ExclusionTriplets": "#bfe7df",
        "Contriever": "#fdae6b",
        "CoDeR": "#ff9896",
        "CoDeR_v1": "#ffb6b9",
        "CoDeR_v2": "#ffd1d1",
        "CoDeR_v3": "#d4b9da",
        "CoDeR_v4": "#ccebc5",
        "NS-IR": "#c49c94",
        "HyDE": "#98df8a",
    }

    plt.figure(figsize=(10.8, 4.8))
    box = plt.boxplot(values, patch_artist=True, tick_labels=display_labels, showfliers=False)
    for patch, label in zip(box["boxes"], labels):
        patch.set_facecolor(palette.get(label, "#cccccc"))
        patch.set_alpha(0.9)
    for median_line in box["medians"]:
        median_line.set_color("#d62728")
        median_line.set_linewidth(2)

    max_k = next(iter(summary.values()))["first_violating_rank"]["max_k"]
    plt.axhline(max_k + 1, color="#666666", linestyle=":", linewidth=1)
    plt.ylabel("First Violating Rank")
    plt.title("Constraint-Violating Evidence Often Appears Early")
    plt.ylim(0.8, max_k + 1.5)
    plt.grid(axis="y", alpha=0.25, linestyle=":")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_category_violation_bars(summary: dict, out_path: Path) -> None:
    methods = list(summary.keys())
    categories = list(TARGET_CATEGORIES)
    x = np.arange(len(categories))
    width = min(0.18, 0.75 / max(1, len(methods)))
    colors = {
        "BM25": "#7f7f7f",
        "BGE": "#1f77b4",
        "BGE-RetrievalTriplets": "#17becf",
        "BGE-TrainTriplets": "#bcbd22",
        "BGE-AntsyncTriplets": "#7f7fdd",
        "BGE-ExclusionTriplets": "#8dd3c7",
        "Contriever": "#ff7f0e",
        "CoDeR": "#d62728",
        "CoDeR_v1": "#e15759",
        "CoDeR_v2": "#ff9d9a",
        "CoDeR_v3": "#6a3d9a",
        "CoDeR_v4": "#66c2a5",
        "NS-IR": "#8c564b",
        "HyDE": "#2ca02c",
    }

    plt.figure(figsize=(8.0, 4.8))
    for idx, method_name in enumerate(methods):
        heights = [summary[method_name]["by_category"][cat][f"v@{PRIMARY_K}"] for cat in categories]
        offset = (idx - (len(methods) - 1) / 2) * width
        plt.bar(x + offset, heights, width=width, label=method_display_name(method_name), color=colors.get(method_name))

    plt.xticks(x, [cat.capitalize() for cat in categories])
    plt.ylabel("Violation@5")
    plt.title("Violation Probability Persists Across Constraint Types")
    plt.ylim(bottom=0.0)
    plt.grid(axis="y", alpha=0.25, linestyle=":")
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
