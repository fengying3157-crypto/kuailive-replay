"""Render the two comparison panels from the recorded aggregate results."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.input.read_text(encoding="utf-8"))
    section = result["test"]
    models = ["popular", "hybrid", "latent_rerank"]
    names = ["Rolling popular", "Hybrid retrieval", "Hybrid + SVD"]
    palette = ["#718697", "#4a7c59", "#b7472a"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": "#233c31"})
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), facecolor="#f5f3ed")
    fig.subplots_adjust(left=0.075, right=0.98, top=0.73, bottom=0.16, wspace=0.23)
    fig.text(0.075, 0.905, "KuaiLive | Held-out replay", fontsize=24, fontweight="bold")
    fig.text(0.075, 0.831, f"{section['queries']:,} sampled queries · {result['window_minutes']} min popularity window")
    for ax in axes:
        ax.set_facecolor("#f5f3ed")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#9ba39b")
        ax.tick_params(length=0, colors="#46594e")
        ax.grid(axis="y", color="#d9dcd3", linewidth=0.8)
        ax.set_axisbelow(True)

    x = np.arange(len(models))
    recall = [100 * section["slices"]["eligible"]["models"][m]["recall@20"] for m in models]
    bars = axes[0].bar(x, recall, color=palette, width=0.55)
    axes[0].bar_label(bars, labels=[f"{v:.2f}%" for v in recall], padding=5)
    axes[0].set_ylim(0, max(recall) * 1.24)
    axes[0].set_xticks(x, names)
    axes[0].set_title("Recall@20", loc="left", pad=9, fontweight="bold")
    axes[0].set_ylabel("Queries hit (%)")

    counter = section["funnel_at_20"]["latent_rerank"]
    values = [counter["available_not_retrieved_in_top50"], counter["retrieved_21_to_50"], counter["hit_at_20"]]
    bars = axes[1].bar(x, values, color=["#b7472a", "#d99a32", "#4a7c59"], width=0.55)
    axes[1].bar_label(bars, labels=[f"{v:,}" for v in values], padding=5)
    axes[1].set_ylim(0, max(values) * 1.24)
    axes[1].set_xticks(x, ["Missed top 50", "Ranks 21–50", "Top 20"])
    axes[1].set_title("Ranks of the historical click", loc="left", pad=9, fontweight="bold")
    axes[1].set_ylabel("Queries")
    fig.text(0.075, 0.055, "Source: official KuaiLive v1, room.csv + click.csv. Historical click logged as a single target.",
             fontsize=9, color="#46594e")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
