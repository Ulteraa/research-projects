#!/usr/bin/env python3
"""Generate the frozen ClaimLens held-out scorecard used in the README."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "heldout_scorecard.png"

CATEGORIES = [
    "Accuracy",
    "SUPPORT\nrecall",
    "CONTRADICT\nrecall",
    "NEUTRAL\nrecall",
    "S/C pair\nseparation",
    "Exact\ntriplets",
]
AGENT = np.array([59, 48, 58, 71, 65, 29])
BASELINE = np.array([57, 69, 56, 46, 60, 17])


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#344054",
            "xtick.color": "#475467",
            "ytick.color": "#475467",
        }
    )

    fig, ax = plt.subplots(figsize=(16, 9), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")

    x = np.arange(len(CATEGORIES))
    width = 0.34
    agent_bars = ax.bar(
        x - width / 2,
        AGENT,
        width,
        color="#365CF5",
        label="ClaimLens agent",
        zorder=3,
    )
    baseline_bars = ax.bar(
        x + width / 2,
        BASELINE,
        width,
        color="#98A2B3",
        label="Direct VLM baseline",
        zorder=3,
    )

    for bars in (agent_bars, baseline_bars):
        for bar in bars:
            value = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 1.4,
                f"{value}%",
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
                color="#101828",
            )

    ax.set_ylim(0, 82)
    ax.set_yticks(np.arange(0, 81, 20))
    ax.set_yticklabels([f"{v}%" for v in np.arange(0, 81, 20)])
    ax.set_xticks(x)
    ax.set_xticklabels(CATEGORIES)
    ax.grid(axis="y", color="#E4E7EC", linewidth=1.1, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#D0D5DD")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0, pad=12)

    fig.suptitle(
        "Held-out results show a capability tradeoff—not an overall win",
        x=0.07,
        y=0.95,
        ha="left",
        fontsize=25,
        color="#101828",
    )
    ax.set_title(
        "300 zero-shot MuSciClaims examples · 100 complete triplets · Qwen3-VL-8B-Instruct",
        loc="left",
        pad=32,
        fontsize=14,
        fontweight="normal",
        color="#667085",
    )

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.13),
        ncol=2,
        frameon=False,
        fontsize=13,
    )

    ax.text(
        0.0,
        -0.22,
        "Primary endpoint: accuracy Δ +2.0 percentage points; paired cluster-bootstrap 95% CI −6.3 to +10.0.",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        color="#344054",
    )
    ax.text(
        0.0,
        -0.28,
        "Accuracy was prespecified as primary. Recall, pair separation, and exact triplets are secondary diagnostics.",
        transform=ax.transAxes,
        fontsize=11,
        color="#667085",
    )

    plt.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.24)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
