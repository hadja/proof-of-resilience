"""
plot_results.py
===============
Generates all figures from the simulation results JSON file.

Produces:
  fig1_latency_comparison.png   — Latency comparison (Table I)
  fig2_sensitivity_p.png        — Sensitivity to link availability p (Table II)
  fig3_sensitivity_n.png        — Sensitivity to network size (Table III)
  fig4_sensitivity_committee.png — Sensitivity to committee size |C(T)|
  fig5_ratio_latency.png        — PR/PBFT latency ratio vs μ

Usage:
    python -m src.plot_results --input results/simulation_results.json
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ── Style ─────────────────────────────────────────────────────────────────────
COLORS = {
    "PR":         "#1a6b3c",   # dark green
    "PBFT":       "#c0392b",   # red
    "Tendermint": "#2980b9",   # blue
    "PoA":        "#e67e22",   # orange
}
HATCHES = {"PR": "", "PBFT": "///", "Tendermint": "...", "PoA": "xxx"}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})


def fig1_latency_comparison(data: dict, out_dir: Path):
    """Bar chart: median consensus latency and success rate (Table I)."""
    protocols = ["PR", "PBFT", "Tendermint", "PoA"]
    results = data["table1"]["results"]

    latencies = [results[p]["latency_median_ms"] for p in protocols]
    lat_lo = [results[p]["latency_ci_lo_ms"] for p in protocols]
    lat_hi = [results[p]["latency_ci_hi_ms"] for p in protocols]
    success = [results[p]["success_rate_median_pct"] for p in protocols]

    yerr = [
        [l - lo for l, lo in zip(latencies, lat_lo)],
        [hi - l for l, hi in zip(latencies, lat_hi)],
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Left: latency
    bars = ax1.bar(protocols, latencies,
                   color=[COLORS[p] for p in protocols],
                   yerr=yerr, capsize=5, edgecolor="black", linewidth=0.7)
    ax1.set_ylabel("Median Consensus Latency (ms)")
    ax1.set_title("(a) Consensus Latency")
    for bar, val in zip(bars, latencies):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                 f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    # Right: success rate
    bars2 = ax2.bar(protocols, success,
                    color=[COLORS[p] for p in protocols],
                    edgecolor="black", linewidth=0.7)
    ax2.set_ylabel("Transaction Success Rate (%)")
    ax2.set_ylim(0, 110)
    ax2.axhline(y=66.7, color="gray", linestyle="--", linewidth=0.8, label="⅔ threshold")
    ax2.set_title("(b) Success Rate under 70% Node Failure")
    for bar, val in zip(bars2, success):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.5,
                 f"{val:.0f}%", ha="center", va="bottom", fontsize=9)
    ax2.legend()

    fig.suptitle("Figure 1 — Protocol Comparison under Reference African Network Conditions\n"
                 "(p=0.65, n=50, μ=800ms, 70% node availability)",
                 fontsize=10, y=1.01)
    plt.tight_layout()
    fig.savefig(out_dir / "fig1_latency_comparison.png", bbox_inches="tight")
    plt.close()
    print(f"  → fig1_latency_comparison.png")


def fig2_sensitivity_p(data: dict, out_dir: Path):
    """Line chart: sensitivity to link availability p (Table II)."""
    rows = data["table2"]["results"]
    p_vals = [r["p"] for r in rows]
    protocols = ["PR", "PBFT", "Tendermint", "PoA"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    for proto in protocols:
        success = [r[proto]["success_pct"] for r in rows]
        latencies = [r[proto]["latency_ms"] for r in rows]
        ax1.plot(p_vals, success, marker="o", label=proto,
                 color=COLORS[proto], linewidth=2)
        ax2.plot(p_vals, latencies, marker="o", label=proto,
                 color=COLORS[proto], linewidth=2)

    ax1.set_xlabel("Link Availability Probability p")
    ax1.set_ylabel("Transaction Success Rate (%)")
    ax1.set_title("(a) Success Rate vs. p")
    ax1.axvline(x=0.65, color="gray", linestyle="--", linewidth=0.8, label="Reference p")
    ax1.legend()
    ax1.invert_xaxis()

    ax2.set_xlabel("Link Availability Probability p")
    ax2.set_ylabel("Median Consensus Latency (ms)")
    ax2.set_title("(b) Latency vs. p")
    ax2.axvline(x=0.65, color="gray", linestyle="--", linewidth=0.8, label="Reference p")
    ax2.legend()
    ax2.invert_xaxis()

    fig.suptitle("Figure 2 — Sensitivity to Link Availability Probability p", fontsize=10)
    plt.tight_layout()
    fig.savefig(out_dir / "fig2_sensitivity_p.png", bbox_inches="tight")
    plt.close()
    print(f"  → fig2_sensitivity_p.png")


def fig3_sensitivity_n(data: dict, out_dir: Path):
    """Line chart: sensitivity to network size (Table III)."""
    rows = data["table3"]["results"]
    n_vals = [r["n_full_nodes"] for r in rows]
    protocols = ["PR", "PBFT", "Tendermint"]

    fig, ax = plt.subplots(figsize=(7, 4))
    for proto in protocols:
        latencies = [r[proto]["latency_ms"] for r in rows]
        ax.plot(n_vals, latencies, marker="o", label=proto,
                color=COLORS[proto], linewidth=2)

    ax.set_xlabel("Number of Full Nodes")
    ax.set_ylabel("Median Consensus Latency (ms)")
    ax.set_title("Figure 3 — Sensitivity to Network Size\n(p=0.65, μ=800ms)")
    ax.axvline(x=50, color="gray", linestyle="--", linewidth=0.8, label="Reference n=50")
    ax.legend()
    ax.set_xticks(n_vals)

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_sensitivity_n.png", bbox_inches="tight")
    plt.close()
    print(f"  → fig3_sensitivity_n.png")


def fig4_sensitivity_committee(data: dict, out_dir: Path):
    """Dual-axis: PR latency and success rate vs |C(T)|."""
    rows = data["sensitivity_committee"]["results"]
    sizes = [r["committee_size"] for r in rows]
    latencies = [r["latency_ms"] for r in rows]
    success = [r["success_pct"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()

    ax1.plot(sizes, latencies, marker="o", color=COLORS["PR"],
             linewidth=2, label="Latency (ms)")
    ax2.plot(sizes, success, marker="s", color="#8e44ad",
             linewidth=2, linestyle="--", label="Success rate (%)")

    ax1.set_xlabel("Committee Size |C(T)|")
    ax1.set_ylabel("Median Consensus Latency (ms)", color=COLORS["PR"])
    ax2.set_ylabel("Transaction Success Rate (%)", color="#8e44ad")
    ax1.set_title("Figure 4 — Sensitivity to Committee Size |C(T)|\n"
                  "(PR protocol only, p=0.65, n=50)")

    # Highlight optimal range
    ax1.axvspan(5, 8, alpha=0.08, color="green", label="Optimal range [5,8]")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.set_xticks(sizes)

    plt.tight_layout()
    fig.savefig(out_dir / "fig4_sensitivity_committee.png", bbox_inches="tight")
    plt.close()
    print(f"  → fig4_sensitivity_committee.png")


def fig5_ratio_latency(data: dict, out_dir: Path):
    """PR/PBFT latency ratio vs μ — confirms structural advantage."""
    rows = data["sensitivity_latency"]["results"]
    mu_vals = [r["mu_ms"] for r in rows]
    ratios = [r["ratio_PR_PBFT"] for r in rows]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(mu_vals, ratios, marker="o", color=COLORS["PR"],
            linewidth=2, label="Latency ratio PR/PBFT")
    ax.axhline(y=0.145, color="gray", linestyle="--", linewidth=0.8,
               label="Mean ratio ≈ 0.14")
    ax.fill_between(mu_vals, [0.13] * len(mu_vals), [0.16] * len(mu_vals),
                    alpha=0.15, color=COLORS["PR"], label="[0.13, 0.16] band")

    ax.set_xlabel("Mean Network Latency μ (ms)")
    ax.set_ylabel("Latency Ratio PR / PBFT")
    ax.set_ylim(0, 0.30)
    ax.set_title("Figure 5 — PR/PBFT Latency Ratio vs. Network Latency μ\n"
                 "(constant ratio confirms structural advantage)")
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_dir / "fig5_ratio_latency.png", bbox_inches="tight")
    plt.close()
    print(f"  → fig5_ratio_latency.png")


def main():
    parser = argparse.ArgumentParser(description="Plot simulation results")
    parser.add_argument("--input", default="results/simulation_results.json")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(exist_ok=True)

    print("Generating figures...")
    plotters = {
        "table1": fig1_latency_comparison,
        "table2": fig2_sensitivity_p,
        "table3": fig3_sensitivity_n,
        "sensitivity_committee": fig4_sensitivity_committee,
        "sensitivity_latency": fig5_ratio_latency,
    }
    for key, fn in plotters.items():
        if key in data:
            fn(data, out_dir)

    print("✓ All figures saved.")


if __name__ == "__main__":
    main()
