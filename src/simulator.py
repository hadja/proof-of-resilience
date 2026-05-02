"""
simulator.py
============
Main simulation runner.

Reproduces all results from Section VI of the paper:
  - Table I  : Baseline comparison (p=0.65, 50 full nodes)
  - Table II : Sensitivity to link availability p
  - Table III: Sensitivity to network size (n full nodes)
  - Sensitivity to committee size |C(T)|
  - Sensitivity to network latency μ

Each experiment runs N_RUNS independent replications with different seeds.
Results are reported as median ± 95% confidence interval (bootstrap).

Usage:
    python -m src.simulator                   # all experiments
    python -m src.simulator --experiment table1
    python -m src.simulator --experiment table2
    python -m src.simulator --experiment table3
    python -m src.simulator --experiment sensitivity_committee
    python -m src.simulator --experiment sensitivity_latency
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import simpy
from scipy import stats

from .network_model import NetworkConfig, NetworkEnvironment
from .proof_of_resilience import ProofOfResilience
from .baseline_protocols import PBFTSimulator, TendermintSimulator, PoASimulator


# ── Experiment constants ─────────────────────────────────────────────────────
N_RUNS = 30           # replications per condition (Section VI-C)
N_TRANSACTIONS = 200  # transactions per run
RESULTS_DIR = Path("results")


# ── Statistical utilities ─────────────────────────────────────────────────────
def bootstrap_ci(data: List[float], confidence: float = 0.95, n_boot: int = 2000) -> tuple:
    """Bootstrap 95% CI around the median."""
    if not data:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(0)
    medians = [np.median(rng.choice(data, size=len(data), replace=True)) for _ in range(n_boot)]
    lo = np.percentile(medians, (1 - confidence) / 2 * 100)
    hi = np.percentile(medians, (1 + confidence) / 2 * 100)
    return (float(np.median(data)), float(lo), float(hi))


def run_single_replication(config: NetworkConfig, n_tx: int = N_TRANSACTIONS) -> Dict[str, Any]:
    """
    Run one replication of all four protocols under the given config.
    Returns per-protocol latency and success rate lists.
    """
    env = simpy.Environment()
    network = NetworkEnvironment(env, config)

    pr_sim = ProofOfResilience(env, network, config)
    pbft_sim = PBFTSimulator(network, config)
    tm_sim = TendermintSimulator(network, config)
    poa_sim = PoASimulator(network, config)

    pr_latencies, pr_success = [], []
    pbft_latencies, pbft_success = [], []
    tm_latencies, tm_success = [], []
    poa_latencies, poa_success = [], []

    for tx_id in range(n_tx):
        # PR
        r = pr_sim.run_transaction(tx_id)
        if r.success:
            pr_latencies.append(r.consensus_latency_ms)
        pr_success.append(int(r.success))

        # Refresh node states between protocols for fair comparison
        network._refresh_node_states()

        # PBFT
        r = pbft_sim.run_transaction(tx_id)
        if r.success:
            pbft_latencies.append(r.consensus_latency_ms)
        pbft_success.append(int(r.success))

        network._refresh_node_states()

        # Tendermint
        r = tm_sim.run_transaction(tx_id)
        if r.success:
            tm_latencies.append(r.consensus_latency_ms)
        tm_success.append(int(r.success))

        network._refresh_node_states()

        # PoA
        r = poa_sim.run_transaction(tx_id)
        if r.success:
            poa_latencies.append(r.consensus_latency_ms)
        poa_success.append(int(r.success))

        network._refresh_node_states()

    return {
        "PR":         {"latencies": pr_latencies,   "success": pr_success},
        "PBFT":       {"latencies": pbft_latencies,  "success": pbft_success},
        "Tendermint": {"latencies": tm_latencies,    "success": tm_success},
        "PoA":        {"latencies": poa_latencies,   "success": poa_success},
    }


def aggregate_replications(all_reps: List[Dict]) -> Dict[str, Any]:
    """Aggregate N_RUNS replications into summary statistics."""
    protocols = ["PR", "PBFT", "Tendermint", "PoA"]
    summary = {}
    for proto in protocols:
        all_latencies = []
        all_success_rates = []
        for rep in all_reps:
            all_latencies.extend(rep[proto]["latencies"])
            sr = np.mean(rep[proto]["success"]) * 100 if rep[proto]["success"] else 0.0
            all_success_rates.append(sr)

        lat_med, lat_lo, lat_hi = bootstrap_ci(all_latencies)
        sr_med, sr_lo, sr_hi = bootstrap_ci(all_success_rates)

        summary[proto] = {
            "latency_median_ms": round(lat_med, 1),
            "latency_ci_lo_ms":  round(lat_lo, 1),
            "latency_ci_hi_ms":  round(lat_hi, 1),
            "success_rate_median_pct": round(sr_med, 1),
            "success_rate_ci_lo_pct":  round(sr_lo, 1),
            "success_rate_ci_hi_pct":  round(sr_hi, 1),
        }
    return summary


# ── Experiment runners ────────────────────────────────────────────────────────

def run_table1() -> Dict:
    """
    Table I: Baseline comparison under reference parameters.
    p=0.65, n=50, μ=800ms, |C(T)|∈[5,8]
    """
    print("\n[Table I] Baseline comparison — reference parameters")
    print(f"  p=0.65 | n=50 nodes | μ=800ms | {N_RUNS} runs × {N_TRANSACTIONS} transactions")

    all_reps = []
    for run_i in range(N_RUNS):
        config = NetworkConfig(
            link_availability_prob=0.65,
            mean_latency_ms=800.0,
            std_latency_ms=400.0,
            node_availability=0.70,
            n_full_nodes=50,
            n_light_nodes=500,
            committee_min=5,
            committee_max=8,
            seed=run_i,
        )
        rep = run_single_replication(config)
        all_reps.append(rep)
        if (run_i + 1) % 5 == 0:
            print(f"  Run {run_i+1}/{N_RUNS} done")

    summary = aggregate_replications(all_reps)
    _print_table1(summary)
    return {"experiment": "table1", "config": "reference", "results": summary}


def run_table2() -> Dict:
    """
    Table II: Sensitivity to link availability probability p.
    Varies p ∈ {0.90, 0.75, 0.65, 0.50, 0.35}
    """
    print("\n[Table II] Sensitivity to link availability p")
    p_values = [0.90, 0.75, 0.65, 0.50, 0.35]
    table_rows = []

    for p in p_values:
        print(f"  p={p:.2f} ...")
        all_reps = []
        for run_i in range(N_RUNS):
            config = NetworkConfig(
                link_availability_prob=p,
                mean_latency_ms=800.0,
                std_latency_ms=400.0,
                node_availability=0.70,
                n_full_nodes=50,
                committee_min=5,
                committee_max=8,
                seed=run_i + 1000,
            )
            all_reps.append(run_single_replication(config))
        summary = aggregate_replications(all_reps)
        row = {"p": p, **{
            proto: {
                "latency_ms": summary[proto]["latency_median_ms"],
                "latency_ci": (summary[proto]["latency_ci_lo_ms"], summary[proto]["latency_ci_hi_ms"]),
                "success_pct": summary[proto]["success_rate_median_pct"],
                "success_ci": (summary[proto]["success_rate_ci_lo_pct"], summary[proto]["success_rate_ci_hi_pct"]),
            }
            for proto in ["PR", "PBFT", "Tendermint", "PoA"]
        }}
        table_rows.append(row)
        _print_table2_row(row)

    return {"experiment": "table2", "results": table_rows}


def run_table3() -> Dict:
    """
    Table III: Sensitivity to network size (number of full nodes).
    Varies n ∈ {20, 50, 100, 200}
    """
    print("\n[Table III] Sensitivity to network size")
    n_values = [20, 50, 100, 200]
    table_rows = []

    for n in n_values:
        print(f"  n={n} full nodes ...")
        all_reps = []
        for run_i in range(N_RUNS):
            config = NetworkConfig(
                link_availability_prob=0.65,
                mean_latency_ms=800.0,
                std_latency_ms=400.0,
                node_availability=0.70,
                n_full_nodes=n,
                committee_min=5,
                committee_max=min(8, n // 2),
                seed=run_i + 2000,
            )
            all_reps.append(run_single_replication(config))
        summary = aggregate_replications(all_reps)
        row = {"n_full_nodes": n, **{
            proto: {
                "latency_ms": summary[proto]["latency_median_ms"],
                "latency_ci": (summary[proto]["latency_ci_lo_ms"], summary[proto]["latency_ci_hi_ms"]),
            }
            for proto in ["PR", "PBFT", "Tendermint"]
        }}
        table_rows.append(row)
        _print_table3_row(row)

    return {"experiment": "table3", "results": table_rows}


def run_sensitivity_committee() -> Dict:
    """Sensitivity to committee size |C(T)| ∈ {3, 5, 8, 10, 15}."""
    print("\n[Sensitivity] Committee size |C(T)|")
    sizes = [3, 5, 8, 10, 15]
    rows = []

    for size in sizes:
        print(f"  |C(T)|={size} ...")
        all_reps = []
        for run_i in range(N_RUNS):
            config = NetworkConfig(
                link_availability_prob=0.65,
                mean_latency_ms=800.0,
                std_latency_ms=400.0,
                node_availability=0.70,
                n_full_nodes=50,
                committee_min=size,
                committee_max=size,
                seed=run_i + 3000,
            )
            all_reps.append(run_single_replication(config))
        summary = aggregate_replications(all_reps)
        pr = summary["PR"]
        rows.append({
            "committee_size": size,
            "latency_ms": pr["latency_median_ms"],
            "latency_ci": (pr["latency_ci_lo_ms"], pr["latency_ci_hi_ms"]),
            "success_pct": pr["success_rate_median_pct"],
        })
        print(f"    PR: {pr['latency_median_ms']:.0f} ms | {pr['success_rate_median_pct']:.0f}% success")

    return {"experiment": "sensitivity_committee", "results": rows}


def run_sensitivity_latency() -> Dict:
    """Sensitivity to mean network latency μ ∈ {400, 600, 800, 1200, 1600} ms."""
    print("\n[Sensitivity] Network latency μ")
    mu_values = [400, 600, 800, 1200, 1600]
    rows = []

    for mu in mu_values:
        print(f"  μ={mu} ms ...")
        all_reps = []
        for run_i in range(N_RUNS):
            config = NetworkConfig(
                link_availability_prob=0.65,
                mean_latency_ms=float(mu),
                std_latency_ms=float(mu) * 0.5,
                node_availability=0.70,
                n_full_nodes=50,
                committee_min=5,
                committee_max=8,
                seed=run_i + 4000,
            )
            all_reps.append(run_single_replication(config))
        summary = aggregate_replications(all_reps)
        ratio = (summary["PR"]["latency_median_ms"] / summary["PBFT"]["latency_median_ms"]
                 if summary["PBFT"]["latency_median_ms"] > 0 else 0.0)
        rows.append({
            "mu_ms": mu,
            "PR_latency_ms": summary["PR"]["latency_median_ms"],
            "PBFT_latency_ms": summary["PBFT"]["latency_median_ms"],
            "ratio_PR_PBFT": round(ratio, 3),
        })
        print(f"    PR: {summary['PR']['latency_median_ms']:.0f} ms | PBFT: {summary['PBFT']['latency_median_ms']:.0f} ms | ratio: {ratio:.3f}")

    return {"experiment": "sensitivity_latency", "results": rows}


# ── Pretty printers ───────────────────────────────────────────────────────────

def _print_table1(summary: Dict):
    print(f"\n  {'Protocol':<25} {'Latency (ms)':<18} {'Success (%)':>12}")
    print("  " + "─" * 58)
    for proto, s in summary.items():
        lat = f"{s['latency_median_ms']:.0f} [{s['latency_ci_lo_ms']:.0f}–{s['latency_ci_hi_ms']:.0f}]"
        sr = f"{s['success_rate_median_pct']:.1f} [{s['success_rate_ci_lo_pct']:.1f}–{s['success_rate_ci_hi_pct']:.1f}]"
        print(f"  {proto:<25} {lat:<18} {sr:>12}")


def _print_table2_row(row: Dict):
    ref = " ← ref" if row["p"] == 0.65 else ""
    print(f"    p={row['p']:.2f}{ref:<8} | PR: {row['PR']['latency_ms']:.0f} ms ({row['PR']['success_pct']:.0f}%) "
          f"| PBFT: {row['PBFT']['success_pct']:.0f}% | TM: {row['Tendermint']['success_pct']:.0f}% "
          f"| PoA: {row['PoA']['success_pct']:.0f}%")


def _print_table3_row(row: Dict):
    ref = " ← ref" if row["n_full_nodes"] == 50 else ""
    print(f"    n={row['n_full_nodes']:<4}{ref:<8} | PR: {row['PR']['latency_ms']:.0f} ms "
          f"| PBFT: {row['PBFT']['latency_ms']:.0f} ms | TM: {row['Tendermint']['latency_ms']:.0f} ms")


# ── Main entrypoint ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Proof of Resilience consensus protocol simulation"
    )
    parser.add_argument(
        "--experiment",
        choices=["all", "table1", "table2", "table3",
                 "sensitivity_committee", "sensitivity_latency"],
        default="all",
        help="Which experiment to run (default: all)"
    )
    parser.add_argument(
        "--output",
        default="results/simulation_results.json",
        help="Output JSON file path"
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    experiments = {
        "table1": run_table1,
        "table2": run_table2,
        "table3": run_table3,
        "sensitivity_committee": run_sensitivity_committee,
        "sensitivity_latency": run_sensitivity_latency,
    }

    if args.experiment == "all":
        to_run = experiments
    else:
        to_run = {args.experiment: experiments[args.experiment]}

    all_results = {}
    for name, fn in to_run.items():
        all_results[name] = fn()

    elapsed = time.time() - t0
    print(f"\n✓ Simulation completed in {elapsed:.1f}s")

    output_path = Path(args.output)
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"✓ Results saved to {output_path}")


if __name__ == "__main__":
    main()
