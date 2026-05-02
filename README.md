# Proof of Resilience — Simulation Code

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-15%20passed-brightgreen)]()

Discrete-event simulation code for the paper:

> **Preuve de Résilience : un protocole de consensus léger pour l'inclusion financière par blockchain en Afrique subsaharienne**  
> Hadja Fatimata Ouattara Sanon — Faki Technology, Abidjan, Côte d'Ivoire  
> *Submitted to ACM Distributed Ledger Technologies: Research and Practice, 2026*

---

## Overview

This repository contains the complete simulation code used to produce all experimental results in Section VI of the paper. It implements:

- **`ProofOfResilience`** — the PR consensus protocol (Section IV)
- **`PBFTSimulator`** — Practical Byzantine Fault Tolerance baseline [Castro & Liskov 1999]
- **`TendermintSimulator`** — Tendermint baseline [Yin et al. 2019]
- **`PoASimulator`** — Proof of Authority baseline
- **`NetworkEnvironment`** — African rural network model (Section III)

All experiments use 30 independent replications per condition, with results reported as median ± 95% bootstrap confidence intervals.

---

## Repository Structure

```
proof-of-resilience/
├── src/
│   ├── network_model.py        # Network environment (Section III)
│   ├── proof_of_resilience.py  # PR protocol (Section IV)
│   ├── baseline_protocols.py   # PBFT, Tendermint, PoA
│   ├── simulator.py            # Experiment runner (Section VI)
│   └── plot_results.py         # Figure generation
├── tests/
│   └── test_protocols.py       # 15 unit tests
├── results/                    # Generated results (JSON + PNG figures)
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/proof-of-resilience.git
cd proof-of-resilience
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, SimPy, NumPy, SciPy, Matplotlib, pandas

---

## Reproducing Paper Results

### Run all experiments (Tables I–III + sensitivity analyses)

```bash
python -m src.simulator --experiment all --output results/simulation_results.json
```

### Run individual experiments

```bash
# Table I — Baseline comparison (reference parameters p=0.65, n=50)
python -m src.simulator --experiment table1

# Table II — Sensitivity to link availability p
python -m src.simulator --experiment table2

# Table III — Sensitivity to network size
python -m src.simulator --experiment table3

# Sensitivity to committee size |C(T)|
python -m src.simulator --experiment sensitivity_committee

# Sensitivity to network latency μ
python -m src.simulator --experiment sensitivity_latency
```

### Generate figures

```bash
python -m src.plot_results --input results/simulation_results.json --output-dir results/
```

Produces `fig1_latency_comparison.png` through `fig5_ratio_latency.png`.

---

## Running Tests

```bash
python -m pytest tests/ -v
```

All 15 tests should pass:

```
tests/test_protocols.py::TestNetworkEnvironment::test_link_availability_high_p     PASSED
tests/test_protocols.py::TestNetworkEnvironment::test_link_availability_low_p      PASSED
tests/test_protocols.py::TestNetworkEnvironment::test_latency_within_bounds        PASSED
tests/test_protocols.py::TestNetworkEnvironment::test_committee_size               PASSED
tests/test_protocols.py::TestNetworkEnvironment::test_committee_excludes_requested_node PASSED
tests/test_protocols.py::TestNetworkEnvironment::test_reproducibility              PASSED
tests/test_protocols.py::TestProofOfResilience::test_success_with_perfect_network  PASSED
tests/test_protocols.py::TestProofOfResilience::test_failure_with_dead_network     PASSED
tests/test_protocols.py::TestProofOfResilience::test_latency_positive_on_success   PASSED
tests/test_protocols.py::TestProofOfResilience::test_supermajority_threshold       PASSED
tests/test_protocols.py::TestProofOfResilience::test_result_fields_complete        PASSED
tests/test_protocols.py::TestBaselineProtocols::test_pbft_success_perfect_network  PASSED
tests/test_protocols.py::TestBaselineProtocols::test_tendermint_success_perfect_network PASSED
tests/test_protocols.py::TestBaselineProtocols::test_poa_fails_without_authority   PASSED
tests/test_protocols.py::TestBaselineProtocols::test_pr_outperforms_pbft_degraded  PASSED
```

---

## Reference Parameters (Section VI-A)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `p` | 0.65 | Link availability probability |
| `μ` | 800 ms | Mean message latency |
| `σ` | 400 ms | Latency std deviation |
| Node availability | 70% | Fraction of full nodes online |
| `n_full_nodes` | 50 | Total full nodes |
| `n_light_nodes` | 500 | Total USSD light nodes |
| `\|C(T)\|` | [5, 8] | Committee size per transaction |
| `τ` | 5 000 ms | Consensus timeout |
| Replications | 30 | Per condition |

---

## Protocol Implementation Notes

### Proof of Resilience (PR)
The PR protocol implements the four-phase design from Section IV:
1. **Initialization** — Light node selects its registered full node F_s
2. **Delegation** — F_s builds consensus committee C(T)
3. **Consensus** — PREPARE/VOTE round; requires ≥ 2/3 supermajority within timeout τ
4. **Confirmation** — Stored delivery if light node temporarily offline

Transactions that time out are queued for retry (up to `MAX_RETRIES = 3`).

### PBFT
Modeled as a 3-phase protocol (PRE-PREPARE → PREPARE → COMMIT) with O(n²) message complexity. Each node must individually receive ≥ 2f+1 messages to progress, capturing the degradation under intermittent links.

### Tendermint
Modeled as 3 phases (PROPOSE → PREVOTE → PRECOMMIT) with O(n) broadcast per phase, requiring 2/3 quorum at each stage.

### PoA
Single authority node model. Fails completely if the authority is offline.

---

## Citing This Work

If you use this code in your research, please cite:

```bibtex
@article{ouattara2026pr,
  title   = {Preuve de R{\'e}silience : un protocole de consensus l{\'e}ger 
             pour l'inclusion financi{\`e}re par blockchain en Afrique subsaharienne},
  author  = {Ouattara Sanon, Hadja Fatimata},
  journal = {ACM Distributed Ledger Technologies: Research and Practice},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Contact

Hadja Fatimata Ouattara Sanon  
Faki Technology, Abidjan, Côte d'Ivoire  
contact@fakitechnology.com
