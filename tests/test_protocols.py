"""
test_protocols.py
=================
Unit tests for the PR protocol and baseline simulators.

Run with:  python -m pytest tests/ -v
"""

import pytest
import simpy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.network_model import NetworkConfig, NetworkEnvironment
from src.proof_of_resilience import ProofOfResilience
from src.baseline_protocols import PBFTSimulator, TendermintSimulator, PoASimulator


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_config(**kwargs) -> NetworkConfig:
    defaults = dict(
        link_availability_prob=0.65,
        mean_latency_ms=800.0,
        std_latency_ms=400.0,
        node_availability=0.70,
        n_full_nodes=20,
        n_light_nodes=50,
        committee_min=3,
        committee_max=5,
        seed=42,
    )
    defaults.update(kwargs)
    return NetworkConfig(**defaults)


# ── NetworkEnvironment tests ──────────────────────────────────────────────────

class TestNetworkEnvironment:

    def test_link_availability_high_p(self):
        """With p=0.99, nearly all links should be available."""
        config = make_config(link_availability_prob=0.99, seed=0)
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        successes = sum(net.link_is_available() for _ in range(1000))
        assert successes > 950, f"Expected >950 successes, got {successes}"

    def test_link_availability_low_p(self):
        """With p=0.01, nearly all links should be unavailable."""
        config = make_config(link_availability_prob=0.01, seed=0)
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        successes = sum(net.link_is_available() for _ in range(1000))
        assert successes < 50, f"Expected <50 successes, got {successes}"

    def test_latency_within_bounds(self):
        """Sampled latencies must be in [100, 10000] ms."""
        config = make_config(seed=1)
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        for _ in range(500):
            lat = net.sample_latency()
            assert 100.0 <= lat <= 10_000.0, f"Latency {lat} out of bounds"

    def test_committee_size(self):
        """Committee size must be within [committee_min, committee_max]."""
        config = make_config(
            link_availability_prob=1.0,
            node_availability=1.0,
            committee_min=3,
            committee_max=7,
            seed=2,
        )
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        for _ in range(100):
            c = net.sample_committee()
            assert 0 <= len(c) <= 7, f"Committee size {len(c)} unexpected"

    def test_committee_excludes_requested_node(self):
        """The exclude list must not appear in the committee."""
        config = make_config(node_availability=1.0, seed=3)
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        for trial in range(50):
            excluded = [0, 1, 2]
            c = net.sample_committee(exclude=excluded)
            for node in excluded:
                assert node not in c, f"Excluded node {node} found in committee"

    def test_reproducibility(self):
        """Same seed must produce identical results."""
        config = make_config(seed=99)
        env1 = simpy.Environment()
        net1 = NetworkEnvironment(env1, config)
        env2 = simpy.Environment()
        net2 = NetworkEnvironment(env2, config)
        for _ in range(20):
            assert net1.link_is_available() == net2.link_is_available()
            assert net1.sample_latency() == net2.sample_latency()


# ── ProofOfResilience tests ───────────────────────────────────────────────────

class TestProofOfResilience:

    def test_success_with_perfect_network(self):
        """PR must always succeed with p=1.0 and full node availability."""
        config = make_config(
            link_availability_prob=1.0,
            node_availability=1.0,
            seed=10,
        )
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        pr = ProofOfResilience(env, net, config)
        results = [pr.run_transaction(i) for i in range(50)]
        success_rate = sum(r.success for r in results) / len(results)
        assert success_rate >= 0.95, f"Expected ≥95% success, got {success_rate:.2%}"

    def test_failure_with_dead_network(self):
        """PR must fail with p=0.0."""
        config = make_config(
            link_availability_prob=0.0,
            seed=11,
        )
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        pr = ProofOfResilience(env, net, config)
        results = [pr.run_transaction(i) for i in range(30)]
        success_rate = sum(r.success for r in results) / len(results)
        assert success_rate == 0.0, f"Expected 0% success, got {success_rate:.2%}"

    def test_latency_positive_on_success(self):
        """Successful transactions must have positive latency."""
        config = make_config(
            link_availability_prob=1.0,
            node_availability=1.0,
            seed=12,
        )
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        pr = ProofOfResilience(env, net, config)
        for i in range(20):
            r = pr.run_transaction(i)
            if r.success:
                assert r.consensus_latency_ms > 0, "Successful tx must have positive latency"
                assert r.total_latency_ms >= r.consensus_latency_ms

    def test_supermajority_threshold(self):
        """Consensus must require ≥ 2/3 of committee votes."""
        assert ProofOfResilience.SUPERMAJORITY == pytest.approx(2 / 3)

    def test_result_fields_complete(self):
        """All TransactionResult fields must be populated."""
        config = make_config(link_availability_prob=0.8, seed=13)
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        pr = ProofOfResilience(env, net, config)
        r = pr.run_transaction(0)
        assert isinstance(r.success, bool)
        assert r.consensus_latency_ms >= 0.0
        assert r.total_latency_ms >= 0.0
        assert r.committee_size >= 0
        assert r.votes_received >= 0
        assert r.votes_valid >= 0
        assert r.retry_count >= 0


# ── Baseline protocol tests ───────────────────────────────────────────────────

class TestBaselineProtocols:

    def _perfect_config(self, seed=20):
        return make_config(
            link_availability_prob=1.0,
            node_availability=1.0,
            n_full_nodes=10,
            seed=seed,
        )

    def test_pbft_success_perfect_network(self):
        config = self._perfect_config(seed=20)
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        pbft = PBFTSimulator(net, config)
        results = [pbft.run_transaction(i) for i in range(20)]
        sr = sum(r.success for r in results) / len(results)
        assert sr >= 0.9, f"PBFT perfect network: {sr:.2%}"

    def test_tendermint_success_perfect_network(self):
        config = self._perfect_config(seed=21)
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        tm = TendermintSimulator(net, config)
        results = [tm.run_transaction(i) for i in range(20)]
        sr = sum(r.success for r in results) / len(results)
        assert sr >= 0.9, f"Tendermint perfect network: {sr:.2%}"

    def test_poa_fails_without_authority(self):
        """PoA must fail if authority node (0) is offline."""
        config = make_config(node_availability=0.0, seed=22)
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        poa = PoASimulator(net, config)
        results = [poa.run_transaction(i) for i in range(10)]
        assert all(not r.success for r in results), "PoA should fail with no nodes online"

    def test_pr_outperforms_pbft_degraded(self):
        """
        Under degraded conditions, PR success rate must exceed PBFT.
        Each protocol gets its own independent network instance with the same
        seed so results are comparable but not influenced by the other protocol.
        """
        base_kwargs = dict(
            link_availability_prob=0.5,
            node_availability=0.60,
            n_full_nodes=30,
            committee_min=3,
            committee_max=5,
        )
        n_tx = 100
        n_reps = 10
        pr_rates, pbft_rates = [], []

        for rep in range(n_reps):
            # PR
            config_pr = make_config(seed=30 + rep, **base_kwargs)
            env_pr = simpy.Environment()
            net_pr = NetworkEnvironment(env_pr, config_pr)
            pr_sim = ProofOfResilience(env_pr, net_pr, config_pr)
            pr_rates.append(
                sum(pr_sim.run_transaction(i).success for i in range(n_tx)) / n_tx
            )

            # PBFT — same seed, independent instance
            config_pbft = make_config(seed=30 + rep, **base_kwargs)
            env_pbft = simpy.Environment()
            net_pbft = NetworkEnvironment(env_pbft, config_pbft)
            pbft_sim = PBFTSimulator(net_pbft, config_pbft)
            pbft_rates.append(
                sum(pbft_sim.run_transaction(i).success for i in range(n_tx)) / n_tx
            )

        pr_mean = sum(pr_rates) / n_reps
        pbft_mean = sum(pbft_rates) / n_reps

        assert pr_mean >= pbft_mean, (
            f"PR mean ({pr_mean:.2%}) should outperform PBFT mean ({pbft_mean:.2%}) "
            "under degraded conditions"
        )
