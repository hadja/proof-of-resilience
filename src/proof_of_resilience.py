"""
proof_of_resilience.py
======================
Discrete-event simulation of the Proof of Resilience (PR) consensus protocol.

Implements the four-phase protocol described in Section IV:
  Phase 1 — Initialization  (light node → source full node)
  Phase 2 — Delegation      (source full node identifies committee C(T))
  Phase 3 — Consensus       (PREPARE / VOTE round within C(T))
  Phase 4 — Confirmation    (propagation + light node notification)

The protocol achieves consensus when ≥ 2/3 of C(T) members vote VALID
within timeout τ (Section IV-D).
"""

import simpy
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from .network_model import NetworkEnvironment, NetworkConfig


@dataclass
class TransactionResult:
    """Records the outcome of a single consensus round."""
    transaction_id: int
    success: bool
    consensus_latency_ms: float      # Phase 3 duration only
    total_latency_ms: float          # Full end-to-end latency (phases 1–4)
    committee_size: int
    votes_received: int
    votes_valid: int
    timed_out: bool = False
    retry_count: int = 0


class ProofOfResilience:
    """
    Simulates the PR protocol for a single transaction.

    The consensus timeout τ is configurable via NetworkConfig.consensus_timeout_ms.
    Transactions that time out are queued for retry (Section IV-D).

    Usage:
        env = simpy.Environment()
        net = NetworkEnvironment(env, config)
        pr  = ProofOfResilience(env, net, config)
        result = pr.run_transaction(tx_id=1)
    """

    SUPERMAJORITY = 2 / 3   # ≥ 2/3 of C(T) must vote VALID (Section IV-D)
    MAX_RETRIES = 3

    def __init__(
        self,
        env: simpy.Environment,
        network: NetworkEnvironment,
        config: NetworkConfig,
    ):
        self.env = env
        self.network = network
        self.config = config

    def run_transaction(self, tx_id: int) -> TransactionResult:
        """
        Execute one full PR consensus round.
        Retries up to MAX_RETRIES times if timeout occurs.
        """
        retry = 0
        while retry <= self.MAX_RETRIES:
            result = self._single_round(tx_id, retry)
            if result.success or not result.timed_out:
                return result
            retry += 1

        result.retry_count = retry
        return result

    def _single_round(self, tx_id: int, retry: int) -> TransactionResult:
        t_start = 0.0
        total_latency = 0.0

        # ── Phase 1: Initialization ──────────────────────────────────────
        # Light node → source full node F_s
        # The light node's registered full node is pre-assigned at enrollment.
        # If F_s is offline, the transaction cannot be initiated.
        # We model this by picking F_s as the first online node with index
        # congruent to tx_id mod n_full_nodes (round-robin assignment).
        n = self.config.n_full_nodes
        src_node = None
        for offset in range(n):
            candidate = (tx_id + offset) % n
            if self.network.is_node_online(candidate):
                src_node = candidate
                break

        if src_node is None:
            # No full node is online — transaction cannot start
            return TransactionResult(
                transaction_id=tx_id,
                success=False,
                consensus_latency_ms=0.0,
                total_latency_ms=0.0,
                committee_size=0,
                votes_received=0,
                votes_valid=0,
                timed_out=False,
                retry_count=retry,
            )

        ok, lat = self.network.send_message(src=-1, dst=src_node)
        if not ok:
            # F_s unreachable — immediate failure (no retry for init failure)
            return TransactionResult(
                transaction_id=tx_id,
                success=False,
                consensus_latency_ms=0.0,
                total_latency_ms=0.0,
                committee_size=0,
                votes_received=0,
                votes_valid=0,
                timed_out=False,
                retry_count=retry,
            )
        total_latency += lat

        # ── Phase 2: Delegation ──────────────────────────────────────────
        # F_s identifies committee C(T) — local operation, no network cost
        committee = self.network.sample_committee(exclude=[src_node])
        committee_size = len(committee)

        if committee_size == 0:
            return TransactionResult(
                transaction_id=tx_id,
                success=False,
                consensus_latency_ms=0.0,
                total_latency_ms=total_latency,
                committee_size=0,
                votes_received=0,
                votes_valid=0,
                timed_out=False,
                retry_count=retry,
            )

        # ── Phase 3: Consensus ───────────────────────────────────────────
        # F_s broadcasts PREPARE; each F_i ∈ C(T) sends VOTE back
        t_consensus_start = total_latency
        votes_valid = 0
        votes_received = 0
        max_round_trip = 0.0
        timed_out = False

        for member in committee:
            # PREPARE: F_s → F_i
            ok_fwd, lat_fwd = self.network.send_message(src=src_node, dst=member)
            if not ok_fwd:
                continue
            # VOTE: F_i → F_s
            ok_back, lat_back = self.network.send_message(src=member, dst=src_node)
            if not ok_back:
                continue

            round_trip = lat_fwd + lat_back
            if round_trip > self.config.consensus_timeout_ms:
                timed_out = True
                continue

            votes_received += 1
            max_round_trip = max(max_round_trip, round_trip)

            # Honest node votes VALID (byzantine nodes already excluded by sample_committee)
            votes_valid += 1

        consensus_latency = max_round_trip
        total_latency += consensus_latency

        # Check supermajority
        threshold = self.SUPERMAJORITY * committee_size
        consensus_reached = (votes_valid >= threshold) and (committee_size > 0)

        if not consensus_reached and timed_out:
            return TransactionResult(
                transaction_id=tx_id,
                success=False,
                consensus_latency_ms=consensus_latency,
                total_latency_ms=total_latency,
                committee_size=committee_size,
                votes_received=votes_received,
                votes_valid=votes_valid,
                timed_out=True,
                retry_count=retry,
            )

        if not consensus_reached:
            return TransactionResult(
                transaction_id=tx_id,
                success=False,
                consensus_latency_ms=consensus_latency,
                total_latency_ms=total_latency,
                committee_size=committee_size,
                votes_received=votes_received,
                votes_valid=votes_valid,
                timed_out=False,
                retry_count=retry,
            )

        # ── Phase 4: Confirmation ────────────────────────────────────────
        # F_s notifies light node (stored if disconnected)
        ok_conf, lat_conf = self.network.send_message(src=src_node, dst=-1)
        # Confirmation failure is non-blocking (stored delivery)
        total_latency += lat_conf if ok_conf else 0.0

        return TransactionResult(
            transaction_id=tx_id,
            success=True,
            consensus_latency_ms=consensus_latency,
            total_latency_ms=total_latency,
            committee_size=committee_size,
            votes_received=votes_received,
            votes_valid=votes_valid,
            timed_out=False,
            retry_count=retry,
        )
