"""
baseline_protocols.py
=====================
Discrete-event simulations of the three baseline consensus protocols
used for comparison in Section VI (Table I):

  - PBFT       (Practical Byzantine Fault Tolerance, Castro & Liskov 1999)
  - Tendermint (Buchman 2016 / Yin et al. 2019)
  - PoA        (Proof of Authority, standard implementation)

Each protocol is simplified to capture its essential performance
characteristics under the African network model:
  - PBFT      : O(n²) message complexity — latency grows with n²
  - Tendermint: O(n) message complexity per phase, multiple phases
  - PoA       : Single proposer model, O(n) broadcast

References:
  [7] M. Castro, B. Liskov. Practical Byzantine Fault Tolerance. OSDI 1999.
  [8] M. Yin et al. HotStuff: BFT Consensus with Linearity. ACM PODC 2019.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional
from .network_model import NetworkEnvironment, NetworkConfig


@dataclass
class BaselineResult:
    """Records the outcome of one baseline protocol consensus round."""
    protocol: str
    transaction_id: int
    success: bool
    consensus_latency_ms: float
    total_latency_ms: float
    n_messages: int
    timed_out: bool = False


class PBFTSimulator:
    """
    PBFT simulator — O(n²) message complexity.

    Standard PBFT requires 3 phases (PRE-PREPARE, PREPARE, COMMIT),
    with O(n²) messages in each phase. Under intermittent connectivity,
    any failed message can block the round.

    Consensus requires 2f+1 responses where f < n/3.
    """

    def __init__(self, network: NetworkEnvironment, config: NetworkConfig):
        self.network = network
        self.config = config

    def run_transaction(self, tx_id: int) -> BaselineResult:
        n = self.config.n_full_nodes
        online_nodes = [
            i for i in range(n) if self.network.is_node_online(i)
        ]
        n_online = len(online_nodes)

        if n_online < 4:  # PBFT requires at least 3f+1 nodes, minimum 4
            return BaselineResult(
                protocol="PBFT", transaction_id=tx_id, success=False,
                consensus_latency_ms=0.0, total_latency_ms=0.0,
                n_messages=0, timed_out=False
            )

        f = (n_online - 1) // 3
        required_per_node = 2 * f + 1  # each node must receive this many msgs

        # PRE-PREPARE: leader broadcasts to all (1 phase, O(n))
        # PREPARE + COMMIT: each node broadcasts to all — O(n²) per phase
        # For consensus: each node must receive ≥ 2f+1 messages in each phase.
        # Under intermittent links (prob p), this is modeled as a per-node
        # Bernoulli aggregation across senders.

        phase_latencies = []
        total_messages = 0
        timed_out = False

        leader = online_nodes[tx_id % n_online]

        for phase_name in ["pre-prepare", "prepare", "commit"]:
            phase_max_lat = 0.0
            nodes_reached_quorum = 0

            if phase_name == "pre-prepare":
                # Leader → all: O(n), quorum = n_online - f nodes must receive
                senders = [leader]
                required_quorum = n_online - f
            else:
                # All → all: O(n²), each node needs 2f+1 messages
                senders = online_nodes
                required_quorum = n_online - f

            for dst in online_nodes:
                if dst == leader and phase_name == "pre-prepare":
                    continue
                received = 0
                max_lat_for_dst = 0.0
                for src in senders:
                    if src == dst:
                        continue
                    ok, lat = self.network.send_message(src, dst)
                    total_messages += 1
                    if ok:
                        received += 1
                        max_lat_for_dst = max(max_lat_for_dst, lat)

                if received >= (1 if phase_name == "pre-prepare" else required_per_node):
                    nodes_reached_quorum += 1
                    phase_max_lat = max(phase_max_lat, max_lat_for_dst)

                if phase_max_lat > self.config.consensus_timeout_ms:
                    timed_out = True

            phase_latencies.append(phase_max_lat)

            # For global consensus all honest nodes must reach quorum
            if nodes_reached_quorum < required_quorum:
                return BaselineResult(
                    protocol="PBFT", transaction_id=tx_id, success=False,
                    consensus_latency_ms=sum(phase_latencies),
                    total_latency_ms=sum(phase_latencies),
                    n_messages=total_messages, timed_out=timed_out
                )

        consensus_latency = sum(phase_latencies)
        return BaselineResult(
            protocol="PBFT", transaction_id=tx_id, success=True,
            consensus_latency_ms=consensus_latency,
            total_latency_ms=consensus_latency,
            n_messages=total_messages, timed_out=False
        )


class TendermintSimulator:
    """
    Tendermint simulator — O(n) per phase, multiple rounds.

    Tendermint uses Propose → Prevote → Precommit phases.
    Each phase requires 2/3 of validators to respond.
    Under disconnection, rounds time out and restart.
    """

    def __init__(self, network: NetworkEnvironment, config: NetworkConfig):
        self.network = network
        self.config = config

    def run_transaction(self, tx_id: int) -> BaselineResult:
        n = self.config.n_full_nodes
        online_nodes = [
            i for i in range(n) if self.network.is_node_online(i)
        ]
        n_online = len(online_nodes)

        if n_online < 4:
            return BaselineResult(
                protocol="Tendermint", transaction_id=tx_id, success=False,
                consensus_latency_ms=0.0, total_latency_ms=0.0,
                n_messages=0, timed_out=False
            )

        # Proposer broadcasts to all validators (O(n))
        # Validators broadcast prevote to all (O(n²) in practice, but
        # Tendermint gossip reduces this to O(n log n) — we model O(n))
        total_latency = 0.0
        total_messages = 0
        timed_out = False

        proposer = online_nodes[tx_id % n_online]
        phases = ["propose", "prevote", "precommit"]

        for phase in phases:
            phase_responses = 0
            phase_max_lat = 0.0

            for validator in online_nodes:
                if validator == proposer:
                    continue
                ok, lat = self.network.send_message(proposer, validator)
                total_messages += 1
                if ok:
                    phase_responses += 1
                    phase_max_lat = max(phase_max_lat, lat)

            # Require 2/3 quorum
            required = int((2 / 3) * n_online) + 1
            if phase_responses < required:
                timed_out = True
                total_latency += self.config.consensus_timeout_ms
                return BaselineResult(
                    protocol="Tendermint", transaction_id=tx_id, success=False,
                    consensus_latency_ms=total_latency,
                    total_latency_ms=total_latency,
                    n_messages=total_messages, timed_out=True
                )

            total_latency += phase_max_lat

        return BaselineResult(
            protocol="Tendermint", transaction_id=tx_id, success=True,
            consensus_latency_ms=total_latency,
            total_latency_ms=total_latency,
            n_messages=total_messages, timed_out=False
        )


class PoASimulator:
    """
    Proof of Authority simulator — single proposer model.

    A designated authority node proposes a block; other validators
    confirm. Fast under good conditions; vulnerable if authority is offline.
    """

    def __init__(self, network: NetworkEnvironment, config: NetworkConfig):
        self.network = network
        self.config = config

    def run_transaction(self, tx_id: int) -> BaselineResult:
        n = self.config.n_full_nodes
        authority = 0  # Fixed authority node

        if not self.network.is_node_online(authority):
            return BaselineResult(
                protocol="PoA", transaction_id=tx_id, success=False,
                consensus_latency_ms=0.0, total_latency_ms=0.0,
                n_messages=0, timed_out=False
            )

        online_validators = [
            i for i in range(1, n) if self.network.is_node_online(i)
        ]
        n_validators = len(online_validators)

        if n_validators == 0:
            return BaselineResult(
                protocol="PoA", transaction_id=tx_id, success=False,
                consensus_latency_ms=0.0, total_latency_ms=0.0,
                n_messages=0, timed_out=False
            )

        # Authority broadcasts to validators, collects confirmations
        total_messages = 0
        responses = 0
        max_latency = 0.0

        for validator in online_validators:
            ok_fwd, lat_fwd = self.network.send_message(authority, validator)
            total_messages += 1
            if not ok_fwd:
                continue
            ok_back, lat_back = self.network.send_message(validator, authority)
            total_messages += 1
            if ok_back:
                responses += 1
                max_latency = max(max_latency, lat_fwd + lat_back)

        # PoA requires simple majority
        required = n_validators // 2 + 1
        success = responses >= required

        return BaselineResult(
            protocol="PoA", transaction_id=tx_id,
            success=success,
            consensus_latency_ms=max_latency,
            total_latency_ms=max_latency,
            n_messages=total_messages, timed_out=False
        )
