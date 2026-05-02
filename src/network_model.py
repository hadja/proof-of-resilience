"""
network_model.py
================
Discrete-event simulation of the African rural network environment.

Models the constrained network conditions described in Section III of:
  "Preuve de Résilience : un protocole de consensus léger pour l'inclusion
   financière par blockchain en Afrique subsaharienne"

Network parameters (Section VI-A):
  - Link availability probability p  (default: 0.65)
  - Mean latency μ = 800 ms, σ = 400 ms
  - Node availability: 70% at any instant
  - Committee size |C(T)|: 5–8 full nodes per transaction
"""

import simpy
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict


@dataclass
class NetworkConfig:
    """Encapsulates all network environment parameters."""
    link_availability_prob: float = 0.65   # p_ij: probability link (i,j) is up
    mean_latency_ms: float = 800.0         # μ: mean message propagation delay
    std_latency_ms: float = 400.0          # σ: std deviation of latency
    node_availability: float = 0.70        # fraction of full nodes online at any time
    n_full_nodes: int = 50                 # total full nodes in network
    n_light_nodes: int = 500              # total light nodes (USSD clients)
    committee_min: int = 5                 # |C(T)| lower bound
    committee_max: int = 8                 # |C(T)| upper bound
    consensus_timeout_ms: float = 5000.0  # τ: consensus round timeout
    byzantine_fraction: float = 0.0       # fraction of full nodes behaving byzantinely
    seed: Optional[int] = None            # RNG seed for reproducibility


class NetworkEnvironment:
    """
    Simulates the African rural network topology described in Section III-A.

    Each message transmission is subject to:
      1. Link availability check (Bernoulli with prob p)
      2. Latency sampling from a truncated normal distribution
      3. Node availability check at destination

    Usage:
        env = simpy.Environment()
        net = NetworkEnvironment(env, NetworkConfig(seed=42))
        success, latency = net.send_message(src=0, dst=3)
    """

    def __init__(self, env: simpy.Environment, config: NetworkConfig):
        self.env = env
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self._node_states: Dict[int, bool] = {}
        self._refresh_node_states()

    def _refresh_node_states(self):
        """Randomly set which full nodes are currently online."""
        for i in range(self.config.n_full_nodes):
            self._node_states[i] = (
                self.rng.random() < self.config.node_availability
            )

    def is_node_online(self, node_id: int) -> bool:
        return self._node_states.get(node_id, False)

    def sample_latency(self) -> float:
        """
        Sample message latency from a truncated normal distribution.
        Latency is clipped to [100 ms, 10 000 ms] to avoid negative/extreme values.
        Returns latency in milliseconds.
        """
        latency = self.rng.normal(
            self.config.mean_latency_ms,
            self.config.std_latency_ms
        )
        return float(np.clip(latency, 100.0, 10_000.0))

    def link_is_available(self) -> bool:
        """Bernoulli check: is this link up at this moment?"""
        return self.rng.random() < self.config.link_availability_prob

    def sample_committee(self, exclude: Optional[List[int]] = None) -> List[int]:
        """
        Draw a random consensus committee C(T) of size |C(T)|.
        Only online, non-byzantine nodes can be committee members.
        """
        size = self.rng.integers(
            self.config.committee_min,
            self.config.committee_max + 1
        )
        exclude = set(exclude or [])
        n_byzantine = int(self.config.n_full_nodes * self.config.byzantine_fraction)
        byzantine_nodes = set(range(n_byzantine))  # first k nodes are byzantine

        candidates = [
            i for i in range(self.config.n_full_nodes)
            if i not in exclude
            and self.is_node_online(i)
            and i not in byzantine_nodes
        ]

        if len(candidates) < size:
            # Not enough online honest nodes — return what is available
            return candidates

        indices = self.rng.choice(len(candidates), size=size, replace=False)
        return [candidates[i] for i in indices]

    def send_message(self, src: int, dst: int) -> tuple[bool, float]:
        """
        Simulate sending a single message from src to dst.

        Returns:
            (success: bool, latency_ms: float)
            success=False if link is down or destination node is offline.
        """
        if not self.link_is_available():
            return False, 0.0
        if not self.is_node_online(dst):
            return False, 0.0
        return True, self.sample_latency()
