"""
Differential Privacy module for Federated Learning.
Implements Gaussian mechanism and privacy budget tracking (ε-δ DP).
"""
import numpy as np
from typing import List, Dict, Tuple
import math


class DifferentialPrivacy:
    """
    Implements (ε, δ)-differential privacy via the Gaussian mechanism.
    Tracks cumulative privacy budget across training rounds.
    """

    def __init__(self, epsilon: float = 1.0, delta: float = 1e-5, sensitivity: float = 1.0):
        self.epsilon = epsilon
        self.delta = delta
        self.sensitivity = sensitivity
        self.consumed_epsilon = 0.0
        self.consumed_delta = 0.0
        self.rounds_used = 0
        self.noise_history = []

    def compute_sigma(self) -> float:
        """Compute Gaussian noise standard deviation for given (ε, δ, sensitivity)."""
        if self.epsilon <= 0 or self.delta <= 0:
            return 0.0
        # Gaussian mechanism: σ = sensitivity * sqrt(2 * ln(1.25/δ)) / ε
        sigma = self.sensitivity * math.sqrt(2 * math.log(1.25 / self.delta)) / self.epsilon
        return sigma

    def add_noise_to_gradients(self, weights: List[np.ndarray], biases: List[np.ndarray]) -> Tuple[List, List]:
        """Add calibrated Gaussian noise to model weights/gradients."""
        sigma = self.compute_sigma()
        if sigma == 0:
            return weights, biases

        noisy_weights = []
        noisy_biases = []
        total_noise_norm = 0.0

        for w in weights:
            noise = np.random.normal(0, sigma, w.shape)
            total_noise_norm += np.linalg.norm(noise)
            noisy_weights.append(w + noise)

        for b in biases:
            noise = np.random.normal(0, sigma, b.shape)
            total_noise_norm += np.linalg.norm(noise)
            noisy_biases.append(b + noise)

        self.noise_history.append(float(total_noise_norm))
        return noisy_weights, noisy_biases

    def clip_gradients(self, weights: List[np.ndarray], biases: List[np.ndarray],
                       clip_norm: float = 1.0) -> Tuple[List, List]:
        """Gradient clipping (L2 norm clipping for DP-SGD)."""
        clipped_weights = []
        clipped_biases = []

        # Compute overall gradient norm
        total_norm = 0.0
        for w in weights:
            total_norm += np.sum(w ** 2)
        for b in biases:
            total_norm += np.sum(b ** 2)
        total_norm = math.sqrt(total_norm)

        scale = min(1.0, clip_norm / (total_norm + 1e-8))

        for w in weights:
            clipped_weights.append(w * scale)
        for b in biases:
            clipped_biases.append(b * scale)

        return clipped_weights, clipped_biases

    def update_privacy_budget(self, num_rounds: int = 1):
        """Track cumulative privacy cost using simple composition."""
        self.consumed_epsilon += self.epsilon * num_rounds
        self.consumed_delta += self.delta * num_rounds
        self.rounds_used += num_rounds

    def get_privacy_report(self) -> Dict:
        """Return current privacy accounting state."""
        budget_fraction = min(1.0, self.consumed_epsilon / max(self.epsilon * 100, 1))
        sigma = self.compute_sigma()
        return {
            "epsilon_per_round": self.epsilon,
            "delta": self.delta,
            "sigma": round(sigma, 4),
            "consumed_epsilon": round(self.consumed_epsilon, 4),
            "consumed_delta": self.consumed_delta,
            "rounds_used": self.rounds_used,
            "budget_fraction": round(budget_fraction * 100, 2),
            "privacy_level": self._classify_privacy_level(),
            "average_noise_norm": round(float(np.mean(self.noise_history)) if self.noise_history else 0.0, 4),
        }

    def _classify_privacy_level(self) -> str:
        if self.epsilon < 0.5:
            return "Very High"
        elif self.epsilon < 1.0:
            return "High"
        elif self.epsilon < 5.0:
            return "Moderate"
        elif self.epsilon < 10.0:
            return "Low"
        else:
            return "Minimal"

    def reset_budget(self):
        self.consumed_epsilon = 0.0
        self.consumed_delta = 0.0
        self.rounds_used = 0
        self.noise_history = []


class SecureAggregationSimulator:
    """
    Simulates secure aggregation protocol.
    In real FL, clients would use cryptographic secret sharing;
    here we simulate the concept with masking.
    """

    def __init__(self, num_clients: int):
        self.num_clients = num_clients
        self.masks = {}

    def generate_masks(self, weight_shapes: List[tuple]) -> List[Dict]:
        """Generate random masks that sum to zero across clients."""
        masks_per_client = []
        cumulative_masks_w = [np.zeros(s) for s in weight_shapes]

        for i in range(self.num_clients - 1):
            client_masks = []
            for j, shape in enumerate(weight_shapes):
                mask = np.random.normal(0, 0.01, shape)
                cumulative_masks_w[j] += mask
                client_masks.append(mask)
            masks_per_client.append(client_masks)

        # Last client gets the negation to ensure sum = 0
        last_masks = [-m for m in cumulative_masks_w]
        masks_per_client.append(last_masks)

        return masks_per_client

    def apply_mask(self, weights: List[np.ndarray], mask: List[np.ndarray]) -> List[np.ndarray]:
        return [w + m for w, m in zip(weights, mask)]

    def aggregate_masked(self, masked_updates: List[List[np.ndarray]]) -> List[np.ndarray]:
        """Aggregate masked updates; masks cancel out."""
        result = [np.zeros_like(u) for u in masked_updates[0]]
        for updates in masked_updates:
            for i, u in enumerate(updates):
                result[i] += u
        return [r / len(masked_updates) for r in result]
