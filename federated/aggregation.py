"""
Federated aggregation algorithms.
Implements FedAvg, FedProx, and weighted averaging strategies.
"""
import numpy as np
from typing import List, Dict, Tuple, Optional


def fedavg(client_updates: List[Dict], global_weights: Dict) -> Dict:
    """
    Federated Averaging (McMahan et al., 2017).
    Aggregates client model updates weighted by their dataset sizes.
    """
    total_samples = sum(u["num_samples"] for u in client_updates)
    if total_samples == 0:
        return global_weights

    num_layers = len(global_weights["weights"])
    agg_weights = [np.zeros_like(np.array(global_weights["weights"][i])) for i in range(num_layers)]
    agg_biases = [np.zeros_like(np.array(global_weights["biases"][i])) for i in range(num_layers)]

    for update in client_updates:
        weight_fraction = update["num_samples"] / total_samples
        for i in range(num_layers):
            w = np.array(update["weights"]["weights"][i])
            b = np.array(update["weights"]["biases"][i])
            agg_weights[i] += weight_fraction * w
            agg_biases[i] += weight_fraction * b

    return {
        "weights": [w.tolist() for w in agg_weights],
        "biases": [b.tolist() for b in agg_biases],
        "layer_sizes": global_weights["layer_sizes"],
        "task": global_weights["task"],
    }


def fedprox(client_updates: List[Dict], global_weights: Dict, mu: float = 0.01) -> Dict:
    """
    FedProx aggregation with proximal term to handle heterogeneous data.
    Similar to FedAvg but with regularization toward global model.
    """
    # First do FedAvg aggregation
    agg = fedavg(client_updates, global_weights)

    # Apply mild proximal correction
    num_layers = len(global_weights["weights"])
    prox_weights = []
    prox_biases = []

    for i in range(num_layers):
        g_w = np.array(global_weights["weights"][i])
        a_w = np.array(agg["weights"][i])
        # Blend aggregated with global (proximal regularization effect)
        prox_weights.append(((1 - mu) * a_w + mu * g_w).tolist())

        g_b = np.array(global_weights["biases"][i])
        a_b = np.array(agg["biases"][i])
        prox_biases.append(((1 - mu) * a_b + mu * g_b).tolist())

    return {
        "weights": prox_weights,
        "biases": prox_biases,
        "layer_sizes": global_weights["layer_sizes"],
        "task": global_weights["task"],
    }


def scaffold_correction(client_updates: List[Dict], global_weights: Dict,
                        server_controls: Optional[List] = None) -> Dict:
    """
    Simplified SCAFFOLD-style aggregation to reduce client drift.
    Applies variance reduction via control variates concept.
    """
    agg = fedavg(client_updates, global_weights)

    # Compute variance across client updates and adjust
    num_layers = len(global_weights["weights"])
    corrected_weights = []
    corrected_biases = []

    for i in range(num_layers):
        client_ws = [np.array(u["weights"]["weights"][i]) for u in client_updates]
        mean_w = np.mean(client_ws, axis=0)
        variance_w = np.var(client_ws, axis=0)
        # Correction: bias toward low-variance regions
        correction = 0.1 * variance_w * (mean_w - np.array(global_weights["weights"][i]))
        corrected_weights.append((np.array(agg["weights"][i]) - correction).tolist())

        client_bs = [np.array(u["weights"]["biases"][i]) for u in client_updates]
        mean_b = np.mean(client_bs, axis=0)
        variance_b = np.var(client_bs, axis=0)
        correction_b = 0.1 * variance_b * (mean_b - np.array(global_weights["biases"][i]))
        corrected_biases.append((np.array(agg["biases"][i]) - correction_b).tolist())

    return {
        "weights": corrected_weights,
        "biases": corrected_biases,
        "layer_sizes": global_weights["layer_sizes"],
        "task": global_weights["task"],
    }


def compute_model_divergence(weights_a: Dict, weights_b: Dict) -> float:
    """Compute L2 distance between two model weight dicts."""
    total_dist = 0.0
    for wa, wb in zip(weights_a["weights"], weights_b["weights"]):
        total_dist += np.sum((np.array(wa) - np.array(wb)) ** 2)
    return float(np.sqrt(total_dist))


def detect_byzantine_updates(client_updates: List[Dict], threshold: float = 2.0) -> List[int]:
    """
    Simple anomaly detection: flag clients whose updates deviate 
    significantly from the median (Byzantine fault tolerance simulation).
    """
    if len(client_updates) < 3:
        return []

    norms = []
    for update in client_updates:
        total_norm = 0.0
        for w in update["weights"]["weights"]:
            total_norm += np.sum(np.array(w) ** 2)
        norms.append(np.sqrt(total_norm))

    norms = np.array(norms)
    median = np.median(norms)
    mad = np.median(np.abs(norms - median))

    byzantine_indices = []
    for i, norm in enumerate(norms):
        if mad > 0 and abs(norm - median) / mad > threshold:
            byzantine_indices.append(i)

    return byzantine_indices


AGGREGATION_ALGORITHMS = {
    "fedavg": {"fn": fedavg, "name": "FedAvg", "desc": "Federated Averaging (McMahan et al., 2017)"},
    "fedprox": {"fn": fedprox, "name": "FedProx", "desc": "Federated Optimization with Proximal Term"},
    "scaffold": {"fn": scaffold_correction, "name": "SCAFFOLD", "desc": "Stochastic Controlled Averaging"},
}
