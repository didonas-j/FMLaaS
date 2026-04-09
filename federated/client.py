"""
Simulated Federated Learning Clients (Data Owners).
Each client holds a private local dataset and performs local training
without sharing raw data. Supports non-IID data distributions.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
import time
import uuid

from federated.model import NeuralNetwork
from federated.privacy import DifferentialPrivacy


SECTOR_PROFILES = {
    "Healthcare": {
        "color": "#ef4444", "icon": "🏥",
        "description": "Patient health records & diagnostics",
        "data_bias": [0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05],
    },
    "Finance": {
        "color": "#f59e0b", "icon": "🏦",
        "description": "Transaction & risk modeling data",
        "data_bias": [0.05, 0.3, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05],
    },
    "Retail": {
        "color": "#10b981", "icon": "🛍️",
        "description": "Customer behavior & sales patterns",
        "data_bias": [0.05, 0.05, 0.3, 0.1, 0.1, 0.05, 0.1, 0.1, 0.1, 0.05],
    },
    "Telecom": {
        "color": "#3b82f6", "icon": "📡",
        "description": "Network usage & customer churn signals",
        "data_bias": [0.05, 0.05, 0.05, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05],
    },
    "Education": {
        "color": "#8b5cf6", "icon": "🎓",
        "description": "Student performance & learning data",
        "data_bias": [0.05, 0.05, 0.05, 0.05, 0.3, 0.1, 0.1, 0.1, 0.1, 0.1],
    },
    "Logistics": {
        "color": "#06b6d4", "icon": "🚚",
        "description": "Supply chain & routing optimization",
        "data_bias": [0.1, 0.05, 0.05, 0.05, 0.05, 0.3, 0.1, 0.1, 0.1, 0.1],
    },
    "Government": {
        "color": "#f97316", "icon": "🏛️",
        "description": "Public services & census data",
        "data_bias": [0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.3, 0.1, 0.1, 0.1],
    },
    "Insurance": {
        "color": "#ec4899", "icon": "🛡️",
        "description": "Claims & actuarial risk data",
        "data_bias": [0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05, 0.3, 0.1, 0.1],
    },
}

CLIENT_NAMES = [
    "Alpha Node", "Beta Node", "Gamma Node", "Delta Node",
    "Epsilon Node", "Zeta Node", "Eta Node", "Theta Node",
]


def generate_synthetic_dataset(
    num_samples: int,
    num_features: int,
    num_classes: int,
    class_distribution: Optional[List[float]] = None,
    noise_level: float = 0.1,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a synthetic classification dataset with optional class imbalance
    to simulate non-IID (heterogeneous) data across clients.
    """
    if seed is not None:
        np.random.seed(seed)

    if class_distribution is None:
        class_distribution = [1.0 / num_classes] * num_classes

    # Normalize
    total = sum(class_distribution[:num_classes])
    dist = [d / total for d in class_distribution[:num_classes]]

    X_list, y_list = [], []
    class_centers = np.random.randn(num_classes, num_features) * 2

    for cls in range(num_classes):
        n = max(1, int(num_samples * dist[cls]))
        X_cls = class_centers[cls] + np.random.randn(n, num_features) * (1 + noise_level)
        X_list.append(X_cls)
        y_list.extend([cls] * n)

    X = np.vstack(X_list)
    y = np.array(y_list)

    # Shuffle
    idx = np.random.permutation(len(y))
    X, y = X[idx], y[idx]

    # One-hot encode
    y_onehot = np.zeros((len(y), num_classes))
    y_onehot[np.arange(len(y)), y] = 1

    # Normalize features
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

    return X.astype(np.float32), y_onehot.astype(np.float32)


class FederatedClient:
    """
    Represents a data owner / participant in the federated learning system.
    Performs local training on private data without exposing raw data.
    """

    def __init__(
        self,
        client_id: str,
        name: str,
        sector: str,
        num_samples: int,
        num_features: int,
        num_classes: int,
        layer_sizes: List[int],
        local_epochs: int = 3,
        local_lr: float = 0.01,
        privacy_enabled: bool = True,
        epsilon: float = 1.0,
        delta: float = 1e-5,
        noise_level: float = 0.15,
        seed: Optional[int] = None,
    ):
        self.client_id = client_id
        self.name = name
        self.sector = sector
        self.num_samples = num_samples
        self.num_features = num_features
        self.num_classes = num_classes
        self.local_epochs = local_epochs
        self.local_lr = local_lr
        self.privacy_enabled = privacy_enabled
        self.active = True
        self.joined_at = time.time()
        self.seed = seed

        # Local data (never shared)
        sector_profile = SECTOR_PROFILES.get(sector, {})
        data_bias = sector_profile.get("data_bias", None)
        self.X_train, self.y_train = generate_synthetic_dataset(
            num_samples, num_features, num_classes,
            class_distribution=data_bias,
            noise_level=noise_level,
            seed=seed,
        )

        # Hold-out test set
        self.X_test, self.y_test = generate_synthetic_dataset(
            max(50, num_samples // 5), num_features, num_classes,
            class_distribution=data_bias,
            noise_level=noise_level,
            seed=(seed + 999) if seed else None,
        )

        # Local model (copy of global, updated locally)
        self.local_model = NeuralNetwork(layer_sizes, learning_rate=local_lr)

        # Privacy engine
        self.dp = DifferentialPrivacy(epsilon=epsilon, delta=delta, sensitivity=1.0)

        # Training history
        self.training_history: List[Dict] = []
        self.round_metrics: List[Dict] = []
        self.total_rounds = 0
        self.total_compute_time = 0.0

    def receive_global_model(self, global_weights: Dict):
        """Download and load global model weights."""
        self.local_model.set_weights(global_weights)

    def local_train(self, batch_size: int = 32) -> Dict:
        """
        Perform local training on private data.
        Returns model update (weights) — NOT raw data.
        """
        start_time = time.time()

        losses = []
        n = len(self.X_train)

        for epoch in range(self.local_epochs):
            # Mini-batch SGD
            indices = np.random.permutation(n)
            epoch_loss = 0.0
            num_batches = 0

            for start in range(0, n, batch_size):
                batch_idx = indices[start:start + batch_size]
                X_batch = self.X_train[batch_idx]
                y_batch = self.y_train[batch_idx]
                loss = self.local_model.train_step(X_batch, y_batch)
                epoch_loss += loss
                num_batches += 1

            avg_loss = epoch_loss / max(num_batches, 1)
            losses.append(avg_loss)

        # Evaluate locally
        metrics = self.local_model.evaluate(self.X_test, self.y_test)
        compute_time = time.time() - start_time

        # Apply differential privacy to weights before sending
        weights = [w.copy() for w in self.local_model.weights]
        biases = [b.copy() for b in self.local_model.biases]

        gradient_norm = float(np.sqrt(sum(np.sum(w**2) for w in weights)))

        if self.privacy_enabled:
            # Clip then add noise (DP-SGD style)
            weights, biases = self.dp.clip_gradients(weights, biases, clip_norm=1.0)
            weights, biases = self.dp.add_noise_to_gradients(weights, biases)
            self.dp.update_privacy_budget(num_rounds=1)

        self.total_rounds += 1
        self.total_compute_time += compute_time

        round_metric = {
            "round": self.total_rounds,
            "loss": round(float(np.mean(losses)), 4),
            "accuracy": round(metrics.get("accuracy", 0.0), 4),
            "compute_time": round(compute_time, 3),
            "privacy": self.dp.get_privacy_report() if self.privacy_enabled else None,
            "gradient_norm": round(gradient_norm, 4),
            "timestamp": time.time(),
        }
        self.round_metrics.append(round_metric)
        self.training_history.append(round_metric)

        return {
            "client_id": self.client_id,
            "weights": {
                "weights": [w.tolist() for w in weights],
                "biases": [b.tolist() for b in biases],
                "layer_sizes": self.local_model.layer_sizes,
                "task": self.local_model.task,
            },
            "num_samples": self.num_samples,
            "metrics": round_metric,
        }

    def get_status(self) -> Dict:
        """Return client metadata and training stats."""
        sector_profile = SECTOR_PROFILES.get(self.sector, {})
        last_round = self.round_metrics[-1] if self.round_metrics else None
        return {
            "client_id": self.client_id,
            "name": self.name,
            "sector": self.sector,
            "icon": sector_profile.get("icon", "🖥️"),
            "color": sector_profile.get("color", "#6366f1"),
            "description": sector_profile.get("description", ""),
            "num_samples": self.num_samples,
            "active": self.active,
            "total_rounds": self.total_rounds,
            "privacy_enabled": self.privacy_enabled,
            "last_accuracy": last_round["accuracy"] if last_round else None,
            "last_loss": last_round["loss"] if last_round else None,
            "total_compute_time": round(self.total_compute_time, 2),
            "privacy_report": self.dp.get_privacy_report() if self.privacy_enabled else None,
            "joined_at": self.joined_at,
        }


def create_default_clients(
    num_features: int, num_classes: int, layer_sizes: List[int],
    privacy_enabled: bool = True, epsilon: float = 1.0,
) -> List[FederatedClient]:
    """Create a default set of 6 simulated clients with diverse profiles."""
    configs = [
        ("Healthcare", 1200, 0.12),
        ("Finance",    950,  0.18),
        ("Retail",     800,  0.20),
        ("Telecom",    1100, 0.15),
        ("Education",  700,  0.10),
        ("Logistics",  900,  0.22),
    ]

    clients = []
    for i, (sector, n_samples, noise) in enumerate(configs):
        cid = str(uuid.uuid4())[:8]
        client = FederatedClient(
            client_id=cid,
            name=CLIENT_NAMES[i],
            sector=sector,
            num_samples=n_samples,
            num_features=num_features,
            num_classes=num_classes,
            layer_sizes=layer_sizes,
            local_epochs=3,
            local_lr=0.01,
            privacy_enabled=privacy_enabled,
            epsilon=epsilon,
            delta=1e-5,
            noise_level=noise,
            seed=42 + i * 13,
        )
        clients.append(client)

    return clients
