"""
Federated Learning Server / Orchestrator.
Manages the global model, coordinates training rounds,
aggregates client updates, and tracks the full MLOps lifecycle.
"""
import numpy as np
import time
import threading
from typing import Dict, List, Optional, Callable

from federated.model import NeuralNetwork
from federated.client import FederatedClient, create_default_clients
from federated.aggregation import AGGREGATION_ALGORITHMS, detect_byzantine_updates, compute_model_divergence
from federated.privacy import DifferentialPrivacy
from federated.versioning import ModelRegistry


# Default architecture: input(20) → hidden(64) → hidden(32) → output(10)
DEFAULT_LAYER_SIZES = [20, 64, 32, 10]
NUM_FEATURES = 20
NUM_CLASSES = 10


class FederatedServer:
    """
    Central FL Orchestrator.
    Manages the global model, client coordination, and aggregation.
    """

    def __init__(self):
        self.num_features = NUM_FEATURES
        self.num_classes = NUM_CLASSES
        self.layer_sizes = DEFAULT_LAYER_SIZES

        # Global model
        self.global_model = NeuralNetwork(self.layer_sizes, learning_rate=0.01)

        # Clients
        self.clients: List[FederatedClient] = []

        # Model registry
        self.registry = ModelRegistry()

        # Training state
        self.current_round = 0
        self.max_rounds = 20
        self.is_training = False
        self.training_paused = False
        self.training_thread: Optional[threading.Thread] = None

        # Configuration
        self.aggregation_algo = "fedavg"
        self.client_fraction = 1.0   # fraction of clients per round
        self.privacy_enabled = True
        self.epsilon = 1.0
        self.byzantine_detection = True

        # Metrics
        self.round_logs: List[Dict] = []
        self.global_metrics_history: List[Dict] = []
        self.events: List[Dict] = []
        self.total_bytes_communicated = 0

        # SocketIO emit callback
        self._emit_fn: Optional[Callable] = None

        # Initialize default clients
        self._setup_default_clients()

    def _setup_default_clients(self):
        self.clients = create_default_clients(
            num_features=self.num_features,
            num_classes=self.num_classes,
            layer_sizes=self.layer_sizes,
            privacy_enabled=self.privacy_enabled,
            epsilon=self.epsilon,
        )
        self._log_event("system", "Platform initialized with 6 federated clients.")

    def set_emit_fn(self, fn: Callable):
        self._emit_fn = fn

    def _emit(self, event: str, data: Dict):
        if self._emit_fn:
            self._emit_fn(event, data)

    def _log_event(self, level: str, message: str, data: Optional[Dict] = None):
        event = {
            "level": level,
            "message": message,
            "timestamp": time.time(),
            "data": data or {},
        }
        self.events.append(event)
        if len(self.events) > 200:
            self.events = self.events[-200:]

    def get_active_clients(self) -> List[FederatedClient]:
        return [c for c in self.clients if c.active]

    def select_clients_for_round(self) -> List[FederatedClient]:
        """Select subset of active clients for this round."""
        active = self.get_active_clients()
        k = max(1, int(len(active) * self.client_fraction))
        selected_idx = np.random.choice(len(active), k, replace=False)
        return [active[i] for i in selected_idx]

    def _estimate_model_size_bytes(self) -> int:
        """Rough estimate of model weight payload in bytes."""
        total_params = self.global_model.count_parameters()
        return total_params * 4  # float32 = 4 bytes

    def run_round(self) -> Dict:
        """Execute a single federated learning round."""
        round_start = time.time()
        self.current_round += 1
        round_num = self.current_round

        self._log_event("info", f"Starting Round {round_num}")
        self._emit("round_started", {"round": round_num})

        # 1. Select clients
        selected_clients = self.select_clients_for_round()
        selected_ids = [c.client_id for c in selected_clients]

        # 2. Broadcast global model to selected clients
        global_weights = self.global_model.get_weights()
        model_bytes = self._estimate_model_size_bytes()
        self.total_bytes_communicated += model_bytes * len(selected_clients)

        client_updates = []
        client_round_metrics = []

        for client in selected_clients:
            client.receive_global_model(global_weights)
            update = client.local_train(batch_size=32)
            client_updates.append(update)
            client_round_metrics.append({
                "client_id": client.client_id,
                "name": client.name,
                "sector": client.sector,
                **update["metrics"],
            })
            self._emit("client_update", {
                "round": round_num,
                "client_id": client.client_id,
                "metrics": update["metrics"],
            })

        # 3. Byzantine detection
        byzantine_indices = []
        if self.byzantine_detection and len(client_updates) >= 3:
            byzantine_indices = detect_byzantine_updates(client_updates)
            if byzantine_indices:
                self._log_event("warning", f"Round {round_num}: Detected {len(byzantine_indices)} suspicious update(s). Excluding.")
                client_updates = [u for i, u in enumerate(client_updates) if i not in byzantine_indices]

        # 4. Aggregate
        algo = AGGREGATION_ALGORITHMS.get(self.aggregation_algo, AGGREGATION_ALGORITHMS["fedavg"])
        new_weights = algo["fn"](client_updates, global_weights)

        # 5. Compute model divergence before update
        divergence = compute_model_divergence(global_weights, new_weights)

        # 6. Update global model
        prev_weights = self.global_model.get_weights()
        self.global_model.set_weights(new_weights)

        # 7. Evaluate global model on a test set
        X_test, y_test = self._get_global_test_set()
        global_metrics = self.global_model.evaluate(X_test, y_test)
        global_metrics["divergence"] = round(divergence, 4)
        global_metrics["round"] = round_num
        global_metrics["Byzantine_excluded"] = len(byzantine_indices)

        # 8. Register version in model registry
        privacy_reports = [c.dp.get_privacy_report() for c in selected_clients if c.privacy_enabled]
        avg_epsilon = float(np.mean([r["consumed_epsilon"] for r in privacy_reports])) if privacy_reports else 0.0
        aggregate_privacy = {
            "average_consumed_epsilon": round(avg_epsilon, 4),
            "privacy_enabled": self.privacy_enabled,
            "num_clients": len(selected_clients),
        }

        version = self.registry.register_version(
            round_number=round_num,
            weights=new_weights,
            metrics={k: round(v, 4) if isinstance(v, float) else v for k, v in global_metrics.items()},
            aggregation_algo=self.aggregation_algo,
            participating_clients=selected_ids,
            privacy_report=aggregate_privacy,
        )

        # Communication cost (upload from clients)
        self.total_bytes_communicated += model_bytes * len(selected_clients)

        round_time = time.time() - round_start
        round_log = {
            "round": round_num,
            "version_id": version.version_id,
            "selected_clients": len(selected_clients),
            "byzantine_excluded": len(byzantine_indices),
            "global_accuracy": round(global_metrics.get("accuracy", 0), 4),
            "global_loss": round(global_metrics.get("loss", 0), 4),
            "divergence": round(divergence, 4),
            "round_time": round(round_time, 2),
            "client_metrics": client_round_metrics,
            "timestamp": time.time(),
        }
        self.round_logs.append(round_log)
        self.global_metrics_history.append({
            "round": round_num,
            "accuracy": round(global_metrics.get("accuracy", 0), 4),
            "loss": round(global_metrics.get("loss", 0), 4),
        })

        self._log_event("success",
            f"Round {round_num} complete — Accuracy: {global_metrics.get('accuracy', 0):.2%}, "
            f"Loss: {global_metrics.get('loss', 0):.4f}, Time: {round_time:.2f}s"
        )
        self._emit("round_complete", round_log)

        return round_log

    def _get_global_test_set(self):
        """Aggregate test data across all clients for global evaluation."""
        X_parts, y_parts = [], []
        for c in self.clients:
            X_parts.append(c.X_test[:20])
            y_parts.append(c.y_test[:20])
        return np.vstack(X_parts), np.vstack(y_parts)

    def start_training(self, max_rounds: int = 20, delay: float = 1.5):
        """Launch federated training in a background thread."""
        if self.is_training:
            return {"error": "Training already in progress"}

        self.max_rounds = max_rounds
        self.is_training = True
        self.training_paused = False

        def training_loop():
            for _ in range(max_rounds):
                if not self.is_training:
                    break
                while self.training_paused:
                    time.sleep(0.5)
                    if not self.is_training:
                        break
                if not self.is_training:
                    break

                try:
                    round_log = self.run_round()
                except Exception as e:
                    self._log_event("error", f"Round failed: {str(e)}")
                    self._emit("error", {"message": str(e)})

                time.sleep(delay)

            self.is_training = False
            self._log_event("success", f"Training complete after {self.current_round} rounds.")
            self._emit("training_complete", self.registry.get_summary())

        self.training_thread = threading.Thread(target=training_loop, daemon=True)
        self.training_thread.start()
        return {"status": "started", "max_rounds": max_rounds}

    def pause_training(self):
        self.training_paused = True
        self._log_event("info", "Training paused.")
        return {"status": "paused"}

    def resume_training(self):
        self.training_paused = False
        self._log_event("info", "Training resumed.")
        return {"status": "resumed"}

    def stop_training(self):
        self.is_training = False
        self.training_paused = False
        self._log_event("warning", "Training stopped by user.")
        return {"status": "stopped"}

    def reset(self):
        """Full reset — reinitialize global model and clients."""
        self.stop_training()
        time.sleep(0.5)
        self.global_model = NeuralNetwork(self.layer_sizes, learning_rate=0.01)
        self.current_round = 0
        self.round_logs = []
        self.global_metrics_history = []
        self.total_bytes_communicated = 0
        self.registry = ModelRegistry()
        self._setup_default_clients()
        self._log_event("info", "Platform reset complete.")
        return {"status": "reset"}

    def configure(self, config: Dict) -> Dict:
        """Update training configuration."""
        if "aggregation_algo" in config and config["aggregation_algo"] in AGGREGATION_ALGORITHMS:
            self.aggregation_algo = config["aggregation_algo"]
        if "client_fraction" in config:
            self.client_fraction = max(0.1, min(1.0, float(config["client_fraction"])))
        if "privacy_enabled" in config:
            self.privacy_enabled = bool(config["privacy_enabled"])
        if "epsilon" in config:
            self.epsilon = max(0.01, float(config["epsilon"]))
        if "byzantine_detection" in config:
            self.byzantine_detection = bool(config["byzantine_detection"])
        self._log_event("info", f"Configuration updated: {config}")
        return self.get_config()

    def get_config(self) -> Dict:
        return {
            "aggregation_algo": self.aggregation_algo,
            "client_fraction": self.client_fraction,
            "privacy_enabled": self.privacy_enabled,
            "epsilon": self.epsilon,
            "byzantine_detection": self.byzantine_detection,
            "max_rounds": self.max_rounds,
            "current_round": self.current_round,
        }

    def toggle_client(self, client_id: str) -> Dict:
        for c in self.clients:
            if c.client_id == client_id:
                c.active = not c.active
                status = "activated" if c.active else "deactivated"
                self._log_event("info", f"Client {c.name} ({c.sector}) {status}.")
                return {"client_id": client_id, "active": c.active}
        return {"error": "Client not found"}

    def get_dashboard_data(self) -> Dict:
        """Single endpoint for all dashboard data."""
        active_clients = self.get_active_clients()
        total_samples = sum(c.num_samples for c in active_clients)
        registry_summary = self.registry.get_summary()
        latest_round = self.round_logs[-1] if self.round_logs else None

        return {
            "status": {
                "is_training": self.is_training,
                "training_paused": self.training_paused,
                "current_round": self.current_round,
                "max_rounds": self.max_rounds,
                "progress": round(self.current_round / max(self.max_rounds, 1) * 100, 1),
            },
            "global_model": {
                "accuracy": registry_summary.get("latest_accuracy", 0),
                "best_accuracy": registry_summary.get("best_accuracy", 0),
                "total_params": self.global_model.count_parameters(),
                "layer_sizes": self.layer_sizes,
                "version": registry_summary.get("current_version"),
            },
            "clients": {
                "total": len(self.clients),
                "active": len(active_clients),
                "total_samples": total_samples,
                "list": [c.get_status() for c in self.clients],
            },
            "training": {
                "round_logs": self.round_logs[-20:],
                "metrics_history": self.global_metrics_history,
                "aggregation_algo": self.aggregation_algo,
                "total_bytes_communicated": self.total_bytes_communicated,
                "events": self.events[-30:],
            },
            "registry": {
                **registry_summary,
                "versions": self.registry.list_versions()[:10],
                "metrics_history": self.registry.get_metrics_history(),
            },
            "config": self.get_config(),
        }
