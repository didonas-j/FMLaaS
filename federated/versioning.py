"""
Model Registry and Versioning for the FMLaaS Platform.
Tracks all global model versions, metrics, and deployment status.
"""
import json
import time
import uuid
import os
import copy
from typing import Dict, List, Optional


REGISTRY_FILE = "model_registry.json"

DEPLOY_ENVIRONMENTS = ["Staging", "Production", "Edge", "Research"]


class ModelVersion:
    """Represents a single version of the global federated model."""

    def __init__(
        self,
        version_id: str,
        round_number: int,
        weights: Dict,
        metrics: Dict,
        aggregation_algo: str,
        participating_clients: List[str],
        privacy_report: Dict,
    ):
        self.version_id = version_id
        self.round_number = round_number
        self.weights = weights
        self.metrics = metrics
        self.aggregation_algo = aggregation_algo
        self.participating_clients = participating_clients
        self.privacy_report = privacy_report
        self.created_at = time.time()
        self.deployed_to: Optional[str] = None
        self.deployed_at: Optional[float] = None
        self.tags: List[str] = []
        self.notes: str = ""

    def to_dict(self) -> Dict:
        return {
            "version_id": self.version_id,
            "round_number": self.round_number,
            "metrics": self.metrics,
            "aggregation_algo": self.aggregation_algo,
            "participating_clients": self.participating_clients,
            "privacy_report": self.privacy_report,
            "created_at": self.created_at,
            "deployed_to": self.deployed_to,
            "deployed_at": self.deployed_at,
            "tags": self.tags,
            "notes": self.notes,
        }


class ModelRegistry:
    """
    Central registry for all versions of the global federated model.
    Manages versioning, deployment, promotion, and rollback.
    """

    def __init__(self):
        self.versions: List[ModelVersion] = []
        self.current_version_id: Optional[str] = None
        self.deployed_versions: Dict[str, str] = {}  # env -> version_id
        self.total_rounds = 0

    def register_version(
        self,
        round_number: int,
        weights: Dict,
        metrics: Dict,
        aggregation_algo: str,
        participating_clients: List[str],
        privacy_report: Dict,
    ) -> ModelVersion:
        """Register a new model version after each federated round."""
        version_id = f"v{round_number}.{str(uuid.uuid4())[:4]}"
        version = ModelVersion(
            version_id=version_id,
            round_number=round_number,
            weights=copy.deepcopy(weights),
            metrics=metrics,
            aggregation_algo=aggregation_algo,
            participating_clients=participating_clients,
            privacy_report=privacy_report,
        )

        # Auto-tag based on accuracy
        acc = metrics.get("accuracy", 0)
        if acc > 0.90:
            version.tags.append("high-accuracy")
        elif acc > 0.80:
            version.tags.append("good")
        elif acc > 0.70:
            version.tags.append("moderate")

        self.versions.append(version)
        self.current_version_id = version_id
        self.total_rounds = round_number
        return version

    def get_version(self, version_id: str) -> Optional[ModelVersion]:
        for v in self.versions:
            if v.version_id == version_id:
                return v
        return None

    def get_latest(self) -> Optional[ModelVersion]:
        return self.versions[-1] if self.versions else None

    def deploy(self, version_id: str, environment: str) -> bool:
        """Deploy a specific model version to an environment."""
        version = self.get_version(version_id)
        if not version:
            return False
        version.deployed_to = environment
        version.deployed_at = time.time()
        self.deployed_versions[environment] = version_id
        return True

    def rollback(self, environment: str, steps: int = 1) -> Optional[str]:
        """Roll back deployment to a previous version."""
        deployed_versions = [v for v in self.versions if v.deployed_to == environment]
        if len(deployed_versions) < steps + 1:
            # Fallback to any available version
            if self.versions:
                target = self.versions[-min(steps + 1, len(self.versions))]
                target.deployed_to = environment
                target.deployed_at = time.time()
                self.deployed_versions[environment] = target.version_id
                return target.version_id
            return None

        target = deployed_versions[-(steps + 1)]
        target.deployed_to = environment
        target.deployed_at = time.time()
        self.deployed_versions[environment] = target.version_id
        return target.version_id

    def get_best_version(self, metric: str = "accuracy") -> Optional[ModelVersion]:
        """Return the version with highest accuracy."""
        if not self.versions:
            return None
        return max(self.versions, key=lambda v: v.metrics.get(metric, 0))

    def list_versions(self) -> List[Dict]:
        """Serialized summary of all registered versions."""
        result = []
        for v in reversed(self.versions):
            d = v.to_dict()
            d["is_current"] = v.version_id == self.current_version_id
            d["is_best"] = v.version_id == (self.get_best_version().version_id if self.get_best_version() else None)
            result.append(d)
        return result

    def get_metrics_history(self) -> List[Dict]:
        """Return metric progression across all rounds."""
        history = []
        for v in self.versions:
            history.append({
                "round": v.round_number,
                "version_id": v.version_id,
                **v.metrics,
                "timestamp": v.created_at,
            })
        return history

    def get_summary(self) -> Dict:
        best = self.get_best_version()
        latest = self.get_latest()
        return {
            "total_versions": len(self.versions),
            "total_rounds": self.total_rounds,
            "current_version": self.current_version_id,
            "best_version": best.version_id if best else None,
            "best_accuracy": round(best.metrics.get("accuracy", 0), 4) if best else 0,
            "latest_accuracy": round(latest.metrics.get("accuracy", 0), 4) if latest else 0,
            "deployed_versions": self.deployed_versions,
        }
