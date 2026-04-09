"""
FMLaaS Platform — Main Flask Application
Exposes REST API + WebSocket endpoints for the frontend dashboard.
"""
import time
from flask import Flask, jsonify, request, render_template, send_from_directory
from flask_socketio import SocketIO, emit
from flask_cors import CORS

from federated.server import FederatedServer
from federated.versioning import DEPLOY_ENVIRONMENTS
from federated.aggregation import AGGREGATION_ALGORITHMS

app = Flask(__name__)
app.config["SECRET_KEY"] = "fmlaas-secret-2024"
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Global FL server instance
fl_server = FederatedServer()

# Wire up real-time emit
def emit_to_client(event: str, data: dict):
    socketio.emit(event, data)

fl_server.set_emit_fn(emit_to_client)


# ─────────────────────────────────────────────────────────────────────────────
# Frontend
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/favicon.ico")
def favicon():
    return send_from_directory("static", "favicon.ico", mimetype="image/x-icon")


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/dashboard", methods=["GET"])
def get_dashboard():
    return jsonify(fl_server.get_dashboard_data())


@app.route("/api/config", methods=["GET", "POST"])
def config():
    if request.method == "POST":
        data = request.get_json() or {}
        result = fl_server.configure(data)
        return jsonify(result)
    return jsonify(fl_server.get_config())


# ─────────────────────────────────────────────────────────────────────────────
# Training Control
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/training/start", methods=["POST"])
def start_training():
    data = request.get_json() or {}
    max_rounds = int(data.get("max_rounds", 20))
    delay = float(data.get("delay", 1.5))
    result = fl_server.start_training(max_rounds=max_rounds, delay=delay)
    return jsonify(result)


@app.route("/api/training/pause", methods=["POST"])
def pause_training():
    return jsonify(fl_server.pause_training())


@app.route("/api/training/resume", methods=["POST"])
def resume_training():
    return jsonify(fl_server.resume_training())


@app.route("/api/training/stop", methods=["POST"])
def stop_training():
    return jsonify(fl_server.stop_training())


@app.route("/api/training/reset", methods=["POST"])
def reset():
    return jsonify(fl_server.reset())


@app.route("/api/training/run-round", methods=["POST"])
def run_single_round():
    """Manually trigger exactly one federated round."""
    if fl_server.is_training:
        return jsonify({"error": "Auto-training in progress"}), 400
    try:
        result = fl_server.run_round()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# Clients API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/clients", methods=["GET"])
def get_clients():
    return jsonify([c.get_status() for c in fl_server.clients])


@app.route("/api/clients/<client_id>/toggle", methods=["POST"])
def toggle_client(client_id: str):
    return jsonify(fl_server.toggle_client(client_id))


@app.route("/api/clients/<client_id>/history", methods=["GET"])
def client_history(client_id: str):
    for c in fl_server.clients:
        if c.client_id == client_id:
            return jsonify({
                "client_id": client_id,
                "name": c.name,
                "history": c.round_metrics
            })
    return jsonify({"error": "Not found"}), 404


# ─────────────────────────────────────────────────────────────────────────────
# Model Registry API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/registry", methods=["GET"])
def get_registry():
    return jsonify({
        "summary": fl_server.registry.get_summary(),
        "versions": fl_server.registry.list_versions(),
        "metrics_history": fl_server.registry.get_metrics_history(),
        "environments": DEPLOY_ENVIRONMENTS,
    })


@app.route("/api/registry/deploy", methods=["POST"])
def deploy_model():
    data = request.get_json() or {}
    version_id = data.get("version_id")
    environment = data.get("environment", "Staging")
    if not version_id:
        latest = fl_server.registry.get_latest()
        if not latest:
            return jsonify({"error": "No models available"}), 400
        version_id = latest.version_id

    success = fl_server.registry.deploy(version_id, environment)
    if success:
        fl_server._log_event("success", f"Model {version_id} deployed to {environment}.")
        return jsonify({"status": "deployed", "version_id": version_id, "environment": environment})
    return jsonify({"error": "Version not found"}), 404


@app.route("/api/registry/rollback", methods=["POST"])
def rollback_model():
    data = request.get_json() or {}
    environment = data.get("environment", "Production")
    steps = int(data.get("steps", 1))
    version_id = fl_server.registry.rollback(environment, steps)
    if version_id:
        fl_server._log_event("warning", f"Rollback to {version_id} in {environment}.")
        return jsonify({"status": "rolled_back", "version_id": version_id, "environment": environment})
    return jsonify({"error": "Rollback failed"}), 400


# ─────────────────────────────────────────────────────────────────────────────
# Privacy API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/privacy", methods=["GET"])
def get_privacy():
    reports = []
    for c in fl_server.clients:
        report = c.dp.get_privacy_report()
        report["client_name"] = c.name
        report["client_id"] = c.client_id
        report["sector"] = c.sector
        reports.append(report)
    return jsonify({
        "client_reports": reports,
        "global_config": {
            "privacy_enabled": fl_server.privacy_enabled,
            "epsilon": fl_server.epsilon,
            "delta": 1e-5,
        }
    })


# ─────────────────────────────────────────────────────────────────────────────
# Misc API
# ─────────────────────────────────────────────────────────────────────────────
@app.route("/api/algorithms", methods=["GET"])
def get_algorithms():
    return jsonify([
        {"id": k, "name": v["name"], "description": v["desc"]}
        for k, v in AGGREGATION_ALGORITHMS.items()
    ])


@app.route("/api/events", methods=["GET"])
def get_events():
    limit = int(request.args.get("limit", 50))
    return jsonify(fl_server.events[-limit:])


@app.route("/api/predict", methods=["POST"])
def predict():
    """Inference endpoint using the current global model."""
    data = request.get_json() or {}
    features = data.get("features")
    if not features:
        return jsonify({"error": "No features provided"}), 400
    import numpy as np
    X = np.array(features, dtype=np.float32).reshape(1, -1)
    if X.shape[1] != fl_server.num_features:
        return jsonify({"error": f"Expected {fl_server.num_features} features"}), 400
    output, _ = fl_server.global_model.forward(X)
    pred_class = int(np.argmax(output))
    confidence = float(np.max(output))
    return jsonify({
        "predicted_class": pred_class,
        "confidence": round(confidence, 4),
        "probabilities": output[0].tolist(),
        "model_version": fl_server.registry.current_version_id,
    })


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket Events
# ─────────────────────────────────────────────────────────────────────────────
@socketio.on("connect")
def on_connect():
    emit("connected", {"message": "Connected to FMLaaS Platform", "timestamp": time.time()})
    emit("dashboard_data", fl_server.get_dashboard_data())


@socketio.on("request_update")
def on_request_update():
    emit("dashboard_data", fl_server.get_dashboard_data())


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  FMLaaS Platform — Federated Machine Learning as a Service")
    print("  Running at: http://localhost:5000")
    print("=" * 60)
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
