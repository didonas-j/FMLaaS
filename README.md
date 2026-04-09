# FMLaaS — Federated Machine Learning as a Service 🚀

FMLaaS (Federated Machine Learning as a Service) is a comprehensive, cloud-native platform that enables decentralized machine learning while preserving strict data privacy guarantees. It orchestrates the entirety of the Federated Learning lifecycle (MLOps)—from privacy-preserving node training to continuous global model aggregation, versioning, and live inference deployment.

![FMLaaS Platform](https://img.shields.io/badge/Status-Active-success) ![Python](https://img.shields.io/badge/Python-3.14-blue) ![Flask](https://img.shields.io/badge/Flask-3.x-lightgrey)

## 🌟 Key Features

*   **Federated Orchestration Engine:** Multi-client gradient aggregation algorithms including **FedAvg**, **FedProx**, and **SCAFFOLD**. Built-in Byzantine anomaly detection prevents poisoned client updates from impacting the global model.
*   **Simulated Secure "Data Owners":** Deploys isolated node entities (e.g., Healthcare, Finance) acting as edge devices. Nodes retain strict ownership of synthetic, non-IID datasets—proving that *raw data never leaves the client*.
*   **Differential Privacy (DP):** Robust integration of (ε, δ)-Differential Privacy. Includes L2-norm gradient clipping and calibrated Gaussian noise injection (scaling via variance) per *DP-SGD* standards.
*   **Real-time MLOps Dashboard:** A stunning Glassmorphic UI featuring live WebSocket streaming (`flask-socketio`). Visualize real-time convergence (Loss/Accuracy) via Chart.js, trace privacy budget burn rates, and monitor node resource consumption.
*   **Model Registry & Deployment:** Automatically snapshots the global multi-layer perceptron (MLP) weights every federated round. Easily promote models to simulated environments (`Staging`, `Production`, `Edge`).
*   **Live Inference Endpoint:** Test generated federated models instantly against incoming feature vectors.

## ⚙️ Tech Stack
*   **Backend:** Python 3, Flask, Flask-SocketIO, NumPy (for pure, lightweight MLP simulations)
*   **Frontend:** Vanilla JS, Chart.js, CSS Glassmorphism 
*   **Communications:** WebSockets natively hooked into REST

## 🚀 Quickstart

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/didonas-j/FMLaaS.git
    cd FMLaaS
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the orchestrator server:**
    ```bash
    python app.py
    ```

4.  **Access the Dashboard:**
    Open your browser and navigate to: `http://localhost:5000`

## 🧠 How It Works

1.  **Initialize parameters:** The server broadcasts global model weights (a customized internal Multi-Layer Perceptron) to $K$ selected clients.
2.  **Local Training:** Clients pull private, locally constrained partitions, perform mini-batch SGD, and calculate weight deltas.
3.  **Privacy Injection:** At the client perimeter, updates are clipped mapped to maximum norms, injected with calibrated Gaussian mechanism noise, and then cryptographically masked (Simulated Secure Aggregation).
4.  **Accumulate:** The Server securely unmasks and averages updates, updating the unified Global Weights. Divergence scores and automated model version checkpoints handle lineage.
5.  **Analytics:** Complete cycle metrics emit through websockets back to the frontend to visually represent convergence!

## 🔐 Differential Privacy Details
Our FML engine exposes configurable ε via an overarching privacy budget limit, continuously tracked on a per-member basis. Should any single client run out of specified budget fraction (based on composition tracking parameters), the orchestrator intelligently prunes them out or pauses the network round till re-certification. 
