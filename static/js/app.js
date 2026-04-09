/**
 * FMLaaS Platform — Main Application JavaScript
 * Handles navigation, real-time WebSocket updates, Chart.js charts,
 * API calls, and all interactive UI behaviour.
 */

// ─────────────────────────────────────────────────────────────────────────────
// State
// ─────────────────────────────────────────────────────────────────────────────
const State = {
  dashboard: null,
  training: false,
  paused: false,
  currentPage: "dashboard",
  charts: {},
  socket: null,
  config: {},
};

// ─────────────────────────────────────────────────────────────────────────────
// API Helper
// ─────────────────────────────────────────────────────────────────────────────
async function api(path, method = "GET", body = null) {
  try {
    const opts = { method, headers: { "Content-Type": "application/json" } };
    if (body) opts.body = JSON.stringify(body);
    const res = await fetch(path, opts);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    toast(`API Error: ${err.message}`, "error");
    throw err;
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Toast Notifications
// ─────────────────────────────────────────────────────────────────────────────
function toast(message, type = "info", duration = 3000) {
  const icons = { success: "✅", error: "❌", info: "ℹ️", warning: "⚠️" };
  const container = document.getElementById("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.innerHTML = `<span>${icons[type]}</span><span>${message}</span>`;
  container.appendChild(el);
  setTimeout(() => {
    el.style.animation = "toastOut 0.3s ease forwards";
    setTimeout(() => el.remove(), 300);
  }, duration);
}

// ─────────────────────────────────────────────────────────────────────────────
// Navigation
// ─────────────────────────────────────────────────────────────────────────────
function navigate(page) {
  State.currentPage = page;
  document.querySelectorAll(".nav-item").forEach(el => {
    el.classList.toggle("active", el.dataset.page === page);
  });
  document.querySelectorAll(".page").forEach(el => {
    el.classList.toggle("active", el.id === `page-${page}`);
  });
  updateHeaderTitle(page);
  if (page === "registry") refreshRegistry();
  if (page === "privacy") refreshPrivacy();
  if (page === "deploy") refreshDeploy();
  if (page === "clients") refreshClients();
}

function updateHeaderTitle(page) {
  const titles = {
    dashboard: ["Overview Dashboard", "Real-time federated learning metrics"],
    training: ["Training Control", "Manage federated rounds & hyperparameters"],
    clients: ["Data Owners", "Manage federated clients & their local training"],
    registry: ["Model Registry", "Version history & model snapshots"],
    privacy: ["Privacy Center", "Differential privacy budget & guarantees"],
    deploy: ["Deployment", "Deploy & manage model versions to environments"],
  };
  const [title, sub] = titles[page] || ["FMLaaS", ""];
  document.getElementById("header-title").textContent = title;
  document.getElementById("header-sub").textContent = sub;
}

// ─────────────────────────────────────────────────────────────────────────────
// WebSocket
// ─────────────────────────────────────────────────────────────────────────────
function initSocket() {
  State.socket = io({ transports: ["websocket", "polling"] });

  State.socket.on("connect", () => {
    document.getElementById("ws-status").textContent = "Connected";
    document.getElementById("ws-dot").className = "status-dot training";
  });

  State.socket.on("disconnect", () => {
    document.getElementById("ws-status").textContent = "Disconnected";
    document.getElementById("ws-dot").className = "status-dot idle";
  });

  State.socket.on("dashboard_data", (data) => {
    State.dashboard = data;
    renderDashboard(data);
  });

  State.socket.on("round_complete", (data) => {
    updateRoundMetrics(data);
    toast(`Round ${data.round} complete — Accuracy: ${(data.global_accuracy * 100).toFixed(1)}%`, "success");
    appendEventLog({ level: "success", message: `Round ${data.round} complete`, timestamp: Date.now() / 1000 });
    refreshDashboardCharts();
  });

  State.socket.on("round_started", (data) => {
    appendEventLog({ level: "info", message: `Round ${data.round} started`, timestamp: Date.now() / 1000 });
  });

  State.socket.on("client_update", (data) => {
    updateClientBadge(data.client_id, data.metrics);
  });

  State.socket.on("training_complete", (data) => {
    State.training = false;
    State.paused = false;
    updateTrainingButtons();
    toast("Training complete! 🎉", "success", 5000);
    refreshRegistry();
  });

  State.socket.on("error", (data) => {
    toast(`Error: ${data.message}`, "error");
  });
}

// ─────────────────────────────────────────────────────────────────────────────
// Initial Data Fetch
// ─────────────────────────────────────────────────────────────────────────────
async function loadDashboard() {
  const data = await api("/api/dashboard");
  State.dashboard = data;
  State.config = data.config;
  renderDashboard(data);
  renderConfigPanel(data.config);
}

// ─────────────────────────────────────────────────────────────────────────────
// Dashboard Rendering
// ─────────────────────────────────────────────────────────────────────────────
function renderDashboard(data) {
  if (!data) return;
  const { status, global_model, clients, training, registry } = data;

  // ── Header stats
  setEl("h-round", status.current_round);
  setEl("h-accuracy", `${(global_model.accuracy * 100).toFixed(1)}%`);
  setEl("h-clients", `${clients.active}/${clients.total}`);

  // ── Status indicator
  const dot = document.getElementById("ws-dot");
  if (status.is_training && !status.training_paused) {
    dot.className = "status-dot training";
    document.getElementById("ws-status").textContent = `Training • Round ${status.current_round}`;
  } else if (status.training_paused) {
    dot.className = "status-dot paused";
    document.getElementById("ws-status").textContent = "Paused";
  } else {
    dot.className = "status-dot";
    document.getElementById("ws-status").textContent = "Idle";
  }

  // ── Metric cards
  setEl("m-accuracy", `${(global_model.accuracy * 100).toFixed(1)}%`);
  setEl("m-best-acc", `Best: ${(global_model.best_accuracy * 100).toFixed(1)}%`);
  setEl("m-round", status.current_round);
  setEl("m-max-round", `of ${status.max_rounds} rounds`);
  setEl("m-clients", clients.active);
  setEl("m-samples", fmtNum(clients.total_samples));
  setEl("m-params", fmtNum(global_model.total_params));

  // ── Progress bar
  const pbar = document.getElementById("round-progress");
  if (pbar) {
    pbar.style.width = `${status.progress}%`;
    pbar.className = `progress-bar${status.is_training && !status.training_paused ? " animated" : ""}`;
  }
  setEl("progress-label", `${status.current_round} / ${status.max_rounds} rounds`);

  // ── Training state
  State.training = status.is_training;
  State.paused = status.training_paused;
  updateTrainingButtons();

  // ── Version & algorithm display
  if (global_model.version) setEl("current-version", global_model.version);
  const algoNames = { fedavg: "FedAvg", fedprox: "FedProx", scaffold: "SCAFFOLD" };
  setEl("algo-display", algoNames[data.config?.aggregation_algo] || data.config?.aggregation_algo || "FedAvg");

  // ── Sync training page progress bar
  const pbar2 = document.getElementById("train-progress2");
  if (pbar2) pbar2.style.width = `${status.progress}%`;
  setEl("train-progress-label", `${status.current_round} / ${status.max_rounds}`);

  // ── Accuracy history chart
  if (training.metrics_history && training.metrics_history.length > 0) {
    updateAccuracyChart(training.metrics_history);
    updateLossChart(training.metrics_history);
  }

  // ── Client overview
  renderClientSummaryCards(clients.list);

  // ── Event log
  renderEventLog(training.events || []);

  // ── Comm cost
  const mb = (training.total_bytes_communicated / 1e6).toFixed(2);
  setEl("comm-cost", `${mb} MB`);

  // ── Architecture viz
  renderArchViz(global_model.layer_sizes || [20, 64, 32, 10]);
}

// ─────────────────────────────────────────────────────────────────────────────
// Charts (Chart.js)
// ─────────────────────────────────────────────────────────────────────────────
const CHART_DEFAULTS = {
  responsive: true,
  maintainAspectRatio: false,
  animation: { duration: 600, easing: "easeInOutQuart" },
  plugins: {
    legend: { display: false },
    tooltip: {
      backgroundColor: "rgba(5, 7, 15, 0.95)",
      titleColor: "#8899aa",
      bodyColor: "#f0f4f8",
      borderColor: "rgba(255,255,255,0.08)",
      borderWidth: 1,
      padding: 10,
    },
  },
  scales: {
    x: {
      grid: { color: "rgba(255,255,255,0.04)", drawBorder: false },
      ticks: { color: "#4a5568", font: { size: 10 } },
    },
    y: {
      grid: { color: "rgba(255,255,255,0.04)", drawBorder: false },
      ticks: { color: "#4a5568", font: { size: 10 } },
    },
  },
};

function makeGradient(ctx, color1, color2) {
  const grad = ctx.createLinearGradient(0, 0, 0, 200);
  grad.addColorStop(0, color1);
  grad.addColorStop(1, color2);
  return grad;
}

function initAccuracyChart() {
  const canvas = document.getElementById("chart-accuracy");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  State.charts.accuracy = new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Global Accuracy",
        data: [],
        borderColor: "#22d3ee",
        backgroundColor: makeGradient(ctx, "rgba(34,211,238,0.2)", "rgba(34,211,238,0.0)"),
        borderWidth: 2,
        fill: true,
        tension: 0.4,
        pointBackgroundColor: "#22d3ee",
        pointRadius: 3,
        pointHoverRadius: 6,
      }],
    },
    options: {
      ...CHART_DEFAULTS,
      scales: {
        ...CHART_DEFAULTS.scales,
        y: {
          ...CHART_DEFAULTS.scales.y,
          min: 0, max: 1,
          ticks: { ...CHART_DEFAULTS.scales.y.ticks, callback: v => `${(v * 100).toFixed(0)}%` },
        },
      },
    },
  });
}

function initLossChart() {
  const canvas = document.getElementById("chart-loss");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  State.charts.loss = new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: "Global Loss",
        data: [],
        borderColor: "#f87171",
        backgroundColor: makeGradient(ctx, "rgba(248,113,113,0.2)", "rgba(248,113,113,0.0)"),
        borderWidth: 2,
        fill: true,
        tension: 0.4,
        pointBackgroundColor: "#f87171",
        pointRadius: 3,
        pointHoverRadius: 6,
      }],
    },
    options: CHART_DEFAULTS,
  });
}

function initClientChart() {
  const canvas = document.getElementById("chart-clients");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  State.charts.clients = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: [],
      datasets: [{
        data: [],
        backgroundColor: ["#ef4444","#f59e0b","#10b981","#3b82f6","#8b5cf6","#06b6d4","#f97316","#ec4899"],
        borderColor: "rgba(5,7,15,0.0)",
        borderWidth: 2,
        hoverOffset: 8,
      }],
    },
    options: {
      ...CHART_DEFAULTS,
      cutout: "70%",
      plugins: {
        ...CHART_DEFAULTS.plugins,
        legend: {
          display: true,
          position: "bottom",
          labels: { color: "#8899aa", font: { size: 10 }, padding: 12, boxWidth: 10 },
        },
      },
      scales: {},
    },
  });
}

function initDivergenceChart() {
  const canvas = document.getElementById("chart-divergence");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  State.charts.divergence = new Chart(ctx, {
    type: "bar",
    data: {
      labels: [],
      datasets: [{
        label: "Model Divergence",
        data: [],
        backgroundColor: "rgba(167,139,250,0.4)",
        borderColor: "#a78bfa",
        borderWidth: 1,
        borderRadius: 4,
      }],
    },
    options: CHART_DEFAULTS,
  });
}

function updateAccuracyChart(history) {
  if (!State.charts.accuracy) return;
  const labels = history.map(h => `R${h.round}`);
  const data = history.map(h => h.accuracy);
  State.charts.accuracy.data.labels = labels;
  State.charts.accuracy.data.datasets[0].data = data;
  State.charts.accuracy.update();
}

function updateLossChart(history) {
  if (!State.charts.loss) return;
  const labels = history.map(h => `R${h.round}`);
  const data = history.map(h => h.loss);
  State.charts.loss.data.labels = labels;
  State.charts.loss.data.datasets[0].data = data;
  State.charts.loss.update();
}

function updateClientChart(clients) {
  if (!State.charts.clients) return;
  const active = clients.filter(c => c.active);
  State.charts.clients.data.labels = active.map(c => c.sector);
  State.charts.clients.data.datasets[0].data = active.map(c => c.num_samples);
  State.charts.clients.update();
}

function updateDivergenceChart(roundLogs) {
  if (!State.charts.divergence) return;
  const labels = roundLogs.map(r => `R${r.round}`);
  const data = roundLogs.map(r => r.divergence);
  State.charts.divergence.data.labels = labels;
  State.charts.divergence.data.datasets[0].data = data;
  State.charts.divergence.update();
}

function refreshDashboardCharts() {
  if (!State.dashboard) return;
  const { training } = State.dashboard;
  if (training.metrics_history) {
    updateAccuracyChart(training.metrics_history);
    updateLossChart(training.metrics_history);
  }
  if (training.round_logs) updateDivergenceChart(training.round_logs);
}

// ─────────────────────────────────────────────────────────────────────────────
// Client Cards
// ─────────────────────────────────────────────────────────────────────────────
function renderClientSummaryCards(clients) {
  if (!clients) return;
  updateClientChart(clients);

  const grid = document.getElementById("client-summary-grid");
  if (!grid) return;
  grid.innerHTML = clients.map(c => `
    <div class="client-card ${c.active ? "" : "inactive"}" style="--client-color:${c.color}">
      <div class="client-header">
        <span class="client-icon">${c.icon}</span>
        <div>
          <div class="client-name">${c.name}</div>
          <div class="client-sector">${c.sector}</div>
        </div>
        <label class="toggle client-toggle" title="${c.active ? "Deactivate" : "Activate"} client">
          <input type="checkbox" ${c.active ? "checked" : ""}
            onchange="toggleClient('${c.client_id}', this)">
          <span class="toggle-slider"></span>
        </label>
      </div>
      <div class="client-stats">
        <div class="client-stat">
          <div class="client-stat-lbl">Samples</div>
          <div class="client-stat-val">${fmtNum(c.num_samples)}</div>
        </div>
        <div class="client-stat">
          <div class="client-stat-lbl">Rounds</div>
          <div class="client-stat-val">${c.total_rounds}</div>
        </div>
        <div class="client-stat">
          <div class="client-stat-lbl">Accuracy</div>
          <div class="client-stat-val">${c.last_accuracy !== null ? `${(c.last_accuracy * 100).toFixed(1)}%` : "—"}</div>
        </div>
        <div class="client-stat">
          <div class="client-stat-lbl">Loss</div>
          <div class="client-stat-val">${c.last_loss !== null ? c.last_loss.toFixed(3) : "—"}</div>
        </div>
      </div>
      <div class="client-privacy">
        ${c.privacy_enabled
          ? `<span class="privacy-badge ${getPrivacyClass(c.privacy_report)}">🔒 ε = ${c.privacy_report?.epsilon_per_round ?? "?"}</span>`
          : `<span class="privacy-badge disabled">🔓 No DP</span>`}
        <span style="margin-left:auto;font-size:10px">${fmtNum(c.num_samples)} records</span>
      </div>
    </div>
  `).join("");
}

async function refreshClients() {
  const data = await api("/api/dashboard");
  if (data && data.clients) renderClientSummaryCards(data.clients.list);
}

async function toggleClient(clientId, checkbox) {
  try {
    const res = await api(`/api/clients/${clientId}/toggle`, "POST");
    toast(`Client ${res.active ? "activated" : "deactivated"}`, res.active ? "success" : "warning");
    await loadDashboard();
  } catch {
    checkbox.checked = !checkbox.checked; // revert
  }
}

function updateClientBadge(clientId, metrics) {
  // No-op for now — full update happens on round_complete
}

function getPrivacyClass(report) {
  if (!report) return "disabled";
  const lvl = report.privacy_level;
  if (["Very High", "High"].includes(lvl)) return "high";
  if (lvl === "Moderate") return "moderate";
  return "low";
}

// ─────────────────────────────────────────────────────────────────────────────
// Event Log
// ─────────────────────────────────────────────────────────────────────────────
function renderEventLog(events) {
  const el = document.getElementById("event-log");
  if (!el) return;
  if (!events.length) {
    el.innerHTML = `<div class="empty-state"><div class="empty-icon">📋</div><div class="empty-text">No events yet</div><div class="empty-sub">Start training to see activity</div></div>`;
    return;
  }
  el.innerHTML = events.slice().reverse().map(e => `
    <div class="event-entry">
      <div class="event-dot ${e.level}"></div>
      <div class="event-msg">${e.message}</div>
      <div class="event-time">${fmtTime(e.timestamp)}</div>
    </div>
  `).join("");
}

function appendEventLog(event) {
  const el = document.getElementById("event-log");
  if (!el) return;
  const empty = el.querySelector(".empty-state");
  if (empty) el.innerHTML = "";
  const entry = document.createElement("div");
  entry.className = "event-entry";
  entry.innerHTML = `
    <div class="event-dot ${event.level}"></div>
    <div class="event-msg">${event.message}</div>
    <div class="event-time">${fmtTime(event.timestamp)}</div>
  `;
  el.prepend(entry);
  while (el.children.length > 50) el.removeChild(el.lastChild);
}

// ─────────────────────────────────────────────────────────────────────────────
// Architecture Visualization
// ─────────────────────────────────────────────────────────────────────────────
function renderArchViz(sizes) {
  const container = document.getElementById("arch-viz");
  if (!container) return;
  const types = ["input", "hidden", "hidden", "output"];
  const maxViz = 5;

  container.innerHTML = sizes.map((size, i) => {
    const type = i === 0 ? "input" : i === sizes.length - 1 ? "output" : "hidden";
    const showNodes = Math.min(size, maxViz);
    const extra = size > maxViz;
    let nodesHtml = Array.from({ length: showNodes }, () =>
      `<div class="arch-node ${type}"></div>`
    ).join("");
    if (extra) nodesHtml += `<div class="arch-node extra" title="${size - maxViz} more"></div>`;

    const arrow = i < sizes.length - 1 ? `<div class="arch-arrow"></div>` : "";
    return `
      <div class="arch-layer">
        <div class="arch-nodes">${nodesHtml}</div>
        <div class="arch-lbl">${size}</div>
      </div>
      ${arrow}
    `;
  }).join("");
}

// ─────────────────────────────────────────────────────────────────────────────
// Training Controls
// ─────────────────────────────────────────────────────────────────────────────
function updateTrainingButtons() {
  const btnStart = document.getElementById("btn-start");
  const btnPause = document.getElementById("btn-pause");
  const btnResume = document.getElementById("btn-resume");
  const btnStop = document.getElementById("btn-stop");
  const btnStep = document.getElementById("btn-step");

  if (State.training && !State.paused) {
    if (btnStart) btnStart.disabled = true;
    if (btnPause) { btnPause.disabled = false; btnPause.style.display = ""; }
    if (btnResume) btnResume.style.display = "none";
    if (btnStop) btnStop.disabled = false;
    if (btnStep) btnStep.disabled = true;
  } else if (State.training && State.paused) {
    if (btnStart) btnStart.disabled = true;
    if (btnPause) btnPause.style.display = "none";
    if (btnResume) { btnResume.style.display = ""; btnResume.disabled = false; }
    if (btnStop) btnStop.disabled = false;
    if (btnStep) btnStep.disabled = true;
  } else {
    if (btnStart) btnStart.disabled = false;
    if (btnPause) { btnPause.disabled = true; btnPause.style.display = ""; }
    if (btnResume) btnResume.style.display = "none";
    if (btnStop) btnStop.disabled = true;
    if (btnStep) btnStep.disabled = false;
  }
}

async function startTraining() {
  const maxRounds = parseInt(document.getElementById("cfg-max-rounds")?.value || 20);
  const delay = parseFloat(document.getElementById("cfg-delay")?.value || 1.5);
  await api("/api/training/start", "POST", { max_rounds: maxRounds, delay });
  State.training = true;
  State.paused = false;
  updateTrainingButtons();
  toast("Federated training started!", "success");
}

async function pauseTraining() {
  await api("/api/training/pause", "POST");
  State.paused = true;
  updateTrainingButtons();
  toast("Training paused", "warning");
}

async function resumeTraining() {
  await api("/api/training/resume", "POST");
  State.paused = false;
  updateTrainingButtons();
  toast("Training resumed", "info");
}

async function stopTraining() {
  await api("/api/training/stop", "POST");
  State.training = false;
  State.paused = false;
  updateTrainingButtons();
  toast("Training stopped", "warning");
}

async function runSingleRound() {
  const btn = document.getElementById("btn-step");
  if (btn) btn.disabled = true;
  try {
    const result = await api("/api/training/run-round", "POST");
    toast(`Round ${result.round} done — Acc: ${(result.global_accuracy * 100).toFixed(1)}%`, "success");
    await loadDashboard();
    refreshDashboardCharts();
    if (State.currentPage === "registry") refreshRegistry();
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function resetPlatform() {
  if (!confirm("Reset the entire platform? This will clear all training history.")) return;
  await api("/api/training/reset", "POST");
  State.training = false;
  State.paused = false;
  await loadDashboard();
  toast("Platform reset ✓", "info");
}

function updateRoundMetrics(data) {
  setEl("m-round", data.round);
  setEl("m-accuracy", `${(data.global_accuracy * 100).toFixed(1)}%`);
  appendEventLog({ level: "success", message: `✓ Round ${data.round} • Acc ${(data.global_accuracy * 100).toFixed(1)}% • Loss ${data.global_loss?.toFixed(4)}`, timestamp: Date.now() / 1000 });
  if (data.byzantine_excluded > 0) {
    appendEventLog({ level: "warning", message: `⚠ ${data.byzantine_excluded} Byzantine client(s) excluded in round ${data.round}`, timestamp: Date.now() / 1000 });
  }
  // Update progress bars
  const maxR = State.dashboard?.status?.max_rounds || 20;
  const progPct = Math.min(100, (data.round / maxR) * 100);
  const prog = document.getElementById("round-progress");
  if (prog) prog.style.width = `${progPct}%`;
  const prog2 = document.getElementById("train-progress2");
  if (prog2) prog2.style.width = `${progPct}%`;
  setEl("train-progress-label", `${data.round} / ${maxR}`);
  setEl("h-round", data.round);
  setEl("h-accuracy", `${(data.global_accuracy * 100).toFixed(1)}%`);
}

// ─────────────────────────────────────────────────────────────────────────────
// Config Panel
// ─────────────────────────────────────────────────────────────────────────────
function renderConfigPanel(cfg) {
  if (!cfg) return;
  const algoSel = document.getElementById("cfg-algo");
  if (algoSel) algoSel.value = cfg.aggregation_algo;
  const frac = document.getElementById("cfg-fraction");
  if (frac) { frac.value = cfg.client_fraction; setEl("cfg-fraction-val", `${Math.round(cfg.client_fraction * 100)}%`); }
  const epsilonSl = document.getElementById("cfg-epsilon");
  if (epsilonSl) { epsilonSl.value = cfg.epsilon; setEl("cfg-epsilon-val", cfg.epsilon); }
  const privCb = document.getElementById("cfg-privacy");
  if (privCb) privCb.checked = cfg.privacy_enabled;
  const byzCb = document.getElementById("cfg-byzantine");
  if (byzCb) byzCb.checked = cfg.byzantine_detection;
  const roundsIn = document.getElementById("cfg-max-rounds");
  if (roundsIn) roundsIn.value = cfg.max_rounds || 20;
}

async function saveConfig() {
  const cfg = {
    aggregation_algo: document.getElementById("cfg-algo")?.value,
    client_fraction: parseFloat(document.getElementById("cfg-fraction")?.value || 1),
    epsilon: parseFloat(document.getElementById("cfg-epsilon")?.value || 1),
    privacy_enabled: document.getElementById("cfg-privacy")?.checked ?? true,
    byzantine_detection: document.getElementById("cfg-byzantine")?.checked ?? true,
  };
  const result = await api("/api/config", "POST", cfg);
  State.config = result;
  toast("Configuration saved ✓", "success");
}

// ─────────────────────────────────────────────────────────────────────────────
// Registry Page
// ─────────────────────────────────────────────────────────────────────────────
async function refreshRegistry() {
  const data = await api("/api/registry");
  renderRegistrySummary(data.summary);
  renderVersionTable(data.versions);
  if (data.metrics_history && data.metrics_history.length > 0) {
    updateAccuracyChart(data.metrics_history);
    updateLossChart(data.metrics_history);
  }
}

function renderRegistrySummary(s) {
  if (!s) return;
  setEl("reg-total", s.total_versions);
  setEl("reg-rounds", s.total_rounds);
  setEl("reg-best-acc", `${(s.best_accuracy * 100).toFixed(1)}%`);
  setEl("reg-best-ver", s.best_version || "—");
  setEl("reg-current", s.current_version || "—");
}

function renderVersionTable(versions) {
  const tbody = document.getElementById("versions-tbody");
  if (!tbody) return;
  if (!versions || versions.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:30px">No versions yet — start training to create model snapshots.</td></tr>`;
    return;
  }
  tbody.innerHTML = versions.map(v => {
    const acc = v.metrics?.accuracy ?? 0;
    const loss = v.metrics?.loss ?? 0;
    const date = new Date(v.created_at * 1000).toLocaleString();
    const isCurrent = v.is_current;
    const isBest = v.is_best;
    const deployed = v.deployed_to || "—";
    const tags = (v.tags || []).map(t => `<span class="tag tag-blue">${t}</span>`).join(" ");
    return `
      <tr>
        <td class="td-mono">${v.version_id}${isCurrent ? ' <span class="tag tag-blue">current</span>' : ""}${isBest ? ' <span class="tag tag-green">best</span>' : ""}</td>
        <td>${v.round_number}</td>
        <td><span style="color:var(--accent-green);font-weight:700">${(acc * 100).toFixed(1)}%</span></td>
        <td>${loss.toFixed(4)}</td>
        <td><span class="tag tag-purple">${v.aggregation_algo}</span></td>
        <td>${deployed !== "—" ? `<span class="tag tag-green">${deployed}</span>` : '<span style="color:var(--text-muted)">—</span>'}</td>
        <td>
          <button class="btn btn-ghost btn-sm" onclick="deployVersion('${v.version_id}')">Deploy</button>
        </td>
      </tr>
    `;
  }).join("");
}

async function deployBest() {
  const env = document.getElementById("deploy-env-select")?.value || "Production";
  const data = await api("/api/registry");
  const best = data.summary.best_version;
  if (!best) { toast("No models available yet", "warning"); return; }
  const res = await api("/api/registry/deploy", "POST", { version_id: best, environment: env });
  toast(`✅ ${res.version_id} deployed to ${res.environment}`, "success");
  refreshDeploy();
  refreshRegistry();
}

async function deployVersion(versionId) {
  const env = document.getElementById("deploy-env-select")?.value || "Staging";
  const res = await api("/api/registry/deploy", "POST", { version_id: versionId, environment: env });
  toast(`✅ ${res.version_id} deployed to ${res.environment}`, "success");
  refreshRegistry();
  refreshDeploy();
}

async function deployLatest(env) {
  const res = await api("/api/registry/deploy", "POST", { environment: env });
  toast(`✅ Latest model deployed to ${env}`, "success");
  refreshDeploy();
  refreshRegistry();
}

async function rollbackEnv(env) {
  const res = await api("/api/registry/rollback", "POST", { environment: env, steps: 1 });
  if (res.version_id) {
    toast(`⬅ Rolled back to ${res.version_id} in ${env}`, "warning");
    refreshDeploy();
    refreshRegistry();
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Deploy Page
// ─────────────────────────────────────────────────────────────────────────────
async function refreshDeploy() {
  const data = await api("/api/registry");
  renderEnvCards(data.summary.deployed_versions || {}, data.environments || []);
}

const ENV_META = {
  Staging:    { icon: "🧪", desc: "Pre-production testing environment" },
  Production: { icon: "🚀", desc: "Live production environment" },
  Edge:       { icon: "📡", desc: "Edge inference deployment" },
  Research:   { icon: "🔬", desc: "Research & experimentation" },
};

function renderEnvCards(deployed, environments) {
  const grid = document.getElementById("env-grid");
  if (!grid) return;
  const envs = environments.length ? environments : ["Staging", "Production", "Edge", "Research"];
  grid.innerHTML = envs.map(env => {
    const meta = ENV_META[env] || { icon: "🖥️", desc: "" };
    const vId = deployed[env];
    return `
      <div class="env-card">
        <div class="env-header">
          <span class="env-icon">${meta.icon}</span>
          <div>
            <div class="env-name">${env}</div>
            <div class="env-status">${meta.desc}</div>
          </div>
          <div style="margin-left:auto">
            ${vId ? '<span class="tag tag-green">● Live</span>' : '<span class="tag tag-gray">◌ Empty</span>'}
          </div>
        </div>
        ${vId
          ? `<div class="env-deployed">📦 ${vId}</div>`
          : `<div class="env-empty">No model deployed</div>`}
        <div style="display:flex;gap:8px">
          <button class="btn btn-success btn-sm" onclick="deployLatest('${env}')">Deploy Latest</button>
          ${vId ? `<button class="btn btn-ghost btn-sm" onclick="rollbackEnv('${env}')">↩ Rollback</button>` : ""}
        </div>
      </div>
    `;
  }).join("");
}

// ─────────────────────────────────────────────────────────────────────────────
// Privacy Page
// ─────────────────────────────────────────────────────────────────────────────
async function refreshPrivacy() {
  const data = await api("/api/privacy");
  renderPrivacyGauge(data.global_config);
  renderPrivacyTable(data.client_reports);
}

function renderPrivacyGauge(cfg) {
  const epsilonEl = document.getElementById("privacy-epsilon");
  const deltaEl = document.getElementById("privacy-delta");
  const levelEl = document.getElementById("privacy-level");

  if (epsilonEl) epsilonEl.textContent = cfg.epsilon;
  if (deltaEl) deltaEl.textContent = cfg.delta;

  const epsilon = cfg.epsilon;
  let level, level_text;
  if (epsilon < 0.5) { level = "very-high"; level_text = "Very High"; }
  else if (epsilon < 1) { level = "high"; level_text = "High"; }
  else if (epsilon < 5) { level = "moderate"; level_text = "Moderate"; }
  else { level = "low"; level_text = "Low"; }

  if (levelEl) {
    levelEl.textContent = level_text;
    levelEl.className = `privacy-badge ${level.includes("high") ? "high" : level === "moderate" ? "moderate" : "low"}`;
  }

  // SVG gauge
  const gauge = document.getElementById("privacy-gauge");
  if (gauge) {
    const r = 54;
    const circ = 2 * Math.PI * r;
    const maxEps = 10;
    const frac = Math.min(epsilon / maxEps, 1);
    // Higher epsilon = less privacy = more of the arc filled = danger color
    const filled = frac * circ;
    const strokeClass = frac < 0.3 ? "safe" : frac < 0.6 ? "moderate" : "danger";
    gauge.innerHTML = `
      <svg width="140" height="140" viewBox="0 0 140 140">
        <defs>
          <linearGradient id="gaugeGradGreen" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#34d399"/>
            <stop offset="100%" stop-color="#059669"/>
          </linearGradient>
          <linearGradient id="gaugeGradYellow" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#fbbf24"/>
            <stop offset="100%" stop-color="#f97316"/>
          </linearGradient>
          <linearGradient id="gaugeGradRed" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stop-color="#f87171"/>
            <stop offset="100%" stop-color="#ef4444"/>
          </linearGradient>
        </defs>
        <circle cx="70" cy="70" r="${r}" class="gauge-bg" stroke-dasharray="${circ}" transform="rotate(-90 70 70)"/>
        <circle cx="70" cy="70" r="${r}" class="gauge-fill ${strokeClass}"
          stroke-dasharray="${circ}"
          stroke-dashoffset="${circ - filled}"
          transform="rotate(-90 70 70)"/>
      </svg>
      <div class="gauge-center">
        <div class="gauge-val" style="color:${frac < 0.3 ? "var(--accent-green)" : frac < 0.6 ? "var(--accent-yellow)" : "var(--accent-red)"}">ε=${epsilon}</div>
        <div class="gauge-lbl">${cfg.privacy_enabled ? "DP Active" : "DP Off"}</div>
      </div>
    `;
  }
}

function renderPrivacyTable(reports) {
  const tbody = document.getElementById("privacy-tbody");
  if (!tbody) return;
  tbody.innerHTML = reports.map(r => {
    const budgetFraction = r.budget_fraction;
    const barColor = budgetFraction < 30 ? "var(--accent-green)" : budgetFraction < 70 ? "var(--accent-yellow)" : "var(--accent-red)";
    return `
      <tr>
        <td>${r.client_name}</td>
        <td><span class="tag tag-purple">${r.sector}</span></td>
        <td class="td-mono">ε = ${r.epsilon_per_round}</td>
        <td class="td-mono">${r.sigma}</td>
        <td class="td-mono">${r.consumed_epsilon.toFixed(3)}</td>
        <td>${r.rounds_used}</td>
        <td>
          <div style="display:flex;align-items:center;gap:8px;min-width:120px">
            <div class="progress-wrap" style="flex:1;height:4px">
              <div class="progress-bar" style="width:${budgetFraction}%;background:${barColor};animation:none"></div>
            </div>
            <span style="font-size:10px;color:var(--text-muted)">${budgetFraction}%</span>
          </div>
        </td>
        <td><span class="privacy-badge ${getPrivacyClass(r)}">${r.privacy_level}</span></td>
      </tr>
    `;
  }).join("");
}

// ─────────────────────────────────────────────────────────────────────────────
// Inference Tester
// ─────────────────────────────────────────────────────────────────────────────
async function runInference() {
  const num_features = 20;
  const features = Array.from({ length: num_features }, () => (Math.random() * 4 - 2));
  const result = await api("/api/predict", "POST", { features });
  const out = document.getElementById("inference-output");
  if (!out) return;
  out.innerHTML = `
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:12px">
      <div class="client-stat"><div class="client-stat-lbl">Predicted Class</div><div class="client-stat-val" style="color:var(--accent-cyan)">${result.predicted_class}</div></div>
      <div class="client-stat"><div class="client-stat-lbl">Confidence</div><div class="client-stat-val" style="color:var(--accent-green)">${(result.confidence * 100).toFixed(1)}%</div></div>
    </div>
    <div style="margin-top:10px">
      <div class="form-label" style="margin-bottom:6px">Class Probabilities</div>
      ${result.probabilities.map((p, i) => `
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px">
          <span style="font-size:10px;color:var(--text-muted);width:20px">C${i}</span>
          <div class="progress-wrap" style="flex:1;height:5px">
            <div class="progress-bar" style="width:${(p * 100).toFixed(1)}%;animation:none;background:var(--grad-cyan)"></div>
          </div>
          <span style="font-size:10px;width:38px;text-align:right">${(p * 100).toFixed(1)}%</span>
        </div>
      `).join("")}
    </div>
    <div style="margin-top:8px;font-size:10px;color:var(--text-muted)">Model: ${result.model_version || "untrained"}</div>
  `;
}

// ─────────────────────────────────────────────────────────────────────────────
// Utility Helpers
// ─────────────────────────────────────────────────────────────────────────────
function setEl(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = val;
}

function fmtNum(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(n);
}

function fmtTime(ts) {
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

// ─────────────────────────────────────────────────────────────────────────────
// Slider inputs
// ─────────────────────────────────────────────────────────────────────────────
function onFractionChange(val) {
  setEl("cfg-fraction-val", `${Math.round(val * 100)}%`);
}
function onEpsilonChange(val) {
  setEl("cfg-epsilon-val", val);
}
function onRoundsChange(val) {
  setEl("cfg-rounds-val", val);
}
function onDelayChange(val) {
  setEl("cfg-delay-val", `${val}s`);
}

// ─────────────────────────────────────────────────────────────────────────────
// Auto-refresh during training
// ─────────────────────────────────────────────────────────────────────────────
setInterval(async () => {
  if (State.training && !State.paused) {
    const data = await api("/api/dashboard").catch(() => null);
    if (data) { State.dashboard = data; renderDashboard(data); }
  }
}, 4000);

// ─────────────────────────────────────────────────────────────────────────────
// Init
// ─────────────────────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", async () => {
  // Nav
  document.querySelectorAll(".nav-item").forEach(el => {
    el.addEventListener("click", () => navigate(el.dataset.page));
  });

  // Init charts
  initAccuracyChart();
  initLossChart();
  initClientChart();
  initDivergenceChart();

  // Load initial data
  await loadDashboard();

  // WebSocket
  initSocket();

  // Navigate to dashboard
  navigate("dashboard");
});
