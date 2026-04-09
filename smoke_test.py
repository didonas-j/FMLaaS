"""Full end-to-end API smoke test for the FMLaaS platform."""
import requests
import random
import sys

BASE = "http://localhost:5000"

def chk(name, r):
    ok = "OK" if r.status_code == 200 else "FAIL"
    print(f"[{ok}] {name}: HTTP {r.status_code}")
    if r.status_code != 200:
        print(f"      Response: {r.text[:200]}")
    return r.json() if r.headers.get("content-type","").startswith("application/json") else {}

print("=" * 55)
print("  FMLaaS Full API Smoke Test")
print("=" * 55)

errors = []

# 1. Dashboard
d = chk("GET /api/dashboard", requests.get(f"{BASE}/api/dashboard"))
if d:
    st = d.get("status", {})
    cl = d.get("clients", {})
    gm = d.get("global_model", {})
    print(f"     Clients total: {cl.get('total')} | Params: {gm.get('total_params')} | Round: {st.get('current_round')}")

# 2. Config
cfg = chk("GET /api/config", requests.get(f"{BASE}/api/config"))
if cfg:
    print(f"     Algo: {cfg.get('aggregation_algo')} | DP: {cfg.get('privacy_enabled')} | eps={cfg.get('epsilon')}")

# 3. Clients list
clients = chk("GET /api/clients", requests.get(f"{BASE}/api/clients"))
if isinstance(clients, list):
    print(f"     Loaded {len(clients)} clients: {[c['name'] for c in clients]}")

# 4. Run 3 rounds manually (step mode)
for i in range(1, 4):
    r = chk(f"POST /api/training/run-round (R{i})", requests.post(f"{BASE}/api/training/run-round"))
    if r:
        acc = r.get("global_accuracy", 0)
        loss = r.get("global_loss", 0)
        print(f"     Round {r.get('round')} -> Accuracy: {acc*100:.2f}%  Loss: {loss:.4f}")

# 5. Registry
reg = chk("GET /api/registry", requests.get(f"{BASE}/api/registry"))
if reg:
    s = reg.get("summary", {})
    vers = reg.get("versions", [])
    print(f"     Versions: {s.get('total_versions')} | Best acc: {s.get('best_accuracy',0)*100:.1f}%")
    print(f"     Latest version: {s.get('current_version')}")

# 6. Deploy to Production
dep = chk("POST /api/registry/deploy", requests.post(
    f"{BASE}/api/registry/deploy",
    json={"environment": "Production"},
    headers={"Content-Type": "application/json"}
))
if dep:
    print(f"     Deployed {dep.get('version_id')} -> {dep.get('environment')}")

# 7. Deploy to Staging
dep2 = chk("POST /api/registry/deploy (Staging)", requests.post(
    f"{BASE}/api/registry/deploy",
    json={"environment": "Staging"},
    headers={"Content-Type": "application/json"}
))

# 8. Privacy
priv = chk("GET /api/privacy", requests.get(f"{BASE}/api/privacy"))
if priv:
    reports = priv.get("client_reports", [])
    print(f"     Privacy reports: {len(reports)} clients")
    for rp in reports[:3]:
        print(f"     {rp['client_name']}: eps={rp['consumed_epsilon']:.3f} | sigma={rp['sigma']} | level={rp['privacy_level']}")

# 9. Algorithms list
algos = chk("GET /api/algorithms", requests.get(f"{BASE}/api/algorithms"))
if isinstance(algos, list):
    print(f"     Algorithms: {[a['name'] for a in algos]}")

# 10. Favicon (no 404)
fav = requests.get(f"{BASE}/favicon.ico")
status = "OK" if fav.status_code == 200 else "FAIL"
print(f"[{status}] GET /favicon.ico: HTTP {fav.status_code}")

# 11. Inference
feats = [random.uniform(-2, 2) for _ in range(20)]
inf = chk("POST /api/predict", requests.post(
    f"{BASE}/api/predict",
    json={"features": feats},
    headers={"Content-Type": "application/json"}
))
if inf:
    print(f"     Class: {inf.get('predicted_class')} | Conf: {inf.get('confidence',0)*100:.1f}% | Model: {inf.get('model_version')}")

# 12. Events
evts = chk("GET /api/events", requests.get(f"{BASE}/api/events?limit=5"))
if isinstance(evts, list):
    print(f"     Last {len(evts)} events logged OK")

print()
print("=" * 55)
print("  SMOKE TEST COMPLETE")
print("=" * 55)
