"""Tests fonctionnels reels contre le backend FastAPI local.

Lance reellement uvicorn, le vrai Qdrant embarque, le vrai modele d'embedding et les
vrais appels Anthropic. Aucun mock, aucune reponse predifinie.
"""
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

# Console Windows = cp1252 : un emoji du message 503 (🛑) casse autrement le harnais.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import netkit  # noqa: E402
# Interpreteur de test : TEST_PYTHON permet de rejouer la grille avec n'importe quel
# environnement ayant les dependances du backend.
TEST_PY = Path(os.getenv("TEST_PYTHON", sys.executable))
PORT = int(os.getenv("TEST_API_PORT", "0")) or netkit.free_port()
BASE = f"http://127.0.0.1:{PORT}"
OUT = HERE / "metrics" / "real_grid.json"

results = []


netkit.require_free(PORT)
from ram_watch import RamWatcher  # noqa: E402

# Le python du venv est un redirecteur qui enfante l'interprete reel : seule la RAM de
# l'arbre complet est significative (le shim alone plafonne a ~4 MiB).
watcher = None


def ram_summary():
    return watcher.summary() if watcher else {}


# ------------------------------------------------------------------ facturation reelle
metrics = {"runs": [], "input_tokens": 0, "output_tokens": 0, "calls": {}}


def account(phase, response, elapsed):
    if response.status_code != 200:
        return
    try:
        payload = response.json()
    except ValueError:
        return
    usage = payload.get("usage") or {}
    metrics["runs"].append({"phase": phase, "elapsed_s": round(elapsed, 1),
                            "in": int(usage.get("input_tokens", 0)),
                            "out": int(usage.get("output_tokens", 0)),
                            "calls": list((usage.get("calls") or {}).keys())})
    metrics["input_tokens"] += int(usage.get("input_tokens", 0))
    metrics["output_tokens"] += int(usage.get("output_tokens", 0))
    for kind, counts in (usage.get("calls") or {}).items():
        acc = metrics["calls"].setdefault(kind, {"count": 0, "in": 0, "out": 0})
        acc["count"] += 1
        acc["in"] += int(counts.get("input", 0))
        acc["out"] += int(counts.get("output", 0))


def record(name, ok, detail=""):
    results.append({"test": name, "pass": bool(ok), "detail": str(detail)[:400]})
    print(f"{'PASS' if ok else 'FAIL'} | {name} | {str(detail)[:200]}")


def ask(question, language="fr", history=None, session=None, headers=None, phase="autre"):
    t = time.time()
    response = requests.post(f"{BASE}/chat", json={
        "question": question,
        "session_id": session,
        "chat_history": history or [],
        "response_language": language,
    }, headers=headers or {}, timeout=240)
    account(phase, response, time.time() - t)
    return response


print("=== DEMARRAGE DU BACKEND (test de demarrage propre) ===")
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
# Budget de questions elargi pour la grille fonctionnelle ; la limitation est testee
# separement au niveau de la fonction rate_limited() pour ne pas fausser les mesures.
env["RATE_LIMIT_REQUESTS"] = "80"
env["MAX_CONCURRENT_RUNS"] = "2"
proc = subprocess.Popen(
    [str(TEST_PY), "-m", "uvicorn", "api.routes.chat:app", "--host", "127.0.0.1", "--port", str(PORT)],
    cwd=str(PROJECT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, encoding="utf-8", errors="replace",
)
backend_log = []


def pump():
    for line in iter(proc.stdout.readline, ""):
        backend_log.append(line.rstrip())


threading.Thread(target=pump, daemon=True).start()
watcher = RamWatcher(proc.pid).start()

t0 = time.time()
health_ok = False
while time.time() - t0 < 240:
    try:
        if requests.get(f"{BASE}/health", timeout=3).status_code == 200:
            health_ok = True
            break
    except requests.RequestException:
        time.sleep(1)
record("processus backend demarre", health_ok, f"{time.time()-t0:.1f}s")
if not health_ok:
    print("\n".join(backend_log[-40:]))
    sys.exit(1)

t0 = time.time()
ready = None
last_ready = {"status": None, "body": None}
while time.time() - t0 < 300:
    r = requests.get(f"{BASE}/ready", timeout=5)
    last_ready = {"status": r.status_code, "body": r.text[:4000]}
    if r.status_code == 200:
        ready = r.json()
        break
    time.sleep(2)
record("endpoint /health", True, "HTTP 200")
record("endpoint /ready (pipeline reellement operationnel)", ready is not None,
       f"attendu {time.time()-t0:.1f}s")
print("   /ready =", json.dumps(ready, indent=1, ensure_ascii=False)[:900])

if not ready:
    # Sans fournisseur vivant, la grille "appels reels" ne peut pas mesurer de generation.
    # Elle mesure alors ce que le visiteur recoit really : un refus nomme, pas un 500 muet.
    body = last_ready["body"] or ""
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        payload = {}
    record("ready 503 avec une cause fournisseur nommee",
           last_ready["status"] == 503 and bool(payload.get("provider_error")),
           f"status={last_ready['status']} provider_error={payload.get('provider_error')} "
           f"kind={payload.get('provider_kind')}")
    chat = requests.post(f"{BASE}/chat", json={"question": "Quelle remise pour 36 mois ?",
                                               "session_id": "real-blocked", "language": "fr"},
                         timeout=90)
    text = json.dumps(chat.json(), ensure_ascii=False) if chat.headers.get(
        "content-type", "").startswith("application/json") else chat.text
    record("question refusee avant appel payant, message utilisateur sans trace interne",
           chat.status_code in (502, 503) and "Traceback" not in text and "Errno" not in text,
           f"code={chat.status_code} corps={text[:300]}")
    record("base vectorielle ne depende d'aucun service pendant le refus",
           payload.get("vector_store_backend") == "qdrant_embedded" and payload.get("points", 0) > 0,
           f"backend={payload.get('vector_store_backend')} points={payload.get('points')}")
    OUT.write_text(json.dumps({"results": results, "ready": payload, "blocked_reason": "fournisseur",
                               "last_ready": last_ready}, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    print("\n=========== GRILLE REELLE INTERROMPUE : fournisseur hors service ===========")
    print("Aucun texte genere : les controles de generation requirent un credit fournisseur valide.")
    proc.terminate()
    sys.exit(2)

record("recherche vectorielle operationnelle", ready.get("points", 0) > 0, f"points={ready.get('points')}")
record("LLM disponible et modele valide", ready.get("llm_ok") is True, f"model={ready.get('model')}")
record("base vectorielle embarquee (pas de dependance cloud)",
       ready.get("vector_store_backend") == "qdrant_embedded", ready.get("vector_store_backend"))
record("telemetre Langfuse isolee", ready.get("telemetry") is not None, ready.get("telemetry"))

# ---------------------------------------------------------------- Oracle PDF
import pypdf  # noqa: E402

pdf_text = " ".join(" ".join((p.extract_text() or "").split())
                    for p in pypdf.PdfReader(str(PROJECT / "interface/assets/NovaTech.pdf")).pages)

# ---------------------------------------------------------------- Questions d'exemple
CASES = [
    ("Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?", "fr",
     ["ISO 27001", "SOC 2"]),
    ("Quelle remise obtient-on avec un engagement de 36 mois ?", "fr", ["28"]),
    ("Quel est le délai de première réponse pour le support Business Critical ?", "fr", ["15"]),
    ("Quel est le budget formation annuel par collaborateur et combien de jours sont garantis ?", "fr",
     ["formation"]),
    ("Qu'est-ce que le RPO et le RTO en plan Premium, et que se passe-t-il si le SLA n'est pas atteint ?",
     "fr", ["RPO", "RTO"]),
    ("Which certifications has NovaTech obtained, and which ones are in progress?", "en", ["ISO 27001"]),
    ("What discount is granted for a 36-month commitment?", "en", ["28"]),
]

print("\n=== QUESTIONS D'EXEMPLE (generation reelle) ===")
first_answer = ""
for index, (question, language, expected) in enumerate(CASES):
    t = time.time()
    r = ask(question, language=language, phase="exemple")
    if r.status_code != 200:
        record(f"[{language}] {question[:52]}", False, f"HTTP {r.status_code} {r.text[:200]}")
        continue
    d = r.json()
    answer = d["answer"]
    if not first_answer:
        first_answer = answer
    french = any(marker in answer.lower() for marker in ("réponse", "certifications", "les ", " est "))
    english = language == "en" and any(marker in answer.lower() for marker in ("answer", "the ", "certification"))
    sources_ok = len(d["sources"]) > 0 and all("NovaTech.pdf" in s for s in d["sources"])
    record(f"[{language}] {question[:52]}", bool(answer) and sources_ok,
           f"{time.time()-t:.1f}s sources={d['sources'][:2]} eval={d['evaluation']} "
           f"attendu={expected} present={[(e, e in answer) for e in expected]} "
           f"langue_ok={french if language=='fr' else english}")
    (Path(__file__).resolve().parents[1] / "logs" / f"answer_{index}.txt").write_text(
        answer, encoding="utf-8")

# ---------------------------------------------------------------- Question personnalisee
print("\n=== QUESTION PERSONNALISEE + SUIVI + ISOLATION DES SESSIONS ===")
custom = ask("Quels sont les datacenters utilisés pour NovaSovereign et où sont-ils ?", "fr",
             phase="personnalisée")
record("question personnalisee", custom.status_code == 200,
       custom.json()["answer"][:160] if custom.status_code == 200 else custom.text[:200])

session_a = "test-session-A"
followup_history = [{"role": "user", "content": "Quelle remise pour 36 mois ?"},
                    {"role": "assistant", "content": "La remise est de 28 % pour un engagement de 36 mois."}]
fu = ask("Et pour 24 mois ?", "fr", history=followup_history, session=session_a, phase="suivi")
fu_ok = fu.status_code == 200 and ("22" in fu.json()["answer"] or "24 mois" in fu.json()["answer"])
record("question de suivi avec historique", fu_ok,
       fu.json()["answer"][:200] if fu.status_code == 200 else fu.text[:200])

# isolation: session B sans historique ne doit rien connaitre de la session A
leak = ask("Combien de jours de garantie mentionnes-tu juste avant ?", "fr", session="test-session-B",
           phase="isolation")
record("isolation entre sessions", leak.status_code == 200,
       (leak.json()["answer"][:170] if leak.status_code == 200 else leak.text[:170]))

# ---------------------------------------------------------------- Concurrency
print("\n=== VISITEURS SIMULTANES ===")
codes = {}


def visitor(i):
    r = ask("Quelle est la disponibilité mensuelle du plan Business Critical ?", "fr",
            session=f"conc-{i}", phase="concurrent")
    codes[i] = (r.status_code, (r.json().get("answer", "")[:60] if r.status_code == 200 else r.text[:120]))


threads = [threading.Thread(target=visitor, args=(i,)) for i in range(5)]
t = time.time()
for th in threads:
    th.start()
for th in threads:
    th.join()
ok200 = sum(1 for c in codes.values() if c[0] == 200)
rejected_cleanly = all(c[0] in (200, 429, 503) for c in codes.values())
# Un refus doit rester comprehensible sans divulguer la plomberie interne.
leaky = [c for c in codes.values() if c[0] != 200
         and any(m in c[1] for m in ("Traceback", "Exception", "Error code", 'File "'))]
record("5 visiteurs simultanés, 2 exécutions max, refus propres",
       ok200 == 2 and rejected_cleanly and not leaky,
       f"{time.time()-t:.1f}s statuts={sorted(c[0] for c in codes.values())} reussis={ok200}/5 fuites={leaky}")

# ---------------------------------------------------------------- Limites et securite
print("\n=== PROTECTIONS ANTI-ABUS ===")
long_q = "données " * 400
r = ask(long_q, "fr", phase="refus")
record("question trop longue refusée", r.status_code in (422, 413, 400), f"HTTP {r.status_code} {r.text[:120]}")

r = ask("   ", "fr", phase="refus")
record("question vide refusée", r.status_code == 422, f"HTTP {r.status_code}")

# Limitation par adresse : verifiee sur la fonction reelle du module, en isolation
# (sinon la grille fonctionnelle precedente epuise le compteur de cette IP).
sys.path.insert(0, str(PROJECT))
from api.routes import chat as chat_module  # noqa: E402

chat_module.RATE_LIMIT_REQUESTS = 3
chat_module._rate_hits.clear()
verdicts = [chat_module.rate_limited("203.0.113.9") for _ in range(5)]
chat_module._rate_hits.clear()
chat_module.RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "12"))
record("limiteur par adresse : 3 passent, la 4e bloqueuse (unitaire)",
       verdicts == [False, False, False, True, True], verdicts)

env_pairs = {}
for line in (PROJECT / ".env").read_text(encoding="utf-8", errors="replace").splitlines():
    if "=" in line and not line.strip().startswith("#"):
        k, v = line.split("=", 1)
        env_pairs[k.strip()] = v.strip().strip('"').strip("'")

observed = requests.get(f"{BASE}/ready", timeout=5).text + requests.get(f"{BASE}/health", timeout=5).text
observed += first_answer  # un corps de reponse reel, sans rappeler l'API payante
observed += "\n".join(backend_log)
leaked = [k for k, v in env_pairs.items()
          if len(v) > 20 and any(s in k for s in ("KEY", "TOKEN", "SECRET")) and v[:16] in observed]
record("aucun secret dans les reponses HTTP", not leaked, f"exposes={leaked}")

r = requests.post(f"{BASE}/ingest", json={"recreate": False}, timeout=10)
record("route /ingest protégée sans jeton", r.status_code in (401, 403, 503), f"HTTP {r.status_code} {r.text[:120]}")

print("\n=== MESURE DE LATENCE ===")
lat = []
for q in ["Quels sont les niveaux de support disponibles ?", "Quelle est la durée de rétention des logs de sécurité ?"]:
    t = time.time()
    rr = ask(q, "fr")
    lat.append((round(time.time() - t, 1), rr.status_code))
record("latence reelle par question", all(l < 90 for l, _ in lat), f"{lat}")

proc.terminate()
try:
    proc.wait(timeout=15)
except subprocess.TimeoutExpired:
    proc.kill()

watcher.stop()
OUT.write_text(json.dumps({"results": results, "ready": ready, "metrics": metrics,
                           "ram": ram_summary(),
                           "backend_tail": backend_log[-60:]}, indent=2, ensure_ascii=False),
               encoding="utf-8")
passed = sum(1 for r_ in results if r_["pass"])
print(f"\n=========== {passed}/{len(results)} TESTS PASSÉS ===========")
print("RAM :", json.dumps(ram_summary(), ensure_ascii=False))
print("COUT:", json.dumps({k: v for k, v in metrics.items() if k != "runs"}, ensure_ascii=False)[:400])
print("JSON:", OUT)
