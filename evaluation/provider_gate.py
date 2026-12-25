"""Vérifie le verrou de fournisseur LLM sur une panne REELLE et permanente.

Le compte Anthropic local a ses crédits épuisés (mesuré par tools/probe_credit.py :
HTTP 400 « Your credit balance is too low »). C'est donc une injection de panne genuine,
pas simulée : la Space doit passer en état « indisponible », refuser les questions avant
d'appeler le fournisseur, et ne jamais afficher la réponse brute du fournisseur.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import netkit  # noqa: E402

# Console Windows = cp1252 : un emoji du message 503 (🛑) casse autrement le harnais.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
TEST_PY = Path(os.getenv("TEST_PYTHON", sys.executable))
LOGS = HERE / "metrics"
PORT = netkit.free_port()
BASE = f"http://127.0.0.1:{PORT}"

results = []


def record(label, ok, detail=""):
    results.append({"label": label, "ok": bool(ok), "detail": str(detail)[:400]})
    print(f"{'PASS' if ok else 'FAIL'} | {label} | {str(detail)[:220]}")


class Backend:
    def __init__(self):
        env = dict(os.environ)
        for line in (PROJECT / ".env").read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                env.setdefault(k.strip(), v.strip().strip('"'))
        env.update({"PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(PROJECT),
                    "VECTOR_INDEX_PATH": str(PROJECT / "knowledge" / "novatech_index.json"),
                    "BOOT_TIMEOUT": "300"})
        self.proc = subprocess.Popen(
            [str(TEST_PY), "-m", "uvicorn",
             "api.routes.chat:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "info"],
            cwd=str(PROJECT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace")
        self.logs = []
        import threading

        def pump():
            for line in self.proc.stdout:
                self.logs.append(line.rstrip())
        threading.Thread(target=pump, daemon=True).start()

    def get(self, path, timeout=15):
        try:
            with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            return 0, repr(e)

    def post(self, path, payload, timeout=180):
        req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode("utf-8"),
                                    headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            try:
                return e.code, json.loads(body)
            except json.JSONDecodeError:
                return e.code, body
        except Exception as e:  # noqa: BLE001
            return 0, repr(e)

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()


LEAK = re.compile(r"Traceback|credit balance|api\.anthropic|req_011|BadRequestError|sk-ant", re.I)

backend = Backend()
try:
    # 1. Le readiness probe doit lui-meme detecter la panne permanente des le boot.
    payload = {}
    deadline = time.time() + 300
    while time.time() < deadline:
        code, body = backend.get("/ready")
        try:
            payload = json.loads(body) if isinstance(body, str) else body
        except json.JSONDecodeError:
            payload = {}
        if payload.get("provider_kind") or payload.get("pipeline_ready"):
            break
        time.sleep(3)

    record("boot : /ready refuse (503) au lieu de laisser poser des questions",
           code == 503, f"code={code} pipeline_ready={payload.get('pipeline_ready')}")
    record("boot : /ready nomme la cause (provider_kind)",
           payload.get("provider_kind") == "billing",
           {"provider_kind": payload.get("provider_kind"), "provider_error": payload.get("provider_error")})
    record("boot : llm_ok est honestement false", payload.get("llm_ok") is False,
           f"llm_ok={payload.get('llm_ok')} model={payload.get('model')}")
    record("boot : la base vectorielle reste chargee (panne limitee au generateur)",
           payload.get("points", 0) > 0 and payload.get("vector_store_backend") == "qdrant_embedded",
           {"points": payload.get("points"), "origin": payload.get("index_origin")})

    # 2. Une question est refusee AVANT appel payant, message localise, aucune fuite.
    for lang, needle in (("fr", "générateur de réponses est hors service"),
                         ("en", "answer generator is out of service")):
        c, b = backend.post("/chat", {"question": "Quelles certifications NovaTech a-t-elle obtenues ?",
                                      "response_language": lang})
        text = json.dumps(b, ensure_ascii=False) if isinstance(b, dict) else str(b)
        record(f"/chat [{lang}] -> 503 avec message d'indisponibilite, pas un « reessayez »",
               c == 503 and needle in text, f"code={c} body={text[:180]}")
        record(f"/chat [{lang}] aucune fuite technique (message du fournisseur, traceback, request_id)",
               not LEAK.search(text), text[:180])

    # 3. Le deuxieme refus ne doit plus traverser le graphe : compte des appels LLM dans les logs.
    attempts = sum(1 for line in backend.logs if "step_start step=anthropic" in line)
    graph_runs = sum(1 for line in backend.logs if "step_start step=graph.invoke" in line)
    refusals = sum(1 for line in backend.logs if "requete refusee: fournisseur LLM hors service" in line)
    record("les questions suivantes sont coupees avant le graphe (aucun appel payant)",
           refusals == 2 and graph_runs == 0,
           f"appels_llm={attempts} executions_graphe={graph_runs} refus_avant_graphe={refusals}")
    record("le log operateur nomme la cause exacte",
           any("credits du fournisseur epuises" in line for line in backend.logs),
           [line for line in backend.logs if "fournisseur" in line][-1][:200] if any(
               "fournisseur" in line for line in backend.logs) else "aucune ligne")
finally:
    backend.stop()

LOGS.mkdir(exist_ok=True)
passed = sum(1 for r in results if r["ok"])
print(f"\n=========== {passed}/{len(results)} CONTROLES PASSES ===========")
(LOGS / "test_provider_gate.json").write_text(
    json.dumps({"passed": passed, "total": len(results), "results": results}, indent=2, ensure_ascii=False),
    encoding="utf-8")
sys.exit(0 if passed == len(results) else 1)
