"""Autonomie reelle du deploiement : demarrage a froid, reconstruction, concurrence.

Tout est mesure sur de vrais processus uvicorn demarres avec un vrai environnement.
Aucune valeur n'est supposee : les seuls chiffres ecrits ici sont ceux observes.

Note d'etat : le compte Anthropic local a ses credits epuises (mesure
tools/probe_credit.py). /ready repond donc 503 en permanence, avec provider_kind="billing".
L'autonomie vectorielle est mesuree sur le chargement de la base (points > 0) ; le refus de
generer est, lui, une preuve que l'etatement de panne est honnete.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from ram_watch import RamWatcher  # noqa: E402
ROOT = HERE.parent
# Console Windows = cp1252 : un emoji du message 503 (🛑) casse autrement le harnais.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT = HERE.parent
TEST_PY = Path(os.getenv("TEST_PYTHON", sys.executable))
# Interpreteur de test (TEST_PYTHON) : `python` selon le shell peut designer un Python systeme sans
# qdrant_client ni sentence-transformers, ce qui fait echouer le boot du backend et
# fausse toute la mesure. Le venv du projet est le seul environnement connu complet.
LOGS = HERE / "metrics"
LOGS.mkdir(parents=True, exist_ok=True)
REAL_INDEX = PROJECT / "knowledge" / "novatech_index.json"

import netkit  # noqa: E402

# Fenetre de 6 ports consecutifs (un backend par scenario, indexes par PORT0+k) : des ports
# fixes echoueraient des qu'un backend d'une execution precedente est encore vivant.
PORT0 = netkit.free_window(6)
netkit.require_free(*range(PORT0, PORT0 + 6))

rows = []
checks = []


def out(name, **kw):
    rows.append({"test": name, **kw})
    print(f"OUT | {name} | " + json.dumps(kw, ensure_ascii=False)[:320], flush=True)


def record(label, ok, detail=""):
    checks.append({"label": label, "ok": bool(ok), "detail": str(detail)[:300]})
    print(f"{'PASS' if ok else 'FAIL'} | {label} | {str(detail)[:220]}", flush=True)


class Backend:
    def __init__(self, port, env_extra, label):
        self.port, self.label = port, label
        self.base = f"http://127.0.0.1:{port}"
        self.logs = []
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(PROJECT)
        # Pas de cle forcee : le backend lit lui-meme PROJECT/.env (load_dotenv) et tombe
        # donc sur la panne reelle du compte (credits epuises), celle que la Space verra.
        env.update(env_extra)
        self.t0 = time.time()
        self.proc = subprocess.Popen(
            [str(TEST_PY), "-m", "uvicorn", "api.routes.chat:app",
             "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(PROJECT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace")
        threading.Thread(target=self._pump, daemon=True).start()
        # Le python du venv est un redirecteur : la RAM doit etre mesuree sur l'arbre entier.
        self.ram = RamWatcher(self.proc.pid).start()

    def _pump(self):
        for line in iter(self.proc.stdout.readline, ""):
            self.logs.append(line.rstrip())

    def get(self, path, timeout=8):
        try:
            with urllib.request.urlopen(f"{self.base}{path}", timeout=timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            return exc.code, body
        except Exception as exc:  # noqa: BLE001
            return 0, repr(exc)

    def wait(self, path, want=200, timeout=300):
        end = time.time() + timeout
        last = None
        while time.time() < end:
            status, body = self.get(path)
            if status == want:
                try:
                    return round(time.time() - self.t0, 1), json.loads(body)
                except json.JSONDecodeError:
                    return round(time.time() - self.t0, 1), {"raw": body[:200]}
            last = status
            if self.proc.poll() is not None:
                return None, {"dead": self.proc.returncode, "logs": self.logs[-15:]}
            time.sleep(1)
        return None, {"timeout": last, "logs": self.logs[-15:]}

    def wait_store(self, timeout=420):
        """Attend que la base vectorielle soit reellement chargee, pret HTTP ou non.

        /ready renvoie 503 tant que le fournisseur LLM est hors service : la mesure de
        l'autonomie vectorielle ne doit pas dependre de lui.
        """
        end = time.time() + timeout
        last = {}
        while time.time() < end:
            status, body = self.get("/ready")
            try:
                last = json.loads(body)
            except json.JSONDecodeError:
                last = {"raw": body[:160]}
            if last.get("points", 0) > 0 or self.proc.poll() is not None:
                return round(time.time() - self.t0, 1), status, last
            time.sleep(1)
        return None, None, last

    def post(self, path, payload, timeout=240):
        data = json.dumps(payload).encode()
        req = urllib.request.Request(f"{self.base}{path}", data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:
                return exc.code, json.loads(body)
            except json.JSONDecodeError:
                return exc.code, {"raw": body[:300]}
        except Exception as exc:  # noqa: BLE001
            return 0, {"error": repr(exc)[:200]}

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=25)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        return self.ram.stop()

    def note(self):
        for line in self.logs:
            if "vecteurs en" in line or "index vectoriel" in line.lower():
                return line[:160]
        return ""

    def lock_errors(self):
        return [l[:120] for l in self.logs
                if re_lock.search(l)]


re_lock = re.compile(r"lock|busy|PermissionError|WinError 32|Verrouillage", re.IGNORECASE)

scratch = LOGS / "_autonomy_index.json"

# ---------------------------------------------------------------- 1. cold start sans index
if scratch.exists():
    scratch.unlink()
b = Backend(PORT0, {"VECTOR_INDEX_PATH": str(scratch)}, "cold-no-index")
health_s, _ = b.wait("/health", timeout=180)
store_s, store_code, ready = b.wait_store()
out("démarrage à froid sans index (reconstruction complète)",
    health_s=health_s, store_ready_s=store_s, http=store_code,
    points=ready.get("points"), origin=ready.get("index_origin"),
    backend=ready.get("vector_store_backend"), sources=ready.get("sources"),
    pipeline_ready=ready.get("pipeline_ready"), provider_kind=ready.get("provider_kind"),
    boot_error=ready.get("boot_error"), boot_note=b.note(),
    boot_log=[l for l in b.logs if "base vectorielle" in l or "reconstruction" in l
              or "pipeline" in l][-6:],
    ram=b.stop(), index_written=scratch.exists(),
    index_bytes=scratch.stat().st_size if scratch.exists() else 0)
record("reconstruction automatique sans index preexistant",
       store_s is not None and ready.get("points", 0) > 0 and scratch.exists(),
       f"{store_s}s points={ready.get('points')}")
record("aucune dependance Qdrant Cloud au demarrage",
       ready.get("vector_store_backend") == "qdrant_embedded", ready.get("vector_store_backend"))

# ---------------------------------------------------------------- 2. redemarrage avec index
b = Backend(PORT0 + 1, {"VECTOR_INDEX_PATH": str(scratch)}, "warm-with-index")
store_s2, _, ready2 = b.wait_store()
out("redémarrage avec index pré-calculé sur disque",
    store_ready_s=store_s2, points=ready2.get("points"), origin=ready2.get("index_origin"),
    ram=b.stop(), index_bytes=scratch.stat().st_size if scratch.exists() else 0)
record("index versionne recharge sans reconstruction",
       ready2.get("index_origin") == "preindexed" and ready2.get("points", 0) > 0,
       f"origin={ready2.get('index_origin')} points={ready2.get('points')}")
record("rechargement plus rapide que la reconstruction",
       store_s2 and store_s and store_s2 < store_s, f"charge={store_s2}s rebuild={store_s}s")

# ---------------------------------------------------------------- 3. index tronque pendant le boot
scratch.write_text(scratch.read_text(encoding="utf-8")[:4000], encoding="utf-8")
b = Backend(PORT0 + 2, {"VECTOR_INDEX_PATH": str(scratch)}, "corrupt-index")
store_s3, _, ready3 = b.wait_store()
out("index tronqué sur disque -> rebuild et base operationnelle",
    store_ready_s=store_s3, points=ready3.get("points"), origin=ready3.get("index_origin"),
    rebuild_log=b.note(), ram=b.stop())
record("index corrompu ecarte puis reconstruit (jamais utilise partiel)",
       ready3.get("points", 0) > 0 and ready3.get("index_origin") != "preindexed",
       f"origin={ready3.get('index_origin')} points={ready3.get('points')}")

# ---------------------------------------------------------------- 4. question pendant le boot
scratch.unlink(missing_ok=True)
b = Backend(PORT0 + 3, {"VECTOR_INDEX_PATH": str(scratch)}, "boot-window")
t_open = time.time()
while time.time() - t_open < 90:
    if b.get("/health")[0] == 200:
        break
    time.sleep(0.5)
port_open_s = round(time.time() - b.t0, 1)
codes = []
bodies = []
for _ in range(3):
    c, body = b.post("/chat", {"question": "Quelle remise pour 36 mois ?", "response_language": "fr"})
    codes.append(c)
    bodies.append(json.dumps(body, ensure_ascii=False)[:160] if isinstance(body, dict) else str(body)[:160])
    time.sleep(1)
store_s4, _, ready4 = b.wait_store()
after = b.post("/chat", {"question": "Quelle remise obtient-on avec un engagement de 36 mois ?",
                         "response_language": "fr"})
out("question posee avant la fin du build -> refus propre, jamais une reponse inventee",
    port_open_s=port_open_s, codes_boot=codes, bodies_boot=bodies, store_ready_s=store_s4,
    after_status=after[0], after_body=json.dumps(after[1], ensure_ascii=False)[:200]
    if isinstance(after[1], dict) else str(after[1])[:200],
    ram=b.stop())
record("pendant le build : 503 (ou 429) et aucune reponse de generator",
       all(c in (503, 429) for c in codes) and all("answer" not in str(x) for x in bodies),
       codes)
after_body = json.dumps(after[1], ensure_ascii=False) if isinstance(after[1], dict) else str(after[1])
record("apres le build : refus honnete du fournisseur, aucune reponse inventee",
       after[0] == 503 and "detail" in after_body and "answer" not in after_body,
       after_body[:200])

# ---------------------------------------------------------------- 5. deux processus, meme fichier
shutil.copyfile(REAL_INDEX, scratch)
a = Backend(PORT0 + 4, {"VECTOR_INDEX_PATH": str(scratch)}, "dual-1")
c2 = Backend(PORT0 + 5, {"VECTOR_INDEX_PATH": str(scratch)}, "dual-2")
ra, _, pa = a.wait_store(timeout=300)
rc, _, pc = c2.wait_store(timeout=300)
both = [a.post("/chat", {"question": "Quels sont les niveaux de support disponibles ?",
                         "response_language": "fr"})[0],
        c2.post("/chat", {"question": "How long are security logs retained?",
                          "response_language": "en"})[0]]
locks = a.lock_errors() + c2.lock_errors()
out("deux backends concurrently sur le meme fichier d'index",
    store_ready_s=[ra, rc], points=[pa.get("points"), pc.get("points")],
    chat_statuses=both, lock_lines=locks[:4], ram=[a.stop(), c2.stop()])
record("deux processus lisent le meme index sans verrou ni corruption",
       ra and rc and pa.get("points", 0) > 0 and pc.get("points", 0) > 0 and not locks,
       f"points={pa.get('points')}/{pc.get('points')} lignes_verrou={locks[:3]}")

# ---------------------------------------------------------------- 6. empreinte disque
cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
total = 0
if cache.exists():
    for p in cache.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
out("empreinte disque (cache des modeles + index versionne)",
    hf_cache_mib=round(total / 1048576, 1),
    index_kib=round(REAL_INDEX.stat().st_size / 1024, 1) if REAL_INDEX.exists() else 0)
record("empreinte compatible avec le free tier HF (cpu-basic, pas de stockage persistant requis)",
       total / 1048576 < 12000 and (REAL_INDEX.stat().st_size / 1048576 if REAL_INDEX.exists() else 0) < 50,
       f"cache={round(total/1048576,1)} MiB index_kib={round(REAL_INDEX.stat().st_size/1024,1) if REAL_INDEX.exists() else 0}")

scratch.unlink(missing_ok=True)
passed = sum(1 for r in checks if r["ok"])
print(f"\n=== SYNTHESE AUTONOMIE : {passed}/{len(checks)} CONTROLES ===")
for r in rows:
    print(json.dumps(r, ensure_ascii=False)[:400])
(LOGS / "test_autonomy.json").write_text(
    json.dumps({"checks": checks, "measures": rows, "passed": passed, "total": len(checks),
                "interpreter": str(TEST_PY),
                "interpreter_version": subprocess.run(
                    [str(TEST_PY), "-c", "import sys;print(sys.version.split()[0])"],
                    capture_output=True, text=True).stdout.strip()},
               indent=2, ensure_ascii=False), encoding="utf-8")
sys.exit(0 if passed == len(checks) else 1)
