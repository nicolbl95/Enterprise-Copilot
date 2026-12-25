"""Demarre VRAIMENT app.py (le point d'entree du Space) et mesure ce que voit un visiteur.

Les autres tests lancent uvicorn directement. Celui-ci lance le script que Hugging Face
exécute really et vérifie les garanties de la section 5 de la mission :

  1. l'interface devient accessible vite, sans attendre la fin du chargement du modèle ;
  2. pendant ce chargement, /ready refuse (503) : aucune question ne peut partir vers un
     backend non opérationnel ;
  3. une question traverse Gradio -> FastAPI -> graphe et revient avec des sources ;
  4. si le processus uvicorn meurt, le superviseur de app.py le relance réellement et le
     service redevient joignable (jamais prouvé jusqu'ici) ;
  5. la page publique ne contient ni clé, ni traceback.

Le générateur est pointé vers evaluation/llm_stub.py : le quota gratuit quotidien de Groq est compté.
Ce test mesure le démarrage, l'etat prêt et la reprise sur panne, pas la qualité du texte.

Lancement :
    python evaluation/boot.py        # interpreteur ayant gradio + qdrant_client + ST
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Console Windows = cp1252 : un emoji du message 503 (🛑) casse autrement le harnais.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT = HERE.parent
TEST_PY = Path(os.getenv("TEST_PYTHON", sys.executable))
# Interpreteur de test (TEST_PYTHON) : app.py a besoin de Gradio ET du backend dans le meme environnement.
LOGS = HERE / "metrics"
sys.path[:0] = [str(HERE), str(HERE.parent)]

import llm_stub  # noqa: E402
import netkit  # noqa: E402
from ram_watch import RamWatcher  # noqa: E402

# Ports reserves dynamiquement : un port laisse vacant par une execution precedente peut etre
# occupe par un backend stale lance a la main, dont les reponses ne décrivent pas cet essai.
GRADIO_PORT, API_PORT, STUB_PORT = netkit.free_ports(3)
LEAK = re.compile(r"sk-ant|gsk-|ANTHROPIC_API_KEY|GROQ_API_KEY|Traceback \(most recent call", re.I)

results = []


def record(label, ok, detail=""):
    results.append({"label": label, "ok": bool(ok), "detail": str(detail)[:400],
                    "mode": "local réel (app.py)"})
    print(f"{'PASS' if ok else 'FAIL'} | [boot] {label} | {str(detail)[:200]}", flush=True)


def http(url, timeout=5, data=None):
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return 0, repr(exc)[:200]


def uvicorn_pids(app_port):
    """Pids des processus python dont la ligne de commande porte le port du backend."""
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
         "Where-Object {$_.CommandLine -like '*--port " + str(app_port) + "*'} | "
         "Select-Object -ExpandProperty ProcessId"],
        capture_output=True, text=True, timeout=90).stdout
    return [int(x) for x in re.findall(r"\d+", out)]


def tree_pids(root_pid):
    """root_pid et tous ses descendants : le python du venv est un redirecteur qui relance."""
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | ForEach-Object { '{0}:{1}' -f "
         "$_.ProcessId, $_.ParentProcessId }"],
        capture_output=True, text=True, timeout=90).stdout
    pairs = []
    for token in re.findall(r"(\d+):(\d+)", out):
        pairs.append((int(token[0]), int(token[1])))
    seen, frontier = {root_pid}, [root_pid]
    while frontier:
        pid = frontier.pop()
        for child, parent in pairs:
            if parent == pid and child not in seen:
                seen.add(child)
                frontier.append(child)
    return seen


env = dict(os.environ)
for line in ((PROJECT / ".env").read_text(encoding="utf-8").splitlines() if (PROJECT / ".env").exists() else []):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        env.setdefault(k.strip(), v.strip().strip('"'))
stub, stub_url = llm_stub.start(STUB_PORT)
env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONPATH": str(PROJECT),
            "LLM_PROVIDER": "groq", "GROQ_BASE_URL": stub_url,
            "GROQ_API_KEY": "gsk-stub-local-non-reelle", "ENABLE_PAID_FALLBACK": "false",
            "API_HOST": "127.0.0.1", "API_PORT": str(API_PORT), "PORT": str(GRADIO_PORT),
            "BOOT_DEADLINE_S": "300",
            "VECTOR_INDEX_PATH": str(PROJECT / "knowledge" / "novatech_index.json")})

logs = []
proc = subprocess.Popen([str(TEST_PY), "app.py"], cwd=str(PROJECT), env=env,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace")
reader = threading.Thread(target=lambda: [logs.append(l.rstrip()) for l in proc.stdout],
                          daemon=True)
reader.start()
watcher = RamWatcher(proc.pid).start()

api = f"http://127.0.0.1:{API_PORT}"
ui_url = f"http://127.0.0.1:{GRADIO_PORT}/"
t0 = time.time()
ui_s = None
ready_s = None
ready_ok = False
recovery_s = None
killed = []

# /ready est echantillonne des le premier instant : le tester seulement apres l'affichage de
# l'interface reviendrait a mesurer un etat deja pret et a conclure a tort que le gate n'existe pas.
ready_samples = []
sampler_state = {}


def _sample_ready():
    while proc.poll() is None:
        code, body = http(f"{api}/ready", timeout=3)
        ready_samples.append((round(time.time() - t0, 1), code))
        if code == 200:
            sampler_state["ready_at"] = ready_samples[-1][0]
            sampler_state["body"] = body
            return
        time.sleep(0.5)


sampler = threading.Thread(target=_sample_ready, daemon=True)
sampler.start()

try:
    # --- 1. l'interface devient accessible
    ui_code, ui_html = 0, ""
    while time.time() - t0 < 240:
        ui_code, ui_html = http(ui_url, timeout=4)
        if ui_code == 200:
            ui_s = round(time.time() - t0, 1)
            break
        if proc.poll() is not None:
            ui_code = -1
            break
        time.sleep(1)
    record("app.py expose l'interface publique sans attendre la fin du chargement",
           ui_code == 200 and ui_s is not None,
           f"page HTTP {ui_code} après {ui_s}s (Gradio + backend dans le même conteneur) "
           f"sortie={proc.returncode} fin_log={logs[-3:]}")

    # --- 2. pendant ce temps, aucune question ne peut etre servie
    while not ready_samples and time.time() - t0 < 60:
        time.sleep(0.4)
    refused = [t for t, c in ready_samples if c != 200]
    first_200 = sampler_state.get("ready_at")
    # Le port HTTP n'ouvre qu'une fois le startup event termine : avant la prette, le visiteur
    # obtient donc une connexion refusee (code 0) ou un 503, jamais un 200 trompeur.
    record("avant la préparation, /ready n'a jamais répondu 200 (connexion refusée ou 503)",
           bool(refused) and all(c != 200 for t, c in ready_samples
                                 if first_200 is None or t < first_200),
           f"échantillons avant prêt={[(t, c) for t, c in ready_samples if first_200 is None or t <= first_200][:8]}")

    # --- 2 bis. attribution de la mesure : le repondeur doit etre notre propre backend
    listeners = set(uvicorn_pids(API_PORT))
    ours = tree_pids(proc.pid)
    record("le backend mesuré appartient bien à l'arbre du app.py lancé ici",
           bool(listeners) and bool(listeners & ours),
           f"écoute={sorted(listeners)} arbre app.py={sorted(ours)}")

    # --- 3. etat reellement pret
    while first_200 is None and time.time() - t0 < 300:
        time.sleep(1)
        first_200 = sampler_state.get("ready_at")
    ready_ok = first_200 is not None
    ready_s = first_200
    ready_body = sampler_state.get("body", "")
    record("le pipeline devient réellement opérationnel (index + fournisseur sondé)",
           ready_ok, f"/ready=200 à {ready_s}s body={ready_body[:160]}")
    # Le code ne conditionne pas demo.launch() a /ready : ce controle mesure l'ordre reel des
    # deux evenements sans exiger un ordre particulier (un cache chaud peut rendre le pipeline
    # plus rapide que Gradio, ce qui ne prouverait pas une régression).
    record("l'interface publique s'affiche sans attendre le pipeline (délai mesuré)",
           ui_s is not None and ui_s <= 90,
           f"ui={ui_s}s prêt={ready_s}s — interface {'avant' if (ui_s and ready_s and ui_s < ready_s) else 'après'} "
           f"l'état prêt; demo.launch n'est pas gardé par /ready")

    # --- 4. une question traverse le backend demarre par app.py
    code, body = http(f"{api}/chat", timeout=180,
                      data=json.dumps({"question": "Quelles certifications NovaTech a-t-elle ?",
                                       "response_language": "fr", "session_id": "boot-1"}).encode())
    # Le texte vient du bouchon : il ne peut pas conter les « p. N » que Groq produit.
    # Ce que ce controle prouve est donc structurel : la requete traverse Gradio -> FastAPI
    # -> graphe -> base vectorielle et revient avec des sources reelles du PDF.
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        payload = {}
    srcs = payload.get("sources") or []
    record("question -> backend lancé par app.py -> 200 avec sources documentaires paginées "
           "(réponse texte produite par le bouchon, pas par Groq)",
           code == 200 and bool(srcs) and all(re.search(r"p\. \d+", s) for s in srcs),
           f"code={code} sources={srcs[:4]}")

    # --- 5. le superviseur relance un backend tué
    killed = [p for p in uvicorn_pids(API_PORT) if p != proc.pid]
    for pid in killed:
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, text=True)
    killed_at = time.time()
    while time.time() - killed_at < 240:
        c, _ = http(f"{api}/ready", timeout=4)
        if c in (200, 503):
            recovery_s = round(time.time() - killed_at, 1)
            break
        time.sleep(2)
    relaunched = [l for l in logs if "relance" in l]
    record("backend tué -> le superviseur de app.py le relance et le service répond",
           bool(killed) and recovery_s is not None and bool(relaunched),
           f"tués={killed} récupéré après {recovery_s}s log={relaunched[-1:]}")
    code2, body2 = http(f"{api}/chat", timeout=180,
                        data=json.dumps({"question": "Quelle remise pour un engagement de 36 mois ?",
                                         "response_language": "fr", "session_id": "boot-2"}).encode())
    record("après relance, le service répond à nouveau", code2 == 200, f"code={code2}")

    # --- 6. rien de sensible dans la page publique
    c3, html = http(ui_url, timeout=6)
    record("aucune clé ni traceback dans la page publique", c3 == 200 and not LEAK.search(html),
           f"len={len(html)}")
finally:
    watcher.stop()
    proc.terminate()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
    stub.shutdown()
    for pid in uvicorn_pids(API_PORT):
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, text=True)

boot_log = [l for l in logs if "[boot]" in l or "[supervisor]" in l]
print("\n--- lignes [boot]/[supervisor] du Space ---")
for line in boot_log[:20]:
    print(" ", line)
passed = sum(1 for r in results if r["ok"])
print(f"\nRAM app.py (arbre complet) : {json.dumps(watcher.summary(), ensure_ascii=False)}")
print(f"=========== {passed}/{len(results)} CONTRÔLES DE DÉMARRAGE ===========")
(LOGS / "test_boot.json").write_text(
    json.dumps({"passed": passed, "total": len(results), "results": results,
                "ports": {"gradio": GRADIO_PORT, "api": API_PORT, "stub": STUB_PORT},
                "interpreter": str(TEST_PY),
                "ui_available_seconds": ui_s, "pipeline_ready_seconds": ready_s,
                "ready_samples": ready_samples[:40],
                "backend_killed": killed, "recovery_seconds": recovery_s,
                "ram": watcher.summary(), "boot_log": boot_log[:40]},
               indent=2, ensure_ascii=False), encoding="utf-8")
sys.exit(0 if passed == len(results) else 1)
