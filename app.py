"""Point d'entree du Space Hugging Face.

Gradio sert l'interface publique sur $PORT ; FastAPI tourne a cote en processus interne.
Le backend est lance en premier, ses logs sont remontes dans ceux du Space, puis Gradio
s'affiche des que le port HTTP du backend est a l'ecoute. La prette REELLE du pipeline
(chargeement du modele, index vectoriel, fournisseur LLM) est suivie en parallele par
_watch_readiness et affichee au visiteur par l'interface elle-meme : un simple HTTP 200
ne prouverait rien, et faire attendre le visiteur ne prouverait pas davantage.
"""

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent
PDF_PATH = PROJECT_ROOT / "interface" / "assets" / "NovaTech.pdf"

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_BASE_URL = os.environ["API_BASE_URL"] = f"http://{API_HOST}:{API_PORT}"
BOOT_DEADLINE_S = float(os.getenv("BOOT_DEADLINE_S", "420"))
MAX_BACKEND_RESTARTS = int(os.getenv("MAX_BACKEND_RESTARTS", "3"))

_process = None
_restart_count = 0
_lock = threading.Lock()


# ============================================================
# 1. DEMARRAGE DU BACKEND + REMONTEE DES LOGS
# ============================================================

def _spawn_backend():
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api.routes.chat:app",
            "--host", API_HOST,
            "--port", str(API_PORT),
            "--log-level", os.getenv("UVICORN_LOG_LEVEL", "info"),
            "--timeout-graceful-shutdown", "5",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    threading.Thread(target=_pump_logs, args=(process,), daemon=True).start()
    return process


def _pump_logs(process):
    """Reinvestit chaque ligne du backend dans les logs visibles du Space."""
    for line in iter(process.stdout.readline, ""):
        print(f"[backend] {line.rstrip()}", flush=True)
    try:
        process.stdout.close()
    except Exception:
        pass


def _wait_port_open(deadline=60.0):
    started = time.time()
    while time.time() - started < deadline:
        try:
            with socket.create_connection((API_HOST, API_PORT), 1.5):
                return True
        except OSError:
            time.sleep(0.5)
    return False


def _supervise():
    """Redemarre le backend s'il meurt de facon inattendue (OOM, crash, signal)."""
    global _process, _restart_count
    while True:
        time.sleep(5)
        with _lock:
            if _process is None or _process.poll() is None:
                continue
            if _restart_count >= MAX_BACKEND_RESTARTS:
                print(f"[supervisor] backend hors service ({_restart_count} relances), "
                      f"abandon", flush=True)
                return
            _restart_count += 1
            print(f"[supervisor] backend arrete (code {_process.returncode}), "
                  f"relance {_restart_count}/{MAX_BACKEND_RESTARTS}", flush=True)
            _process = _spawn_backend()
        _wait_port_open()


def _watch_readiness():
    """Suit la prette reelle du pipeline SANS retarder l'affichage de l'interface.

    L'interface est publique en quelques secondes et affiche son propre etat (⏳ en
    construction, pret, ou 🛑 avec la cause). Attendre /ready avant de lancer Gradio
    laisserait le visiteur devant un Space inerte pendant des minutes, y compris quand
    la cause est definitive (credits epuises) et que plus rien ne changera.
    """
    started = time.time()
    last_note = 0.0
    while time.time() - started < BOOT_DEADLINE_S:
        try:
            response = requests.get(f"{API_BASE_URL}/ready", timeout=5)
            try:
                payload = response.json()
            except ValueError:
                payload = {}
            if response.status_code == 200:
                print(f"[boot] pipeline operationnel en {time.time() - started:.1f}s : "
                      f"{payload}", flush=True)
                return
            if payload.get("provider_kind"):
                print(f"[boot] panne definitive du fournisseur apres "
                      f"{time.time() - started:.1f}s : {payload['provider_kind']} "
                      f"({payload.get('provider_error')}) — l'interface l'affiche au visiteur",
                      flush=True)
                return
            detail = response.text[:200]
        except requests.RequestException as exc:
            detail = type(exc).__name__

        elapsed = time.time() - started
        if elapsed - last_note > 15:
            last_note = elapsed
            print(f"[boot] attente du pipeline ... {elapsed:.0f}s ({detail})", flush=True)
        time.sleep(2)

    outcome = f"pipeline non operationnel apres {BOOT_DEADLINE_S}s"
    print(f"[boot] ECHEC: {outcome}", flush=True)


# ============================================================
# 2. SEQUENCE
# ============================================================

print(f"[boot] projet: {PROJECT_ROOT}", flush=True)
print(f"[boot] Python {sys.version.split()[0]} | backend {API_BASE_URL} | PORT {os.environ.get('PORT', 7860)}",
      flush=True)

with _lock:
    _process = _spawn_backend()

if _wait_port_open():
    print(f"[boot] backend HTTP a l'ecoute sur {API_BASE_URL}", flush=True)
else:
    print("[boot] ATTENTION: aucun port HTTP du backend — l'interface affichera l'etat "
          "d'erreur", flush=True)

threading.Thread(target=_watch_readiness, daemon=True).start()
threading.Thread(target=_supervise, daemon=True).start()

# ============================================================
# 3. LANCEMENT GRADIO
# ============================================================

from interface.gradio_app import CUSTOM_CSS, demo  # noqa: E402

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    allowed_paths=[str(PROJECT_ROOT / "interface" / "assets")],
    css=CUSTOM_CSS,
    quiet=False,
)
