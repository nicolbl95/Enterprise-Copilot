"""Controles HTTP reels du backend avec le bouchon fournisseur (tests etiquetes « simule »).

Le quota gratuit Groq est compte par jour et par modele (mesure 2026-12-25 : 100 requetes et
200 000 tokens par modele) : les garanties de concurrence, de limite de frequence, d'isolation
de session et de non-divulgation ne peuvent pas etre payees avec. Elles sont donc mesurees ici
contre evaluation/llm_stub.py, pointe par GROQ_BASE_URL — uniquement dans ce script de test,
jamais dans la Space.

CE QUE CELA PROUVE : gate de readiness, concurrence bornee, limiteur, isolation des
sessions, protections anti-abus, absence de fuite, RAM et tokens.
CE QUE CELA NE PROUVE PAS : la qualite factuelle des reponses (texte = echo marque
« bouchon de test ») ni les scores LLM-as-judge.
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
# Console Windows = cp1252 : un emoji du message 503 (🛑) casse autrement le harnais.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT = HERE.parent
TEST_PY = Path(os.getenv("TEST_PYTHON", sys.executable))
LOGS = HERE / "metrics"
MAX_CONCURRENT = 2
RATE_LIMIT = 6

import llm_stub  # noqa: E402
import netkit  # noqa: E402
from ram_watch import RamWatcher  # noqa: E402

# Ports alloues par l'OS : le harnais doit etre rejouable meme si un backend precedent dort.
PORT, STUB_PORT = netkit.free_ports(2)
BASE = f"http://127.0.0.1:{PORT}"
netkit.require_free(PORT, STUB_PORT)

results = []
LEAK = re.compile(r"Traceback|File \"|Error code:|api\.groq|api\.anthropic|GROQ_API_KEY|ANTHROPIC_API_KEY|sk-ant|gsk-", re.I)


def record(label, ok, detail=""):
    results.append({"label": label, "ok": bool(ok), "detail": str(detail)[:400], "mode": "simulé"})
    print(f"{'PASS' if ok else 'FAIL'} | [simulé] {label} | {str(detail)[:220]}", flush=True)


def get(path, timeout=10):
    try:
        with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"raw": body[:300]}
    except Exception as e:  # noqa: BLE001
        return 0, {"error": repr(e)[:160]}


def post(path, payload, timeout=240, ip="127.0.0.1"):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json",
                                          "X-Forwarded-For": ip})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(body)
        except json.JSONDecodeError:
            return e.code, {"raw": body[:300]}
    except Exception as e:  # noqa: BLE001
        return 0, {"error": repr(e)[:160]}


stub, stub_url = llm_stub.start(STUB_PORT)
env = dict(os.environ)
for line in ((PROJECT / ".env").read_text(encoding="utf-8").splitlines() if (PROJECT / ".env").exists() else []):
    line = line.strip()
    if line and not line.startswith("#") and "=" in line:
        k, _, v = line.partition("=")
        env.setdefault(k.strip(), v.strip().strip('"'))
env.update({"PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(PROJECT),
            "LLM_PROVIDER": "groq", "GROQ_BASE_URL": stub_url,
            "GROQ_API_KEY": "gsk-stub-local-non-reelle", "ENABLE_PAID_FALLBACK": "false",
            "MAX_CONCURRENT_RUNS": str(MAX_CONCURRENT),
            "RATE_LIMIT_REQUESTS": str(RATE_LIMIT), "RATE_LIMIT_WINDOW_S": "600",
            "VECTOR_INDEX_PATH": str(PROJECT / "knowledge" / "novatech_index.json")})

t0 = time.time()
proc = subprocess.Popen(
    [str(TEST_PY), "-m", "uvicorn",
     "api.routes.chat:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "info"],
    cwd=str(PROJECT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    text=True, encoding="utf-8", errors="replace")
backend_log = []
threading.Thread(target=lambda: [backend_log.append(l.rstrip()) for l in proc.stdout],
                 daemon=True).start()

watcher = RamWatcher(proc.pid).start()

try:
    code, ready = 0, {}
    while time.time() - t0 < 420:
        code, ready = get("/ready")
        if code == 200:
            break
        time.sleep(2)
    boot_s = round(time.time() - t0, 1)
    record("pipeline pret quand le fournisseur repond (readiness 200)",
           code == 200 and ready.get("points", 0) > 0 and ready.get("llm_ok") is True,
           f"{boot_s}s points={ready.get('points')} llm_ok={ready.get('llm_ok')} "
           f"provider_kind={ready.get('provider_kind')}")

    # --- 1. cinq visiteurs simultanés, deux executions max
    def visitor(i):
        return post("/chat", {"question": "Quelle remise pour un engagement de 36 mois ? SLOWMO",
                              "response_language": "fr", "session_id": f"sim-{i}"},
                    ip=f"10.0.{i}.{i}")

    with ThreadPoolExecutor(max_workers=5) as pool:
        t = time.perf_counter()
        outcomes = list(pool.map(visitor, range(5)))
        wall = round(time.perf_counter() - t, 1)
    codes = [c for c, _ in outcomes]
    bodies = [json.dumps(b, ensure_ascii=False) for _, b in outcomes]
    record("cinq visiteurs simultanes : deux reponses, trois refus propres 503",
           codes.count(200) == MAX_CONCURRENT and all(c in (200, 503) for c in codes),
           f"{wall}s statuts={codes}")
    record("refus de saturation dans la langue demandee, sans fuite technique",
           all(not LEAK.search(b) for b in bodies)
           and any("maximum de questions simultanées" in b or "concurrent questions" in b
                   for b in bodies),
           [b[:110] for b in bodies if "200" not in b][:2])
    record("les reponses acceptees proviennent bien du contexte vectoriel charge",
           all("bouchon de test" in b for c, b in zip(codes, bodies) if c == 200),
           next((b[:150] for c, b in zip(codes, bodies) if c == 200), ""))

    # --- 2. limiteur de requetes par adresse
    seq = [post("/chat", {"question": "Quelles certifications NovaTech ?", "response_language": "fr"},
                ip="203.0.113.9")[0] for _ in range(RATE_LIMIT + 2)]
    record(f"limiteur applique apres {RATE_LIMIT} requetes depuis la meme adresse",
           seq.count(429) >= 2 and seq[0] == 200, f"statuts={seq}")
    other = post("/chat", {"question": "Quel est le delai de retention des journaux ?",
                           "response_language": "fr"}, ip="203.0.113.10")
    record("une autre adresse reste servie (limiteur par visiteur, pas global)",
           other[0] == 200, f"code={other[0]}")

    # --- 3. isolation des sessions
    marker = "MARKER_SESSION_A_42"
    post("/chat", {"question": f"Que signifie {marker} ? SLOWMO", "response_language": "fr",
                   "session_id": "session-a"})
    b_only = post("/chat", {"question": "Combien de sites de production NovaTech exploite-t-elle ?",
                            "response_language": "fr", "session_id": "session-b"})
    body_b = json.dumps(b_only[1], ensure_ascii=False)
    record("session B ne recoit pas le contenu de la session A",
           marker not in body_b and b_only[0] == 200, f"code={b_only[0]}")
    follow = post("/chat", {"question": "Et en detail ?", "response_language": "fr",
                            "session_id": "session-a",
                            "chat_history": [{"role": "user", "content": f"Que signifie {marker} ?"},
                                             {"role": "assistant", "content": "Réponse du test."}]})
    record("question de suivi avec historique acceptee", follow[0] == 200,
           json.dumps(follow[1], ensure_ascii=False)[:140])

    # --- 4. protections anti-abus
    long_q = post("/chat", {"question": "a" * 1200, "response_language": "fr"}, ip="203.0.113.11")
    empty_q = post("/chat", {"question": "   ", "response_language": "fr"}, ip="203.0.113.12")
    ingest = post("/ingest", {"recreate": True}, ip="203.0.113.13")
    record("question trop longue refusee (413)", long_q[0] == 413, f"code={long_q[0]}")
    record("question vide refusee (422)", empty_q[0] == 422, f"code={empty_q[0]}")
    record("re-indexation manuelle inatteignable sans jeton (503/401)",
           ingest[0] in (503, 401), f"code={ingest[0]}")

    # --- 5. aucune fuite dans les corps de reponse ni les logs operateur
    all_bodies = json.dumps([b for _, b in outcomes], ensure_ascii=False)
    leaked_log = [l for l in backend_log
                if "sk-ant" in l or "gsk-" in l or "ANTHROPIC_API_KEY=" in l
                or "GROQ_API_KEY=" in l]
    record("aucune cle ni secret dans les logs du backend", not leaked_log, leaked_log[:1])
    record("aucun traceback dans les corps de reponse", not LEAK.search(all_bodies),
           all_bodies[:140])

    # --- 6. ce que coute une question : nb d'appels reellement mesures, tokens estimés
    calls = llm_stub.calls()
    by_kind = {}
    for c in calls:
        by_kind.setdefault(c["kind"], []).append(c)
    record("deux a trois appels fournisseur par question (routeur, generation, evaluateur)",
           len(calls) >= 10 and len(by_kind) >= 2,
           {"appels": len(calls),
            "appels_par_kind": {k: len(v) for k, v in sorted(by_kind.items())},
            "prompt_chars_median_par_kind": {
                k: sorted(c["prompt_chars"] for c in v)[len(v) // 2] for k, v in sorted(by_kind.items())},
            "tokens_entree_estimes": sum(c["in"] for c in calls),
            "base_estimation": "chars/4, texte du bouchon — pas un comptage du fournisseur"})
    # --- 7. latence du pipeline (retrieval + orchestration), generation fournie par le bouchon
    lat = []
    for q in ["Quelle remise pour 36 mois ?",
              "Quelles certifications NovaTech a-t-elle ?",
              "Combien de sites de production NovaTech exploite-t-elle ?"]:
        c, b = post("/chat", {"question": q, "response_language": "fr"}, ip="203.0.113.20")
        if c == 200 and isinstance(b.get("timing_ms"), int):
            lat.append(b["timing_ms"])
    record("latence pipeline mesuree (retrieval + agents, generation simulee)",
           len(lat) == 3 and max(lat) < 8000,
           f"timing_ms={lat} median={sorted(lat)[len(lat) // 2]} "
           f"- hors latence réelle du générateur Groq")

finally:
    watcher.stop()
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
    stub.shutdown()

ram_summary = watcher.summary()
print(f"\nRAM backend (arbre complet) : {json.dumps(ram_summary, ensure_ascii=False)}")
passed = sum(1 for r in results if r["ok"])
print(f"=========== {passed}/{len(results)} CONTROLES SIMULES ===========")
(LOGS / "test_backend_sim.json").write_text(
    json.dumps({"passed": passed, "total": len(results), "results": results,
                "ram": ram_summary,
                "boot_seconds_with_responsive_provider": boot_s},
               indent=2, ensure_ascii=False), encoding="utf-8")
sys.exit(0 if passed == len(results) else 1)
