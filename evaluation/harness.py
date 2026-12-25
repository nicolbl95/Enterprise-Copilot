"""Injection de pannes : phases in-processus (rapides) puis phases serveur HTTP.

Etiquette de chaque resultat :
  [in-process]  vrai code, vrai Qdrant embarque, vraie injection au niveau transport ;
  [serveur]     vrai processus uvicorn demarre avec un environnement degrade ;
  [production]  jamais ici -- voir la validation publique finale.

Le texte genere par Claude n'est jamais remplace par une reponse ecrite a la main. Les
phases in-processus et serveur A/B/D/E pointent toutefois ANTHROPIC_BASE_URL vers
evaluation/llm_stub.py, parce que le compte de developpement est a zero credit et qu'un pipeline
non pret empecherait d'exercer la concurrence, la limite de frequence, les branches du
grader et la tolerance Langfuse : ces lignes-la verifient l'orchestration et les chemins
d'erreur reels (transport, fichiers, processus, sockets), pas la qualite du texte rendu.
Chaque resultat porte alors un champ `provider` qui le dit.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Console Windows = cp1252 : un emoji du message 503 (🛑) casse autrement le harnais.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT = HERE.parent
TEST_PY = Path(os.getenv("TEST_PYTHON", sys.executable))
# Interpreteur de test (TEST_PYTHON) : `python` peut designer un Python systeme sans qdrant_client, ce qui
# fait echouer le boot du backend et rend toute mesure fausse.
LOGS = HERE / "metrics"
LOGS.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(HERE), str(HERE.parent)]

import llm_stub  # noqa: E402
import netkit  # noqa: E402

# Cinq backends degrades et deux bouchons, chacun sur son port : un port deja ecoute par un
# backend d'une execution precedente ferait mesurer le mauvais processus.
LANGFUSE_PORT, CLOUD_PORT, AUTH_PORT, RATE_PORT, LIVE_PORT, STUB_A, STUB_B = netkit.free_ports(7)

results = []


def record(name, ok, detail="", kind="in-process"):
    results.append({"test": name, "pass": bool(ok), "detail": str(detail)[:300], "kind": kind})
    print(f"{'PASS' if ok else 'FAIL'} | [{kind}] {name} | {str(detail)[:190]}")


def load_project():
    sys.path.insert(0, str(PROJECT))
    os.chdir(PROJECT)


# ====================================================================
# PHASE A -- in-processus (lancee par le venv du projet)
# ====================================================================

def phase_inprocess():
    load_project()
    from core import vector_store as vs

    # Le generateur est pointe vers evaluation/llm_stub.py : les credits Anthropic du compte de
    # developpement sont epuises, donc aucun des tests de ce phase ne peut s'exercer contre
    # api.anthropic.com. Ce qui est mesure ici reste reel (reseau, fichiers, processus,
    # classification d'erreurs) ; seul le texte genere vient du bouchon.
    stub, stub_url = llm_stub.start(STUB_A)
    os.environ["ANTHROPIC_BASE_URL"] = stub_url
    first = len(results)

    try:
        run_inprocess_checks(vs)
    finally:
        stub.shutdown()
        os.environ.pop("ANTHROPIC_BASE_URL", None)
        for r in results[first:]:
            r["provider"] = "bouchon local (credits Anthropic epuises)"


def run_inprocess_checks(vs_module):
    vs = vs_module
    scratch = LOGS / "_fault_index.json"

    def fresh_index(payload=None, raw_text=None):
        scratch.unlink(missing_ok=True)
        if payload is not None:
            if raw_text is not None:
                scratch.write_text(raw_text, encoding="utf-8")
            else:
                scratch.write_text(json.dumps(payload), encoding="utf-8")
        for name in [m for m in list(sys.modules) if m == "core" or m.startswith("core.")]:
            del sys.modules[name]
        os.environ["VECTOR_INDEX_PATH"] = str(scratch)
        import importlib
        module = importlib.import_module("core.vector_store")
        started = time.perf_counter()
        module.initialise("fault")
        return module, round(time.perf_counter() - started, 1)

    # --- 1. index absent -> reconstruction automatique
    module, elapsed = fresh_index()
    st = module.status()
    record("index absent -> reconstruction automatique",
           st["index_origin"] == "rebuilt" and st["points"] > 0,
           f"origin={st['index_origin']} points={st['points']} {elapsed}s")

    # --- 2. index corrompu (JSON invalide) -> reconstruction
    module, elapsed = fresh_index(payload={}, raw_text='{"points": [ TRONQUE')
    st = module.status()
    record("index corrompu -> reconstruction automatique",
           st["index_origin"] == "rebuilt" and st["points"] > 0,
           f"origin={st['index_origin']} points={st['points']} {elapsed}s")

    # --- 3. index incompatible (mauvaise dimension + chunker peime) -> reconstruction
    bogus = {"schema_version": 999, "chunker_version": "autre", "points": [
        {"id": 0, "file_name": "X.pdf", "page": 1, "text": "du texte", "vector": [0.1] * 8}]}
    module, elapsed = fresh_index(payload=bogus)
    st = module.status()
    record("index incompatible (dimension/version) -> reconstruction",
           st["index_origin"] == "rebuilt" and st["points"] > 0,
           f"origin={st['index_origin']} points={st['points']} {elapsed}s")

    # --- 4. Qdrant Cloud force mais mort -> repli embarque (panne reelle du 24 dec.)
    for name in [m for m in list(sys.modules) if m == "core" or m.startswith("core.")]:
        del sys.modules[name]
    os.environ.update({
        "QDRANT_PREFER_CLOUD": "true",
        "QDRANT_URL": "https://5599ca67-cb53-4302-bc40-adb0f153dc03.sa-east-1-0.aws.cloud.qdrant.io",
        "QDRANT_TIMEOUT": "6",
        "VECTOR_INDEX_PATH": str(LOGS / "_fault_cloud.json"),
    })
    (LOGS / "_fault_cloud.json").unlink(missing_ok=True)
    import importlib
    vs_cloud = importlib.import_module("core.vector_store")
    started = time.perf_counter()
    vs_cloud.initialise("fault-cloud")
    st = vs_cloud.status()
    os.environ.pop("QDRANT_PREFER_CLOUD", None)
    record("Qdrant Cloud mort -> repli embarque + recherche fonctionnelle",
           st["backend"] == "qdrant_embedded" and len(vs_cloud.search("certifications", 3, "fault")) > 0,
           f"backend={st['backend']} en {time.perf_counter()-started:.1f}s")

    # --- 5. question hors sujet -> aucune source documentaire affichee
    # IMPORTANT (mesure, logs/score_bands.json) : avec bge-small-en-v1.5 les scores
    # top-1 se chevauchent (pertinent median 0.687, hors sujet 0.577, absent 0.689).
    # Un seuil absolu ne peut donc pas juger la pertinence : ce role est devolu au
    # grader LLM. Le test verifie le comportement de bout en bout, pas un score.
    from agents import orchestrator

    hits = vs_cloud.search("kodek zxcv blorp 9182", top_k=5, request_id="fault")
    record("recherche brute : le floor n'est pas un juge de pertinence (informatif)",
           len(hits) == 5, f"top1={round(hits[0]['score'], 3)} floor={orchestrator.SIMILARITY_FLOOR}")

    # Le bouchon ne juge pas la pertinence : la decision « NON » du grader est injectee ici
    # pour exercer la branche web_search. Le jugement reel du grader est mesure avec un
    # vrai Claude dans logs/grader_decisions.json (23/23 decisions correctes).
    off_call = {"n": 0}
    real_call = orchestrator.call_llm

    def stub_router(request_id, kind, **kw):
        if kind == "router":
            off_call["n"] += 1
            return "NON"
        return real_call(request_id, kind, **kw)

    orchestrator.call_llm = stub_router
    try:
        out_off = orchestrator.run_agentic_rag(
            "Qui a gagné la coupe du monde de football 2022 ?",
            session_id="fault-off", response_language="fr", request_id="fault-off")
    finally:
        orchestrator.call_llm = real_call
    cited = [s for s in out_off["sources"] if "NovaTech.pdf" in s]
    record("grader dit NON -> web_search, aucune page NovaTech citee comme preuve",
           not cited and off_call["n"] == 1,
           f"sources={out_off['sources']} answer={out_off['answer'][:110]!r}")

    # --- 6. panne du fournisseur LLM pendant l'evaluation -> reponse conservee
    import anthropic

    original = orchestrator.call_llm

    def failing_call(request_id, kind, **kw):
        if kind == "evaluate":
            raise anthropic.APIConnectionError(request=urllib.request.Request("https://api.anthropic.com"))
        return original(request_id, kind, **kw)

    orchestrator.call_llm = failing_call
    try:
        out = orchestrator.run_agentic_rag(
            "Quelle remise obtient-on avec un engagement de 36 mois ?",
            session_id="fault-eval", response_language="fr", request_id="fault-eval")
    finally:
        orchestrator.call_llm = original
    record("agent evaluateur en panne -> reponse conservee, evaluation declaree indisponible",
           bool(out["answer"]) and out["evaluation"] is None
           and "Évaluation indisponible" in out["steps"],
           f"answer={out['answer'][:90]!r} eval={out['evaluation']} steps={out['steps']}")

    # --- 7. panne du routeur -> generation directe depuis les documents
    def failing_router(request_id, kind, **kw):
        if kind == "router":
            raise anthropic.APITimeoutError(request=urllib.request.Request("https://api.anthropic.com"))
        return original(request_id, kind, **kw)

    orchestrator.call_llm = failing_router
    try:
        out = orchestrator.run_agentic_rag(
            "Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?",
            session_id="fault-router", response_language="fr", request_id="fault-router")
    finally:
        orchestrator.call_llm = original
    record("routeur en panne -> reponse quand meme generee depuis les documents",
           bool(out["answer"]) and len(out["sources"]) > 0,
           f"sources={out['sources'][:3]} answer={out['answer'][:80]!r}")

    # --- 8. 503 transitoire -> le retry borne du SDK really
    # Le retry ne peut pas etre injecte dans call_llm (il est interne au SDK) :
    # on branche un transport httpx reel qui echoue deux fois puis reussit.
    import httpx

    attempts = {"n": 0}

    def flaky_transport(request):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            return httpx.Response(503, json={"type": "error",
                                             "error": {"type": "overloaded_error",
                                                       "message": "Overloaded"}})
        return httpx.Response(200, json={
            "id": "msg_fault_retry", "type": "message", "role": "assistant",
            "model": orchestrator.ANTHROPIC_MODEL,
            "content": [{"type": "text", "text": "Réponse obtenue après retries."}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 21, "output_tokens": 8}})

    flaky_client = anthropic.Anthropic(
        api_key=os.environ.get("ANTHROPIC_API_KEY", "sk-ant-placeholder"),
        http_client=httpx.Client(transport=httpx.MockTransport(flaky_transport),
                                 base_url="https://api.anthropic.com"))
    real_client = orchestrator.get_anthropic_client()
    orchestrator._anthropic_client = flaky_client
    try:
        text = orchestrator.call_llm("fault-retry", "generate", max_tokens=32,
                                     messages=[{"role": "user", "content": "ping"}])
    finally:
        orchestrator._anthropic_client = real_client
    expected_attempts = 1 + orchestrator.LLM_MAX_RETRIES
    record("503 transitoire -> retry SDK borne puis reponse",
           attempts["n"] == expected_attempts and "retries" in text,
           f"tentatives={attempts['n']} max_retries={orchestrator.LLM_MAX_RETRIES} text={text[:40]!r}")

    # --- 8b. coupure reseau persistante sur generate -> echec classe, jamais un 200 menteur
    calls = {"n": 0}

    def failing_generate(request_id, kind, **kw):
        if kind == "generate":
            calls["n"] += 1
            raise anthropic.APIConnectionError(
                request=urllib.request.Request("https://api.anthropic.com"))
        return original(request_id, kind, **kw)

    orchestrator.call_llm = failing_generate
    try:
        out, raised = {}, None
        try:
            out = orchestrator.run_agentic_rag(
                "Quel est le délai de première réponse pour le support Business Critical ?",
                session_id="fault-flaky", response_language="fr", request_id="fault-flaky")
            raised = None
        except Exception as exc:  # noqa: BLE001
            raised = exc
        info = orchestrator.classify_llm_error(raised) if raised else {}
        record("réseau Anthropic coupé sur generate -> erreur retryable remonte",
               raised is not None and info.get("retryable") is True and not out.get("answer"),
               f"type={type(raised).__name__} meaning={info.get('meaning')} "
               f"retryable={info.get('retryable')} tentative={calls['n']}")
    finally:
        orchestrator.call_llm = original

    # --- 9. cle API refusee (401 reel) -> erreur non retryable, aucune tentativ
    # supplementaire du SDK
    denied = {"n": 0}

    def deny_transport(request):
        denied["n"] += 1
        return httpx.Response(401, json={"type": "error",
                                         "error": {"type": "authentication_error",
                                                   "message": "invalid x-api-key"}})

    denied_client = anthropic.Anthropic(
        api_key="sk-ant-invalide-pour-le-test",
        http_client=httpx.Client(transport=httpx.MockTransport(deny_transport),
                                 base_url="https://api.anthropic.com"))
    orchestrator._anthropic_client = denied_client
    per_step = {}

    def counting(request_id, kind, **kw):
        per_step[kind] = per_step.get(kind, 0) + 1
        return original(request_id, kind, **kw)

    orchestrator.call_llm = counting
    try:
        try:
            orchestrator.run_agentic_rag("Quelle remise pour 36 mois ?",
                                         request_id="fault-auth")
            raised = None
        except Exception as exc:  # noqa: BLE001
            raised = exc
        info = orchestrator.classify_llm_error(raised) if raised else {}
        # Ce qu'on vérifie est l'absence de retry SDK : le graphe appelle le fournisseur N fois
        # (routeur, generation, evaluateur) et chaque appel doit correspondre a exactement une
        # tentative HTTP. total == nombre d'appels prouve qu'aucun 401 n'a ete retente.
        call_sites = sum(v for k, v in per_step.items() if k in ("router", "generate", "evaluate"))
        record("401 réel -> erreur classée 'clé invalide', non retryable, jamais retentée",
               raised is not None and info.get("http_status") == 401
               and info.get("retryable") is False and denied["n"] == call_sites and call_sites >= 1
               and not re.search(r"sk-ant|Traceback", json.dumps(info, ensure_ascii=False)),
               f"type={type(raised).__name__} status={info.get('http_status')} "
               f"meaning={info.get('meaning')} appels_llm={per_step} tentatives_http={denied['n']}")
    finally:
        orchestrator.call_llm = original
        orchestrator._anthropic_client = real_client

    # --- 10. Langfuse injoignable -> le graphe repond
    import core.graph as graph_module

    os.environ["LANGFUSE_BASE_URL"] = "http://127.0.0.1:9"
    for name in [m for m in list(sys.modules) if m == "core" or m.startswith("core.")]:
        del sys.modules[name]
    os.environ["VECTOR_INDEX_PATH"] = str(scratch)
    graph2 = importlib.import_module("core.graph")
    probe = graph2._probe_langfuse("fault")
    out = graph2.run_copilot("Quel est le budget formation annuel par collaborateur ?",
                             request_id="fault-langfuse", response_language="fr")
    record("Langfuse injoignable -> sonde 'degrade' et reponse generee quand meme",
           bool(out["answer"]) and probe.get("mode") in ("degrade", "desactive"),
           f"probe={probe} answer={out['answer'][:80]!r}")
    os.environ.pop("LANGFUSE_BASE_URL", None)

    # --- 11. panne fournisseur enveloppee par le graphe -> jamais un 500 « erreur interne »
    # Regression mesuree : la grille reelle du 24/12 a vu six controles echouer avec un 500
    # « Traitement interrompu » alors que la cause etait un credit Anthropic epuise (400)
    # remonte a travers LangGraph. Le visiteur cherchait donc un bug de ce cote-ci.
    import anthropic
    import httpx
    from api.routes import chat as chat_module
    from core.telemetry import describe_exception

    resp = httpx.Response(400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
                          json={"type": "error", "error": {"type": "invalid_request_error",
                                                            "message": "Your credit balance is too low"}})
    provider_exc = anthropic.BadRequestError(
        "Error code: 400 - {'type': 'error', 'error': {'type': 'invalid_request_error', "
        "'message': 'Your credit balance is too low to access the Anthropic API. Please go to "
        "Plans & Billing to upgrade or purchase credits.'}}",
        response=resp, body={"type": "error"})
    wrapped = RuntimeError("No user question found in the request")
    wrapped.__cause__ = provider_exc
    info = describe_exception(wrapped)
    details = chat_module.classify_llm_error(wrapped)
    gate = chat_module.note_permanent_provider_failure("fault-wrap", wrapped)
    record("panne fournisseur enveloppée -> classée fournisseur (502), verrou posé, jamais 500",
           info["provider_error"] is True and info["http_status"] == 400
           and info["error_type"] == "BadRequestError" and details["kind"] == "permanent"
           and bool(gate) and chat_module._provider_error["kind"] == "billing",
           f"type={info['error_type']} status={info['http_status']} kind={details['kind']} "
           f"gate={gate!r} ready={chat_module._pipeline_ready.is_set()}")

    return bool([r for r in results if not r["pass"]])


# ====================================================================
# PHASE B -- serveurs HTTP reels avec environnement degrade
# ====================================================================

class Server:
    def __init__(self, port, extra_env):
        self.port = port
        self.base = f"http://127.0.0.1:{port}"
        self.logs = []
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.update(extra_env)
        self.proc = subprocess.Popen(
            [str(TEST_PY), "-m", "uvicorn", "api.routes.chat:app",
             "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(PROJECT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace")

        def pump():
            for line in iter(self.proc.stdout.readline, ""):
                self.logs.append(line.rstrip())

        threading.Thread(target=pump, daemon=True).start()

    def wait_health(self, timeout=90):
        end = time.time() + timeout
        while time.time() < end:
            try:
                if urllib.request.urlopen(f"{self.base}/health", timeout=3).status == 200:
                    return True
            except Exception:  # noqa: BLE001
                if self.proc.poll() is not None:
                    return False
                time.sleep(1)
        return False

    def wait_ready(self, timeout=300):
        """/ready peut legitimately rester 503 pendant un rebuild complet (~40s)."""
        end = time.time() + timeout
        code, body = 0, ""
        while time.time() < end:
            code, body = self.get("/ready")
            if code == 200:
                return json.loads(body)
            if self.proc.poll() is not None:
                return {"dead": self.proc.returncode, "logs": self.logs[-12:]}
            time.sleep(2)
        return json.loads(body) if body.startswith("{") else {"timeout": body[:200]}

    def get(self, path, timeout=10):
        import urllib.error
        try:
            with urllib.request.urlopen(f"{self.base}{path}", timeout=timeout) as r:
                return r.status, r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode("utf-8", "replace")
        except Exception as exc:  # noqa: BLE001 - connexion refusee = service arrete
            return 0, f"{type(exc).__name__}: {exc}"

    def post(self, path, payload, timeout=200, headers=None):
        import urllib.error
        data = json.dumps(payload).encode()
        req = urllib.request.Request(f"{self.base}{path}", data=data, method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:
                body = json.loads(body)
            except json.JSONDecodeError:
                pass
            return exc.code, body

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def phase_servers():
    # Le compte Claude local est a zero credit : les tests A/B/D/E exigent un pipeline pret,
    # donc un fournisseur qui repond. Le bouchon local ne remplace que la generation ; la
    # retrieval, les sources, la concurrence et le rate limit restent reellement exerces.
    stub, stub_url = llm_stub.start(STUB_B)
    live = {"ANTHROPIC_BASE_URL": stub_url}

    # --- A. Langfuse injoignable sur un vrai processus
    s = Server(LANGFUSE_PORT, {"LANGFUSE_BASE_URL": "http://127.0.0.1:9", "PYTHONPATH": str(PROJECT), **live})
    alive = s.wait_health()
    ready = s.wait_ready()
    code = 200 if ready.get("pipeline_ready") else 503
    status, answer = s.post("/chat", {"question": "Quelles certifications NovaTech a-t-elle obtenues ?",
                                      "response_language": "fr", "session_id": "fault-langfuse"}) if alive else (0, {})
    record("serveur avec Langfuse mort -> /ready et /chat reussissent",
           code == 200 and status == 200 and bool(answer.get("sources") if isinstance(answer, dict) else False),
           f"ready={code} telemetry={ready.get('telemetry')} chat={status} "
           f"sources={(answer.get('sources') or [])[:2] if isinstance(answer, dict) else answer}",
           kind="serveur")
    s.stop()

    # --- B. Qdrant Cloud force et mort sur un vrai processus
    (LOGS / "_fault_server_cloud.json").unlink(missing_ok=True)
    s = Server(CLOUD_PORT, {"QDRANT_PREFER_CLOUD": "true", "PYTHONPATH": str(PROJECT), **live,
                      "VECTOR_INDEX_PATH": str(LOGS / "_fault_server_cloud.json")})
    alive = s.wait_health()
    ready = s.wait_ready(timeout=420)
    code = 200 if ready.get("pipeline_ready") else 503
    status, answer = s.post("/chat", {
        "question": "Which certifications has NovaTech obtained, and which ones are in progress?",
        "response_language": "en", "session_id": "fault-cloud"}) if alive else (0, {})
    ok = (code == 200 and ready.get("vector_store_backend") == "qdrant_embedded"
          and status == 200 and isinstance(answer, dict) and bool(answer.get("sources")))
    record("serveur avec Qdrant Cloud forc + mort -> demo fonctionnelle", ok,
           f"backend={ready.get('vector_store_backend')} points={ready.get('points')} chat={status} "
           f"sources={answer.get('sources') if isinstance(answer, dict) else answer}", kind="serveur")
    s.stop()

    # --- C. Cle API invalide : panne permanente du fournisseur LLM
    s = Server(AUTH_PORT, {"ANTHROPIC_API_KEY": "sk-ant-invalid-key-for-fault-test", "PYTHONPATH": str(PROJECT)})
    alive = s.wait_health()
    # Attendre la fin reelle du boot : un /ready 503 pendant la construction ne prouve
    # rien. On cherche un body qui annonce un echec de l'etape LLM.
    end = time.time() + 180
    ready = {}
    while time.time() < end:
        code, body = s.get("/ready")
        try:
            ready = json.loads(body)
        except (json.JSONDecodeError, TypeError):
            ready = {}
        if ready.get("boot_error") or ready.get("llm_ok") is False:
            break
        time.sleep(2)
    status, answer = s.post("/chat", {"question": "test de panne LLM", "response_language": "fr"})
    text = json.dumps(answer, ensure_ascii=False) if isinstance(answer, dict) else str(answer)
    leaks = bool(re.search(r"Traceback|sk-ant|anthropic\.|Error code: 401|api_key", text, re.IGNORECASE))
    record("clé API invalide -> /ready refuse (boot_error), message /chat clair sans divulgation",
           code == 503 and ready.get("llm_ok") is not True and bool(ready.get("boot_error"))
           and status == 503 and not leaks,
           f"alive={alive} ready={code} boot_error={str(ready.get('boot_error'))[:80]!r} "
           f"chat={status} body={text[:140]}", kind="serveur")
    boot_logs = "\n".join(s.logs)
    s.stop()
    record("clé API invalide -> le log de boot nomme l'étape et le service en échec",
           re.search(r"prepare\.llm|service=anthropic|pipeline NON operationnel", boot_logs) is not None,
           [l for l in s.logs if "NON operationnel" in l or "prepare.llm" in l][-1:], kind="serveur")

    # --- D. Depassement de la limite de frequence sur un vrai processus
    s = Server(RATE_PORT, {"RATE_LIMIT_REQUESTS": "2", "MAX_CONCURRENT_RUNS": "2",
                      "PYTHONPATH": str(PROJECT), **live})
    alive = s.wait_health()
    s.wait_ready()
    codes = [s.post("/chat", {"question": "x" * 12, "response_language": "fr"}, timeout=120)[0]
             for _ in range(4)]
    record("limite de frequence depassee -> HTTP 429 avec message clair",
           codes.count(429) >= 2, f"codes={codes}", kind="serveur")
    s.stop()

    # --- E. Backend tue -> plus aucune reponse HTTP (le superviseur d'app.py doit relancer)
    s = Server(LIVE_PORT, {"PYTHONPATH": str(PROJECT), **live})
    alive = s.wait_health()
    ready = s.wait_ready()
    before = s.get("/health")[0] if alive else 0
    s.stop()
    code_after, body_after = s.get("/health", timeout=4)
    record("backend FastAPI arrêté -> service réellement injoignable pour le visiteur",
           s.proc.poll() is not None and code_after == 0,
           f"avant={before} après={code_after} ({str(body_after)[:60]}) "
           f"points_avant_kill={ready.get('points')}", kind="serveur")
    stub.shutdown()


def ready_reports_llm_failure(body):
    try:
        return json.loads(body).get("llm_ok") is not True
    except json.JSONDecodeError:
        return True


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "inprocess"):
        print("\n=================== PHASE A : in-processus ===================")
        phase_inprocess()
    if mode in ("all", "servers"):
        print("\n=================== PHASE B : serveurs HTTP ==================")
        phase_servers()

    passed = sum(1 for r in results if r["pass"])
    print(f"\n=========== {passed}/{len(results)} TESTS DE PANNE PASSÉS ===========")
    out_path = LOGS / "test_faults.json"
    # En mode partiel, on merge au lieu d'ecraser : l'artefact doit garder les deux phases.
    previous = []
    if out_path.exists():
        try:
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            previous = loaded if isinstance(loaded, list) else loaded.get("results", [])
        except (json.JSONDecodeError, OSError):
            previous = []
    run_kinds = {r["kind"] for r in results}
    merged = [r for r in previous if r.get("kind") not in run_kinds] + results
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
