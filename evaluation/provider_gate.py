"""Verrou de fournisseur LLM sur une panne REELLE et permanente, sur chaque transport.

Deux scenaires, deux pannes genuines — aucune n'est injectee par un bouchon :

  * `groq_cle_invalide` : une cle `GROQ_API_KEY` falsifiee fait repondre la vraie API Groq
    par un HTTP 401. C'est le cas de production vise depuis la phase 2 (Groq est le
    fournisseur par defaut) : panne durable jusqu'a l'intervention de l'operateur, donc
    readiness abaissee, questions refusees AVANT appel, aucune fuite du message fournisseur.
    Cet appel echoue sans consommer de quota : une requete refusee a l'authentification n'est
    pas factree (mesure phase 2 : le compteur restent identique apres le 401).
  * `anthropic_credit_epuise` : le compte Anthropic local a ses credits a zero (mesure
    phase 0 : HTTP 400 « Your credit balance is too low »). Le transport n'est plus actif
    que si LLM_PROVIDER=anthropic et `ENABLE_PAID_FALLBACK` explicite ; le cas est conserve parce
    qu'il prouve qu'aucune depense ne peut etre declenchee a l'insu du proprietaire.

Dans les deux cas, ce qui est verifie est identique : la cause est nommee, la base vectorielle
survit, les questions sont coupees, et rien de technique ne sort vers le visiteur.

**Ou la panne est visible n'est pas pareil, et le controle le dit.** Une cle invalide se voit des
le demarrage (GET /v1/models repond 401) : `/ready` ferme donc le pipeline sans depenser un token.
Un solde a zero ne se voit pas (GET /v1/models repond 200 — mesure phase 1, re-mesuree ici) : le
fermer au demarrage exigerait une generation de test payee, ce que le cahier des charges interdit.
La, la garantie verifiee est autre : la premiere question decouvre la panne, `/ready` bascule en
503 avec la cause, et aucune question suivante ne retente l'appel.

Usage :  python evaluation/provider_gate.py [--only groq|anthropic]
Sortie : evaluation/metrics/test_provider_gate.json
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

# Ce qui ne doit JAMAIS atteindre le visiteur, sur les deux transports.
LEAK = re.compile(
    r"Traceback|credit balance|api\.anthropic|api\.groq|req_011|BadRequestError|sk-ant|gsk_[A-Za-z0-9]{6}",
    re.I)


def dotenv():
    env = {}
    for line in (PROJECT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            env[k.strip()] = v.strip().strip('"')
    return env


DOT = dotenv()

SCENARIOS = [
    {
        # Panne visible des le demarrage : la liste des modeles Groq repond 401 sur une cle
        # falsifiee, donc `/ready` peut fermer le pipeline sans depenser un seul token.
        "name": "groq_cle_invalide",
        "env": {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "gsk_invalid_" + "x" * 32},
        "kind": "auth",
        # `cause_marker` reprend le texte emis par `core/llm.py` pour cette classe d'erreur
        # (`cle {provider} invalide ou revoquee`, llm.py:502) : le controle verifie que le log
        # operateur nomme LA cause qualifiee, pas une formulation inventee pour faire passer le test.
        "cause_marker": "cle groq invalide ou revoquee",
        "service": "groq",
        "boot_visible": True,
        "cost_claim": "avant appel (aucune requete facturable au fournisseur)",
    },
    {
        # Panne invisible pour une sonde sans token : un compte Anthropic a credit zero laisse
        # GET /v1/models repondre 200 (mesure phase 1, re-meuree ici). La readiness ne peut donc
        # PAS fermer le pipeline au demarrage sans payer une generation de test — ce que le cahier
        # des charges interdit. Ce qui est garanti, et ce qui est verifie : la premiere question
        # decouvre la panne, le verrou se pose, et plus aucune question n'atteint le fournisseur.
        "name": "anthropic_credit_epuise",
        "env": {"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": DOT.get("ANTHROPIC_API_KEY", "")},
        "kind": "billing",
        "cause_marker": "credits payants du fournisseur epuises",  # llm.py:516
        "service": "anthropic",
        "boot_visible": False,
        "cost_claim": "avant tout nouvel appel payant (une fois le verrou pose)",
        "skip_unless": lambda: bool(DOT.get("ANTHROPIC_API_KEY")),
    },
]

results = []


def record(scenario, label, ok, detail=""):
    results.append({"scenario": scenario["name"], "provider": scenario["env"]["LLM_PROVIDER"],
                    "fault": "reelle", "label": label, "ok": bool(ok),
                    "detail": str(detail)[:400]})
    print(f"{'PASS' if ok else 'FAIL'} | [{scenario['name']}] {label} | {str(detail)[:200]}")


class Backend:
    def __init__(self, scenario):
        env = dict(os.environ)
        env.update({k: v for k, v in DOT.items() if k not in env})
        env.update(scenario["env"])
        env.update({"PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(PROJECT),
                    "VECTOR_INDEX_PATH": str(PROJECT / "knowledge" / "novatech_index.json"),
                    "BOOT_TIMEOUT": "300"})
        self.scenario = scenario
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


def tally(logs, service):
    """Ce qui est parti vers le fournisseur, ce que le graphe a execute, ce qui a ete refuse avant.

    `core/telemetry.py:124` nomme chaque etape par sa fonction du pipeline (generate / router /
    evaluate) et par son fournisseur : c'est cette forme qu'il faut compter. Une categorie
    generique du type `step=llm` n'existe pas et ne prouverait rien.
    """
    call_line = re.compile(rf"step_start step=(generate|router|evaluate) service={service}")
    return {"calls": sum(1 for line in logs if call_line.search(line)),
            "graphs": sum(1 for line in logs if "step_start step=graph.invoke" in line),
            "refusals": sum(1 for line in logs if "requete refusee: fournisseur LLM hors service" in line)}


def drained(backend, timeout=20.0):
    """Retourne les logs du backend une fois le flux stable.

    Les lignes sont lues par un thread separe : compter juste apres la reponse HTTP laisserait la
    derniere tentative hors du champ, et « 0 appel » passerait pour une preuve alors que rien
    n'a ete observe. On attend la stabilite du flux, pas une duree imposee.
    """
    last = -1
    deadline = time.time() + timeout
    while time.time() < deadline:
        if backend.logs and len(backend.logs) == last:
            break
        last = len(backend.logs)
        time.sleep(1.0)
    return backend.logs


def run(scenario):
    backend = Backend(scenario)
    try:
        # 1. Ce que dit /ready au demarrage depend de ce que la sonde peut voir SANS token :
        #    un 401 sur la liste des modeles se voit, un solde a zero ne se voit pas.
        payload = {}
        code = 0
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

        observed = {"boot_code": code, "boot_ready": payload.get("pipeline_ready"),
                    "boot_llm_ok": payload.get("llm_ok"), "boot_kind": payload.get("provider_kind"),
                    "boot_error": payload.get("boot_error")}
        if scenario["boot_visible"]:
            record(scenario, "boot : /ready refuse (503) au lieu de laisser poser des questions",
                   code == 503, f"code={code} pipeline_ready={payload.get('pipeline_ready')}")
            record(scenario, "boot : /ready nomme la cause (provider_kind)",
                   payload.get("provider_kind") == scenario["kind"],
                   {"provider_kind": payload.get("provider_kind"),
                    "provider_error": payload.get("provider_error")})
            record(scenario, "boot : llm_ok est honnetement false", payload.get("llm_ok") is False,
                   f"llm_ok={payload.get('llm_ok')} model={payload.get('model')}")
        else:
            record(scenario, "boot : readiness ouverte — la panne n'est pas detectable sans payer "
                             "une generation (interdit par le cahier des charges)",
                   code == 200 and payload.get("llm_ok") is True,
                   f"code={code} llm_ok={payload.get('llm_ok')} kind={payload.get('provider_kind')}")
        record(scenario, "boot : la base vectorielle reste chargee (panne limitee au generateur)",
               payload.get("points", 0) > 0 and payload.get("vector_store_backend") == "qdrant_embedded",
               {"points": payload.get("points"), "origin": payload.get("index_origin"),
                "retrieval": payload.get("retrieval")})

        # 2. Une question est refusee AVANT le graphe, message localise, aucune fuite.
        marks = []
        for lang, needle in (("fr", "générateur de réponses est hors service"),
                             ("en", "answer generator is out of service")):
            c, b = backend.post("/chat", {"question": "Quelles certifications NovaTech a-t-elle obtenues ?",
                                          "response_language": lang})
            text = json.dumps(b, ensure_ascii=False) if isinstance(b, dict) else str(b)
            record(scenario, f"/chat [{lang}] -> 503 avec message d'indisponibilite, pas un « reessayez »",
                   c == 503 and needle in text, f"code={c} body={text[:180]}")
            record(scenario, f"/chat [{lang}] aucune fuite technique (message du fournisseur, "
                             "traceback, request_id)", not LEAK.search(text), text[:180])
            marks.append(tally(drained(backend), scenario["service"]))

        first, after = marks
        if scenario["boot_visible"]:
            record(scenario, f"les questions sont coupees {scenario['cost_claim']}",
                   after["calls"] == 0 and after["graphs"] == 0 and after["refusals"] == 2,
                   f"appels={after['calls']} graphes={after['graphs']} refus={after['refusals']}")
        else:
            record(scenario, "la premiere question decouvre reellement la panne aupres du fournisseur",
                   first["calls"] >= 1, f"tentatives_fournisseur_apres_la_1re_question={first['calls']}")
            record(scenario, f"les questions suivantes sont coupees {scenario['cost_claim']}",
                   after["calls"] == first["calls"] and after["refusals"] == 1,
                   {"appels_apres_q1": first["calls"], "appels_apres_q2": after["calls"],
                    "refus_avant_graphe": after["refusals"]})
            c2, body2 = backend.get("/ready")
            try:
                after_lock = json.loads(body2)
            except json.JSONDecodeError:
                after_lock = {}
            record(scenario, "/ready passe en 503 et nomme la cause des qu'un echec fournisseur est constate",
                   c2 == 503 and after_lock.get("provider_kind") == scenario["kind"]
                   and after_lock.get("llm_ok") is False,
                   {"code": c2, "provider_kind": after_lock.get("provider_kind"),
                    "llm_ok": after_lock.get("llm_ok"), "detail": after_lock.get("provider_error")})
        observed["tentatives_fournisseur_totales"] = after["calls"]

        named = [line for line in drained(backend) if "fournisseur" in line]
        # Trace bornee du journal operateur dans l'artefact : un compteur a zero ne doit jamais
        # tenir lieu de preuve sans qu'on puisse relire les lignes qu'elle a comptées. Les cles ne
        # sont jamais journalisees par `core/telemetry.py`, seuls des shapes sont visibles.
        observed["journaux"] = [l[:220] for l in backend.logs if re.search(
            r"step_start|step_fail|chat echec|chat session|requete refusee|pipeline operationnel",
            l)][-25:]
        record(scenario, "le log operateur nomme la cause exacte",
               any(scenario["cause_marker"] in line for line in named),
               named[-1][:220] if named else "aucune ligne")
        observed["logs_operateur"] = named[-1][:220] if named else None
        return observed
    finally:
        backend.stop()


only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
observations = {}
for scenario in SCENARIOS:
    if only and scenario["env"]["LLM_PROVIDER"] != only:
        continue
    if scenario.get("skip_unless") and not scenario["skip_unless"]():
        print(f"SKIP | [{scenario['name']}] aucune cle Anthropic locale : la panne de credits "
              "ne peut pas etre reproduite pour cette execution")
        continue
    print(f"\n=================== SCENARIO {scenario['name']} ===================")
    observations[scenario["name"]] = run(scenario)

LOGS.mkdir(exist_ok=True)
passed = sum(1 for r in results if r["ok"])
try:
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(PROJECT),
                         capture_output=True, text=True).stdout.strip() or None
except Exception:  # noqa: BLE001
    sha = None
print(f"\n=========== {passed}/{len(results)} CONTROLES PASSES ===========")
(LOGS / "test_provider_gate.json").write_text(
    json.dumps({
        "passed": passed, "total": len(results), "results": results,
        "observations": observations,
        "provenance": {"git_sha": sha, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "python": sys.version.split()[0],
                       "pannes": "reelles (reponses HTTP du fournisseur, aucun bouchon)",
                       "scenarios": [s["name"] for s in SCENARIOS if any(
                           r["scenario"] == s["name"] for r in results)]},
    }, indent=2, ensure_ascii=False), encoding="utf-8")
sys.exit(0 if results and passed == len(results) else 1)
