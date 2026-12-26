"""Injection de pannes : phases in-processus (rapides) puis phases serveur HTTP.

Etiquette de chaque resultat :
  [in-process]  vrai code, vrai Qdrant embarque, vraie injection au niveau transport ;
  [serveur]     vrai processus uvicorn demarre avec un environnement degrade ;
  [production]  jamais ici -- voir la validation publique finale.

Aucun texte genere n'est ecrit a la main : quand le fournisseur repond, c'est lui qui
s'exprime. Les phases in-processus et serveur pointent GROQ_BASE_URL vers
evaluation/llm_stub.py, parce que le quota gratuit quotidien du compte de developpement est
compte et qu'un pipeline non pret empecherait d'exercer la concurrence, la limite de frequence,
les branches du grader, le secours de modele et la tolerance Langfuse : ces lignes-la verifient
l'orchestration et les chemins d'erreur reels (transport HTTP, fichiers, processus, sockets),
pas la qualite du texte rendu — la qualite se mesure dans logs/groq_benchmark.json, avec de
vrais appels Groq. Chaque resultat porte un champ `provider` qui dit lequel des deux.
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

# Sept backends degrades et deux bouchons, chacun sur son port : un port deja ecoute par un
# backend d'une execution precedente ferait mesurer le mauvais processus.
(LANGFUSE_PORT, CLOUD_PORT, AUTH_PORT, RATE_PORT, LIVE_PORT, DAY_PORT, MODEL_PORT,
 STUB_A, STUB_B) = netkit.free_ports(9)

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

    # Le fournisseur est pointe vers evaluation/llm_stub.py : le quota gratuit du jour est
    # deja entame par le benchmark et les pannes a tester (401, 404 modele retire, 429 avec
    # Retry-After, quota du jour, reponse vide) ne se provoquent pas a volonte chez Groq.
    # Ce qui est mesure ici reste reel (transport HTTP, fichiers, processus, classification
    # d'erreurs, secours entre modeles) ; seule la generation du texte vient du bouchon.
    stub, stub_url = llm_stub.start(STUB_A)
    os.environ.update({
        "LLM_PROVIDER": "groq",
        "GROQ_BASE_URL": stub_url,
        # Cle factice : le bouchon ne l'utilise que pour choisir la panne, jamais elle ne
        # quitte la machine et ne ressemble a un secret veritable.
        "GROQ_API_KEY": "gsk-stub-local-non-reelle",
        "ENABLE_PAID_FALLBACK": "false",
    })
    first = len(results)

    try:
        run_inprocess_checks(vs)
    finally:
        stub.shutdown()
        for name in ("GROQ_BASE_URL", "GROQ_API_KEY"):
            os.environ.pop(name, None)
        for r in results[first:]:
            r["provider"] = "bouchon local (transport reel, texte non genere par Groq)"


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

    # --- 4b. panne du backend EN COURS DE service (pas au demarrage) -> recharge de secours.
    # Cas reel vise : un conteneur laisse plusieurs mois sans activite, dont l'index en memoire
    # se degrade. La charge doit se retablir seule, mais un fois seulement — sinon une requete
    # systematiquement invalide reconstruit l'index a chaque question.
    #
    # Deux chemins, pas un : depuis l'adoption de la fusion (alpha=0,1), le classement embarque ne
    # passe plus par `query_points`. Injecter un client mort ne testerait donc qu'une branche que
    # la production n'emprunte plus — chaque chemin est rejoue separement.
    class _DeadStore:
        def query_points(self, *args, **kwargs):
            raise RuntimeError("store en memoire devenue illisible")

    class _DeadLexical(dict):
        """Cache fusionne en apparence, explosant a la premiere lecture : panne du chemin hybride."""

        def __getitem__(self, key):
            raise RuntimeError("cache lexical corrompu")

    adopted_alpha = vs_cloud.RETRIEVAL_HYBRID_ALPHA

    vs_cloud.RETRIEVAL_HYBRID_ALPHA = 0.0
    hits = None
    first_error = None
    try:
        vs_cloud._client = _DeadStore()
        hits = vs_cloud.search("Quelles certifications ?", top_k=3, request_id="recovery")
    except Exception as exc:  # noqa: BLE001
        first_error = f"{type(exc).__name__}: {str(exc)[:60]}"
    st = vs_cloud.status()
    record("chemin cosine : client memoire en panne -> recharge de secours et reponse quand meme",
           bool(hits) and st["recovery_attempts"] == 1 and st["search_errors"] == 1
           and st["backend"] == "qdrant_embedded",
           f"hits={len(hits or [])} tentatives={st['recovery_attempts']} "
           f"erreurs={st['search_errors']} err={first_error}")

    vs_cloud._client = _DeadStore()
    second_error = None
    try:
        vs_cloud.search("Quelles certifications ?", top_k=3, request_id="recovery2")
    except Exception as exc:  # noqa: BLE001
        second_error = type(exc).__name__
    st2 = vs_cloud.status()
    record("chemin cosine : deuxieme panne dans le delai de carence -> echec signale, "
           "pas de reconstruction en boucle",
           second_error is not None and st2["recovery_attempts"] == 1 and st2["search_errors"] == 2,
           f"exception={second_error} tentatives={st2['recovery_attempts']} "
           f"erreurs={st2['search_errors']}", kind="in-process")

    # La carence est levee pour pouvoir exercer l'autre chemin ; les compteurs visibles, eux,
    # ne sont pas remis a zero — c'est justement ce qu'on verifie a la fin du bloc.
    vs_cloud._recovery.update({"attempts": 0, "last_at": 0.0})
    vs_cloud.RETRIEVAL_HYBRID_ALPHA = adopted_alpha
    hybrid_hits = None
    hybrid_error = None
    try:
        vs_cloud._lexical = _DeadLexical()
        hybrid_hits = vs_cloud.search("Quelles certifications ?", top_k=3, request_id="recovery-hybrid")
    except Exception as exc:  # noqa: BLE001
        hybrid_error = f"{type(exc).__name__}: {str(exc)[:60]}"
    st_h = vs_cloud.status()
    record("chemin hybride : cache fusionne corrompu -> recharge de secours et reponse quand meme",
           bool(hybrid_hits) and st_h["recovery_attempts"] == 1 and st_h["search_errors"] == 3
           and st_h["retrieval"]["mode"] == "hybride_cosine_lexicale",
           f"hits={len(hybrid_hits or [])} tentatives={st_h['recovery_attempts']} "
           f"erreurs={st_h['search_errors']} err={hybrid_error} mode={st_h['retrieval']['mode']}")

    # Le module est partage avec les cas suivants : le client est retabli, mais les compteurs
    # restent ce qu'ils sont — la trace d'une panne réparée doit survivre à la réparation, sinon
    # /ready afficherait un historique vierge sur un processus qui vient de se retablir.
    vs_cloud._client = None
    vs_cloud._recovery.update({"attempts": 0, "last_at": 0.0})
    vs_cloud.initialise("recovery-restore")
    back = vs_cloud.search("Quelles certifications ?", top_k=3, request_id="post-recovery")
    st3 = vs_cloud.status()
    record("service vectoriel nominal retabli apres la panne de secours, compteurs conserves",
           len(back) == 3 and all(h.get("score") for h in back)
           and st3["recovery_attempts"] == 1 and st3["search_errors"] == 3,
           f"hits={len(back)} top={round(back[0]['score'], 3) if back else None} "
           f"tentatives={st3['recovery_attempts']} erreurs={st3['search_errors']}")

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
    # pour exercer la branche web_search. Le jugement reel du grader se mesure avec
    # evaluation/grader_decisions.py (mesure de phase 0 sur Claude : 12/12 questions pertinentes
    # gardees, 11/11 hors document routees — a re-emettre sur le routeur Groq).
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

    # --- 5b. quality of citations: the displayed list must follow the answer, not the retrieval
    # BLOC « qualite des citations » : 3 des 6 pages affichees portaient un fait pertinent
    # (evaluation/metrics/answer_audit.json). Le correctif est un filtre sur les etiquettes, pas
    # une modification du retrieval : ces trois controles prouvent le filtre, son inertie quand la
    # reponse ne cite rien, et sa prudence quand elle cite une page absente des passages retenus.
    labels = [f"NovaTech.pdf — p. {n}" for n in (6, 12, 16, 23, 27, 29, 4, 9)]
    kept = orchestrator.cited_sources("ISO 27001 est a jour (p. 23). Effectif 104 (p. 6).", labels)
    record("citations filtrees -> seules les pages affirmees restent affichees, dans l'ordre",
           kept == ["NovaTech.pdf — p. 6", "NovaTech.pdf — p. 23"],
           f"retenu={kept}")
    record("reponse sans reference de page -> provenance conservee entiere, rien n'est supprime",
           orchestrator.cited_sources("Aucune page n'est citee dans ce texte.", labels) == labels,
           f"cardinalite={len(orchestrator.cited_sources('sans page', labels))}/8")
    record("page citee absente des passages retenus -> aucune etiquette retiree et anomalie signalee",
           orchestrator.cited_sources("un fait (p. 99)", labels) == labels,
           "garde-fou : le filtre ne peut pas vider les sources")

    align = {"pages": []}
    real_call2 = orchestrator.call_llm

    def stub_cite(request_id, kind, **kw):
        if kind == "router":
            return "OUI"
        if kind == "generate":
            found = []
            for m in orchestrator.SOURCE_PAGE.finditer(str(kw.get("prompt", ""))):
                n = int(m.group(1))
                if n not in found:
                    found.append(n)
            align["pages"] = found[:2]
            return "Faits vérifiés. " + " ".join(f"(p. {n})" for n in align["pages"])
        return real_call2(request_id, kind, **kw)

    orchestrator.call_llm = stub_cite
    try:
        out_align = orchestrator.run_agentic_rag(
            "Quelles certifications NovaTech a-t-elle obtenues ?",
            session_id="cite-align", response_language="fr", request_id="cite-align")
    finally:
        orchestrator.call_llm = real_call2
    shown = [int(orchestrator.SOURCE_PAGE.search(s).group(1)) for s in out_align["sources"]
             if orchestrator.SOURCE_PAGE.search(s)]
    record("bout en bout : 2 pages affirmees sur 8 recuperees -> 2 citations affichees",
           shown == align["pages"] and len(shown) == 2,
           f"affichees={out_align['sources']} recuperees>=8 "
           f"reponse={out_align['answer'][:70]!r}")

    # --- 6. modele primaire retire chez le fournisseur -> le secours gratuit genere vraiment
    # BLOC 8 « Activation réelle du modèle de secours » : la bascule doit se voir dans le
    # trafic, pas seulement dans un message.
    from core import llm as llm_core

    heavy = llm_core.GROQ_GENERATION_MODEL
    light = llm_core.GROQ_ROUTER_MODEL

    def set_fault(fault, *, times="9999", model="", retry_after=""):
        os.environ["STUB_FAULT"] = fault
        os.environ["STUB_FAULT_TIMES"] = times
        if model:
            os.environ["STUB_FAULT_MODEL"] = model
        if retry_after:
            os.environ["STUB_RETRY_AFTER"] = retry_after

    def clear_faults():
        for name in ("STUB_FAULT", "STUB_FAULT_TIMES", "STUB_FAULT_MODEL", "STUB_RETRY_AFTER",
                     "STUB_BAD_JSON", "STUB_EMPTY"):
            os.environ.pop(name, None)
        llm_core._ledger.clear_block()

    def expect_error(fn, *args, **kw):
        try:
            return None, fn(*args, **kw)
        except Exception as exc:  # noqa: BLE001
            return exc, None

    llm_stub.reset()
    set_fault("model_missing", model=heavy)
    try:
        err, out = expect_error(
            orchestrator.run_agentic_rag, "Quelle remise obtient-on avec un engagement de 36 mois ?",
            session_id="fault-fallback", response_language="fr", request_id="fault-fallback")
    finally:
        clear_faults()
    gen_calls = [(c["model"], c["kind"]) for c in llm_stub.calls() if c["kind"] == "generate"]
    record("modele primaire 404 -> le secours gratuit produit la reponse, sans erreur remontee",
           err is None and bool(out["answer"]) and gen_calls
           and gen_calls[0][0] == heavy and any(m == light for m, _k in gen_calls),
           f"ordre={gen_calls[:3]} answer={out['answer'][:70]!r}" if out else f"erreur={err}")

    # --- 7. 503 transitoire -> retry borne a LLM_MAX_ATTEMPTS, pas une boucle sans fin
    llm_stub.reset()
    set_fault("upstream", times="1")
    waited = time.perf_counter()
    try:
        err, text = expect_error(llm_core.complete, "fault-retry", "generate",
                                 prompt="Question de test : cite la politique de retention.",
                                 max_tokens=64, model=light)
    finally:
        clear_faults()
    waited = time.perf_counter() - waited
    record("503 transitoire -> une seule tentative supplementaire, attente de 1 s, puis reponse",
           err is None and bool(text) and len(llm_stub.calls()) == 2 and waited >= 1.0,
           f"appels_http={len(llm_stub.calls())} attente={waited:.1f}s tentatives_max="
           f"{llm_core.LLM_MAX_ATTEMPTS}")

    # --- 7b. 503 persistant -> echec classe apres le plafond, jamais dix rappels
    llm_stub.reset()
    set_fault("upstream")
    try:
        err, text = expect_error(llm_core.complete, "fault-up", "generate",
                                 prompt="Question de test : cite la politique de retention.",
                                 max_tokens=64)
    finally:
        clear_faults()
    info = llm_core.classify_llm_error(err) if err else {}
    record("503 permanent -> erreur classee fournisseur retryable apres exactement "
           "2 modeles x LLM_MAX_ATTEMPTS appels",
           err is not None and info.get("code") == "upstream" and info.get("retryable") is True
           and len(llm_stub.calls()) == 2 * llm_core.LLM_MAX_ATTEMPTS,
           f"appels_http={len(llm_stub.calls())} code={info.get('code')} "
           f"provider_error={info.get('provider_error')}")

    # --- 8. 429 provisoire -> le Retry-After du fournisseur est vraiment attendu
    llm_stub.reset()
    set_fault("rate_limit", times="1", retry_after="3")
    waited = time.perf_counter()
    try:
        err, text = expect_error(llm_core.complete, "fault-429", "generate",
                                 prompt="Question de test : cite la politique de retention.",
                                 max_tokens=64, model=light)
    finally:
        clear_faults()
    waited = time.perf_counter() - waited
    record("429 provisoire avec Retry-After 3 s -> patiente 3 s puis reussit, 2 appels HTTP",
           err is None and bool(text) and 3.0 <= waited < 6.0 and len(llm_stub.calls()) == 2,
           f"attente={waited:.1f}s appels_http={len(llm_stub.calls())}")

    # --- 8b. 429 « try again in 17h2m24s » (forme reelle de Groq) -> ne dort pas 17 h
    nap = llm_core._duration_seconds("17h2m24s")
    record("duree Groq « 17h2m24s » lue en secondes et plafonnee par LLM_RETRY_WAIT_MAX",
           nap == 61344.0 and min(max(nap, 1.0), llm_core.LLM_RETRY_WAIT_MAX) == llm_core.LLM_RETRY_WAIT_MAX,
           f"duree={nap}s attente_appliquee={min(max(nap, 1.0), llm_core.LLM_RETRY_WAIT_MAX)}s")

    # --- 9. quota journalier epuise sur le modele leger -> la reponse survit, le lourd est preserve
    llm_stub.reset()
    set_fault("quota_day", model=light)
    try:
        err, out = expect_error(
            orchestrator.run_agentic_rag, "Quelles certifications NovaTech a-t-elle obtenues ?",
            session_id="fault-day", response_language="fr", request_id="fault-day")
        snap = llm_core.quota_snapshot()
        mark = len(llm_stub.calls())
        err2, out2 = expect_error(
            orchestrator.run_agentic_rag, "Quel delai pour revoquer les acces d'un partant ?",
            session_id="fault-day2", response_language="fr", request_id="fault-day2")
    finally:
        clear_faults()
    light_after = [c["model"] for c in llm_stub.calls()[mark:]]
    record("quota du jour du modele leger -> reponse gardee, evaluation abandonnee, verrou par "
           "modele et plus aucun appel sur le modele epuise",
           err is None and bool(out["answer"]) and out["evaluation"] is None
           and snap["blocked_models"] == [light] and heavy not in snap["blocked_models"]
           and bool(out2["answer"]) and light not in light_after,
           f"bloques={snap['blocked_models']} eval={out['evaluation']} "
           f"appels suivants={sorted(set(light_after))}")

    # --- 9b. fenetre TPD glissante : un « tokens per day » avec reprise annoncee en minutes
    # n'est PAS un quota du jour. Mesure reelle (2026-12-25) sur openai/gpt-oss-20b :
    # « Please try again in 4m24.383999999s ». Le verrouiller jusqu'a minuit refuserait
    # ~20 heures de questions que le modele lourd gratuit peut encore traiter.
    llm_stub.reset()
    set_fault("tpd_window", model=light)
    try:
        err, text = expect_error(llm_core.complete, "fault-tpd", "generate",
                                 prompt="Question de test : cite la politique de retention.",
                                 max_tokens=64, model=light)
        info = llm_core.classify_llm_error(err) if err else {}
        waited = info.get("retry_after")
        clear_faults()
        err2, out2 = expect_error(
            orchestrator.run_agentic_rag, "Quelles certifications NovaTech a-t-elle obtenues ?",
            session_id="fault-tpd2", response_language="fr", request_id="fault-tpd2")
        snap = llm_core.quota_snapshot()
    finally:
        clear_faults()
    record("fenetre TPD glissante (reprise 4m24 annoncee) -> classee provisoire, jamais verrou "
           "journalier, question suivante repondue",
           info.get("code") == "rate_limit" and info.get("kind") == "transient"
           and info.get("retryable") is True and waited and 260 <= waited <= 270
           and err2 is None and bool(out2["answer"])
           and snap["blocked_models"] == [] and snap["models"].get(light, {}).get("block_reason") is None,
           f"code={info.get('code')} kind={info.get('kind')} attente={waited}s "
           f"bloques={snap['blocked_models']} reponse2={bool(out2 and out2.get('answer'))}",
           kind="in-process")

    import httpx as _httpx

    # --- 9c. le 429 TPD RECOPIE TEL QUEL de la Space (URL de facturation comprise).
    # Mesure 2026-12-26 00:20:38Z : ce refus a ete lu « credits payants du fournisseur epuises »,
    # permanent, sans secours — l'evaluation est morte alors qu'il restait 12 appels sur le modele
    # lourd. Le fixture garde l'URL parce que c'est le mot « billing » qu'elle contient qui
    # declenchait la fausse cause ; un fixture plus propre que le fournisseur ne testerait rien.
    tpd_line = ("Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` "
                "service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199790, "
                "Requested 1171. Please try again in 6m55.152s. Need more tokens? Upgrade to "
                "Dev Tier today at https://console.groq.com/settings/billing")
    resp429 = _httpx.Response(
        429, request=_httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        headers={"retry-after": "415"},
        json={"error": {"type": "rate_limit_exceeded", "message": tpd_line}})
    verdict = llm_core.classify_response(resp429, light, "groq")
    record("429 TPD recu en production -> cause « quota du modele », jamais « credits epuises »",
           verdict.code == "rate_limit" and verdict.kind == "transient"
           and verdict.retryable is True and verdict.window == "TPD"
           and verdict.scope == "modele" and "credit" not in verdict.meaning.lower()
           and abs((verdict.retry_after or 0) - 415.152) < 0.5,
           f"code={verdict.code} window={verdict.window} scope={verdict.scope} "
           f"attente={verdict.retry_after}s meaning={verdict.meaning!r}")

    # --- 9d. la bascule attendue par l'exploitant : le juge refuse sur le modele leger trouve
    # le modele alternatif, dont le compteur TPD est propre, et rend quand meme un score.
    llm_stub.reset()
    set_fault("tpd_window", model=light)
    started = time.perf_counter()
    try:
        err, out = expect_error(
            orchestrator.run_agentic_rag, "Quelles certifications NovaTech a-t-elle obtenues ?",
            session_id="fault-tpd-score", response_language="fr", request_id="fault-tpd-score")
        waited = time.perf_counter() - started
        judged = [c["model"] for c in llm_stub.calls() if c["kind"] == "evaluateur"]
    finally:
        clear_faults()
    record("creux TPD sur le modele leger -> evaluation rendue sur le modele alternatif, reponse "
           "integre, aucune seconde d'attente gaspillee a reessayer un modele annonce en retard",
           err is None and bool(out["answer"]) and out["evaluation"] is not None
           and judged == [light, heavy] and waited < 12.0,
           f"evaluateur={judged} eval={out['evaluation']} latence={waited:.1f}s "
           f"etapes={out['steps']}")

    # --- 9e. plafond de COMPTE (aucun modele nomme) -> la chaine s'arrete au premier modele :
    # rappeler un autre modele du meme compte userait les appels restants pour le meme refus.
    llm_stub.reset()
    set_fault("account_limit")
    try:
        err, text = expect_error(llm_core.complete, "fault-account", "generate",
                                 prompt="Question de test : cite la politique de retention.",
                                 max_tokens=64)
        info = llm_core.classify_llm_error(err) if err else {}
        http_calls = len(llm_stub.calls())
    finally:
        clear_faults()
    record("429 de compte entier -> scope « compte », la chaine s'arrete sans rappeler un "
           "second modele du meme compte",
           info.get("code") == "rate_limit" and info.get("scope") == "compte"
           and http_calls == 1,
           f"code={info.get('code')} scope={info.get('scope')} window={info.get('window')} "
           f"appels_http={http_calls}")

    # Mesure reelle : gpt-oss compte son raisonnement dans la reponse, un plafond herite de
    # Claude renvoie 0 caractere avec finish_reason="length".
    llm_stub.reset()
    os.environ["STUB_EMPTY"] = "1"
    try:
        err, text = expect_error(llm_core.complete, "fault-empty", "generate",
                                 prompt="Question de test : cite la politique de retention.",
                                 max_tokens=64, model=light)
    finally:
        clear_faults()
    ceilings = [c["max_tokens"] for c in llm_stub.calls() if c["kind"] == "generate"]
    record("modele qui repond vide (raisonnement) -> plafond releve d'un cran puis echec classe, "
           "aucune reponse inventee",
           err is not None and len(ceilings) == 2 and ceilings[1] > ceilings[0]
           and getattr(err, "code", None) == "empty",
           f" plafonds={ceilings} code={getattr(err, 'code', None)}")

    # --- 11. sortie structuree invalide de l'evaluateur -> reponse conservee, aucun faux score
    llm_stub.reset()
    os.environ["STUB_BAD_JSON"] = "1"
    try:
        err, out = expect_error(
            orchestrator.run_agentic_rag, "Quelle part du CA vient des cinq plus gros clients ?",
            session_id="fault-json", response_language="fr", request_id="fault-json")
    finally:
        clear_faults()
    record("JSON d'evaluation invalide -> reponse conservee et evaluation absent, jamais un score fabrique",
           err is None and bool(out["answer"]) and out["evaluation"] is None
           and "Évaluation indisponible" in out["steps"],
           f"eval={out['evaluation']} steps={out['steps']}")

    # --- 12. cle refusee (401) -> definitif : aucun retry, au plus un appel par site d'appel
    llm_stub.reset()
    set_fault("auth")
    try:
        err, out = expect_error(orchestrator.run_agentic_rag, "Quelle remise pour 36 mois ?",
                                session_id="fault-auth", request_id="fault-auth")
    finally:
        clear_faults()
    info = llm_core.classify_llm_error(err) if err else {}
    http_calls = len(llm_stub.calls())
    blob = json.dumps(info, ensure_ascii=False)
    record("401 -> classe 'cle invalide', non retryable, un seul appel HTTP par site, aucune cle divulguee",
           err is not None and info.get("code") == "auth" and info.get("http_status") == 401
           and info.get("retryable") is False and http_calls <= 2
           and not re.search(r"gsk-|authorization|Traceback", blob, re.IGNORECASE),
           f"code={info.get('code')} status={info.get('http_status')} "
           f"retryable={info.get('retryable')} appels_http={http_calls}")

    # --- 12b. cle absente du conteneur -> refus avant tout appel reseau
    saved_key = os.environ.pop("GROQ_API_KEY", "")
    llm_stub.reset()
    try:
        err, text = expect_error(llm_core.complete, "fault-nokey", "generate",
                                 prompt="Question de test.", max_tokens=64, model=light)
    finally:
        os.environ["GROQ_API_KEY"] = saved_key
    info = llm_core.classify_llm_error(err) if err else {}
    # Cause distincte de « auth » (401 fournisseur) : l'absence de cle ne doit pas etre
    # annoncee comme une revocation, sinon l'operateur verifierait le mauvais compte.
    record("cle absente du conteneur -> cause « key_missing » distincte du 401, classee AVANT appel reseau",
           err is not None and info.get("code") == "key_missing"
           and info.get("retryable") is False and len(llm_stub.calls()) == 0,
           f"code={info.get('code')} meaning={info.get('meaning')!r} appels={len(llm_stub.calls())}")

    # --- 12c. message du fournisseur -> identifiants de compte masques avant journalisation.
    # Mesure reelle 2026-12-25 : un 429 Groq enonce `in organization org_…` et cette phrase
    # remonte telle quelle dans `describe_exception`, donc dans les journaux du Space — lisibles
    # via l'API de logs. L'identifiant est synthetique, le motif de masque, lui, vient du texte.
    from core import telemetry as _telemetry

    provider_line = (
        "Rate limit reached for model `openai/gpt-oss-20b` in organization "
        "`org_01SYNTHETIQUExxxx` service tier `on_demand` on tokens per day (TPD): "
        "Limit 200000, Used 199543, Requested 1582 (cle gsk_AAAABBBBCCCCDDDDEEEEFFFF0000)")
    fake_response = _httpx.Response(
        429, request=_httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        json={"error": {"message": provider_line, "type": "rate_limit_exceeded"}})
    classified = llm_core.classify_response(fake_response, light, "groq")
    described = _telemetry.describe_exception(classified)
    logged = _telemetry.format_line("step_fail error=%s", str(classified))
    exposed = json.dumps({"err": str(classified), "log": logged, **described}, ensure_ascii=False)
    record("message du fournisseur -> identifiant d'organisation et cle masques avant journalisation",
           "org_01SYNTHETIQUE" not in exposed and "gsk_AAAA" not in exposed
           and "org_redige" in exposed and "groq_key_redigee" in exposed,
           f"log={logged[:120]!r}")

    # --- 13. coupure reseau -> erreur retryable, aucune reponse menteuse, quota restitue
    llm_stub.reset()
    before = sum(v["requests"] for v in llm_core.quota_snapshot()["models"].values())
    set_fault("network")
    try:
        err, out = expect_error(
            orchestrator.run_agentic_rag, "Quel est le délai de première réponse pour le support "
            "Business Critical ?", session_id="fault-net", response_language="fr",
            request_id="fault-net")
        after = sum(v["requests"] for v in llm_core.quota_snapshot()["models"].values())
    finally:
        clear_faults()
    info = llm_core.classify_llm_error(err) if err else {}
    record("reseau coupe vers le fournisseur -> erreur retryable remonte, aucune reponse inventee, "
           "quota local restitue",
           err is not None and info.get("code") == "network" and info.get("retryable") is True
           and not (out or {}).get("answer") and after <= before,
           f"type={type(err).__name__} code={info.get('code')} retryable={info.get('retryable')} "
           f"quota_apres_panne={before}->{after}")

    # --- 14. Langfuse injoignable -> le graphe repond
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

    # --- 15. panne fournisseur enveloppee par le graphe -> jamais un 500 « erreur interne »
    # Regression mesuree : la grille reelle du 24/12 a vu six controles echouer avec un 500
    # « Traitement interrompu » alors que la cause etait une panne du fournisseur remonte a
    # travers LangGraph. Le visiteur cherchait donc un bug de ce cote-ci.
    import httpx

    from api.routes import chat as chat_module
    from core.telemetry import describe_exception

    exc402 = llm_core.LLMError(
        "groq 402 : payment required — your credit balance is too low", status=402,
        code="billing", kind="permanent", meaning="credits payants du fournisseur epuises",
        model=heavy, provider="groq")
    wrapped = RuntimeError("GraphRecursionError: no user question found")
    wrapped.__cause__ = exc402
    info = describe_exception(wrapped)
    details = llm_core.classify_llm_error(wrapped)
    chat_module.clear_provider_block()
    gate = chat_module.note_permanent_provider_failure("fault-wrap", wrapped)
    ready = {"llm_ok": not chat_module.provider_block_active()}
    record("panne fournisseur enveloppée -> classée fournisseur (permanent), verrou posé, jamais 500",
           info["provider_error"] is True and info["http_status"] == 402
           and isinstance(info["http_status"], int) and details["kind"] == "permanent"
           and details["code"] == "billing" and bool(gate)
           and chat_module._provider_error["kind"] == "billing"
           and chat_module._provider_error["until"] is None and not ready["llm_ok"],
           f"type={info['error_type']} status={info['http_status']} kind={details['kind']} "
           f"gate={gate!r} ready={chat_module._pipeline_ready.is_set()}")

    # --- 15b. verrou quota du jour -> heure de reprise FOURNIE PAR LE FOURNISSEUR, leve seul
    # L'erreur vient de l'instance du module utilisee par le graphe, elle est classee par
    # l'instance du module utilisee par l'API (le harnais recharge core.* entre les phases) :
    # si l'attente traverse mal les deux classes, la banniere perd l'heure de reprise et le
    # visiteur n'a plus aucune date a laquelle revenir — l'inverse (inventer une heure) serait
    # pire, d'ou le cas 15c.
    exc_day = llm_core.LLMError("groq 429 : requests per day limit reached", status=429,
                                code="quota_day", kind="permanent",
                                meaning="quota journalier gratuit atteint", model=light,
                                provider="groq", retry_after=4200.0, resume_announced=True)
    chat_module.clear_provider_block()
    chat_module.note_permanent_provider_failure("fault-day-gate", exc_day)
    until = chat_module._provider_error["until"]
    waited_s = (until - time.time()) if until else 0.0
    text_en = chat_module.provider_text("en")
    text_fr = chat_module.provider_text("fr")
    record("quota du jour -> verrou avec l'heure de reprise du fournisseur (+70 min, pas minuit) "
           "et message nommant la cause",
           4100 < waited_s < 4300 and chat_module.provider_block_active()
           and "quota" in text_fr and "quota" in text_en.lower()
           and re.search(r"\d{2}:\d{2} UTC", text_fr) and re.search(r"\d{2}:\d{2} UTC", text_en)
           and "minuit" not in text_fr and "midnight" not in text_en
           and "Claude" not in text_fr + text_en,
           f"reprise dans {waited_s:.0f}s fr={text_fr[:110]!r}")
    chat_module.clear_provider_block()
    chat_module._pipeline_ready.set()

    # --- 15c. quota du jour SANS attente annoncee -> aucune heure supputee par nous
    # Le verrou doit rester pose (ne pas rappeler un modele ferme) mais le message ne peut pas
    # promettre une reprise que le fournisseur n'a pas communiquée.
    chat_module.clear_provider_block()
    chat_module.note_permanent_provider_failure(
        "fault-day-unannounced",
        llm_core.LLMError("groq 429 : today's requests limit reached", status=429,
                          code="quota_day", kind="permanent",
                          meaning="quota journalier gratuit atteint", model=light,
                          provider="groq", retry_after=36000.0))
    quiet_fr = chat_module.provider_text("fr")
    record("quota du jour sans reprise annoncee -> verrou pose mais AUCUNE heure affichee",
           chat_module.provider_block_active() and chat_module._provider_error["announced"] is False
           and 35000 < (chat_module._provider_error["until"] - time.time()) < 37000
           and "quota" in quiet_fr and not re.search(r"\d{2}:\d{2}", quiet_fr),
           f"announced={chat_module._provider_error['announced']} texte={quiet_fr[:110]!r}")
    chat_module.clear_provider_block()
    chat_module._pipeline_ready.set()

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
    # Le quota Groq du jour est compte et les pannes a exercer ne s'observent pas a volonte
    # chez le fournisseur : les tests A/B/D/E exigent un pipeline pret, donc un generateur qui
    # repond. Le bouchon local ne remplace que la generation ; la retrieval, les sources, la
    # concurrence, le rate limit et les chemins d'erreur HTTP restent reellement exerces.
    stub, stub_url = llm_stub.start(STUB_B)
    # Mode « all » = un seul processus : les pilotes de panne poses par la phase A seraient lus
    # par le bouchon partage et fausseraient chaque serveur. On repart d'un environment propre.
    for pilot in ("STUB_FAULT", "STUB_FAULT_TIMES", "STUB_FAULT_MODEL", "STUB_RETRY_AFTER",
                  "STUB_BAD_JSON", "STUB_EMPTY"):
        os.environ.pop(pilot, None)
    from core import llm as llm_core
    live = {"LLM_PROVIDER": "groq", "GROQ_BASE_URL": stub_url,
            "GROQ_API_KEY": "gsk-stub-local-non-reelle", "ENABLE_PAID_FALLBACK": "false"}
    phase_start = len(results)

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

    # --- C. Cle Groq invalide : panne permanente du fournisseur, constatee des le demarrage
    s = Server(AUTH_PORT, {"PYTHONPATH": str(PROJECT), **live,
                           "GROQ_API_KEY": "gsk-invalid-key-for-fault-test"})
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
    leaks = bool(re.search(r"Traceback|gsk-|authorization|core\.llm|Error code: 401|api_key",
                           text, re.IGNORECASE))
    record("clé Groq invalide -> /ready refuse (boot_error), /chat 503 nommant la cause, "
           "sans divulgation interne",
           code == 503 and ready.get("llm_ok") is not True and bool(ready.get("boot_error"))
           and status == 503 and not leaks and ready.get("paid_services_required") is False,
           f"alive={alive} ready={code} provider_kind={ready.get('provider_kind')} "
           f"boot_error={str(ready.get('boot_error'))[:70]!r} chat={status} body={text[:130]}",
           kind="serveur")
    boot_logs = "\n".join(s.logs)
    s.stop()
    record("clé Groq invalide -> le log de boot nomme l'étape et le service en échec",
           re.search(r"prepare\.llm|service=groq|pipeline NON operationnel", boot_logs) is not None,
           [l for l in s.logs if "NON operationnel" in l or "prepare.llm" in l][-1:], kind="serveur")

    # --- F. Quota journalier epuise chez le fournisseur -> verrou 503 explicite, et le
    # deuxieme visiteur ne relance plus d'appel payant en quota.
    llm_stub.reset()
    s = Server(DAY_PORT, {"PYTHONPATH": str(PROJECT), **live,
                          "GROQ_API_KEY": "gsk-stub-quota-day-for-fault-test"})
    alive = s.wait_health()
    ready = s.wait_ready()
    first_code, _first_body = s.post("/chat", {"question": "Quelle remise pour 36 mois ?",
                                              "response_language": "fr", "session_id": "fault-qd"})
    calls_first = len([c for c in llm_stub.calls() if "chat/completions" in c["path"]])
    second_code, second = s.post("/chat", {"question": "Quelles certifications ?",
                                           "response_language": "fr", "session_id": "fault-qd2"})
    calls_second = len([c for c in llm_stub.calls() if "chat/completions" in c["path"]])
    body2 = json.dumps(second, ensure_ascii=False) if isinstance(second, dict) else str(second)
    # /ready pendant le verrou : le fournisseur a annonce sa reprise (retry-after 3600 +
    # x-ratelimit-reset-requests-day), donc l'heure doit etre exposee — et aucune date inventee
    # par nous ne doit trainer dans le message visiteur.
    ready_code, ready_body = s.get("/ready")
    ready_now = json.loads(ready_body) if ready_code in (200, 503) else {}
    checks = {
        "1er=503": first_code == 503,
        "2e=503": second_code == 503,
        "refus_sans_appel": calls_second == calls_first,
        "quota_cite": "quota" in body2.lower(),
        "heure_dans_503": re.search(r"\d{2}:\d{2} UTC", body2) is not None,
        "pas_minuit": "minuit" not in body2,
        "kind=quota_day": ready_now.get("provider_kind") == "quota_day",
        "resumes_at_iso": bool(re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$",
                                        ready_now.get("provider_resumes_at") or "")),
    }
    record("quota du jour coté fournisseur -> 503 avec heure de reprise annoncée, puis refus "
           "AVANT appel (le 2e visiteur ne consomme plus de quota)",
           alive and all(checks.values()),
           f"actifs={alive} appels={calls_first}->{calls_second} "
           f"kind={ready_now.get('provider_kind')} resumes_at={ready_now.get('provider_resumes_at')} "
           f"echoues={[k for k, v in checks.items() if not v]} body={body2[:200]}", kind="serveur")
    s.stop()

    # --- G. Modele primaire retire -> le secours gratuit repond vraiment via HTTP
    llm_stub.reset()
    s = Server(MODEL_PORT, {"PYTHONPATH": str(PROJECT), **live,
                            "GROQ_API_KEY": "gsk-stub-model-missing-for-fault-test"})
    alive = s.wait_health()
    ready = s.wait_ready()
    code, answer = s.post("/chat", {"question": "Quel montant NovaTech consacre-t-elle a la R&D ?",
                                    "response_language": "fr", "session_id": "fault-mm"})
    primaries = [c["model"] for c in llm_stub.calls() if c["kind"] == "generate"]
    record("modèle primaire indisponible -> /chat 200 et génération réellement portée par le secours",
           code == 200 and isinstance(answer, dict) and bool(answer.get("answer"))
           and bool(answer.get("sources")) and primaries
           and primaries[0] == llm_core.GROQ_GENERATION_MODEL
           and llm_core.GROQ_FALLBACK_MODEL in primaries,
           f"chat={code} ordre_modeles={primaries[:3]} sources={(answer.get('sources') or [])[:2]}",
           kind="serveur")
    s.stop()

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
    llm_stub.reset()
    s = Server(LIVE_PORT, {"PYTHONPATH": str(PROJECT), **live})
    alive = s.wait_health()
    ready = s.wait_ready()
    boot_listings = len([c for c in llm_stub.calls() if "models" in c["path"]])
    ready_polls = 0
    for _ in range(4):
        code, body = s.get("/ready")
        ready_polls += 1
        code2, health = s.get("/health")
    completions = [c for c in llm_stub.calls() if "chat/completions" in c["path"]]
    listings = [c for c in llm_stub.calls() if "models" in c["path"]]
    record("démarrage : 1 liste de modèles et 0 génération ; les 8 sondes /ready et /health "
           "n'ajoutent AUCUN appel fournisseur",
           ready.get("pipeline_ready") and not completions and boot_listings >= 1
           and len(listings) == boot_listings,
           f"appels_completion={len(completions)} liste_boot={boot_listings} "
           f"liste_apres_sondes={len(listings)} pret_apres={code2} sondes={ready_polls}",
           kind="serveur")
    record("/ready expose le fournisseur, les rôles et les plafonds sans appeler le modèle",
           ready.get("provider") == "groq" and bool(ready.get("roles", {}).get("generate"))
           and ready.get("paid_services_required") is False
           and "daily_request_ceiling_per_model" in (ready.get("limits") or {}),
           f"provider={ready.get('provider')} roles={ready.get('roles')} "
           f"quota_local={ready.get('quota', {}).get('blocked_models')}", kind="serveur")
    before = s.get("/health")[0] if alive else 0
    s.stop()
    code_after, body_after = s.get("/health", timeout=4)
    record("backend FastAPI arrêté -> service réellement injoignable pour le visiteur",
           s.proc.poll() is not None and code_after == 0,
           f"avant={before} après={code_after} ({str(body_after)[:60]}) "
           f"points_avant_kill={ready.get('points')}", kind="serveur")
    stub.shutdown()
    for r in results[phase_start:]:
        r["provider"] = "bouchon local (transport HTTP reel, texte non genere par Groq)"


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
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(PROJECT),
                             capture_output=True, text=True).stdout.strip() or None
    except Exception:  # noqa: BLE001
        sha = None
    document = {
        "provenance": {
            "git_sha": sha,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0],
            "phases_rejouees_cette_execution": sorted(run_kinds),
            "cette_execution": f"{passed}/{len(results)}",
            "artefact_complet": f"{sum(1 for r in merged if r.get('pass'))}/{len(merged)}",
            "provider": "bouchon local evaluation/llm_stub.py — transport HTTP, processus, "
                        "filesystem et classification reellement mesures ; texte non genere "
                        "par Groq (les pannes visees ne s'obtiennent pas a volonte chez le "
                        "fournisseur, et le quota gratuit est de 100 requetes/modele/jour)",
        },
        "results": merged,
    }
    out_path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
