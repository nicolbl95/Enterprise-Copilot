"""API FastAPI du Copilot.

Deux niveaux de disponibilite sont volontairement separes :

  * /health : le processus HTTP est vivant ;
  * /ready  : le pipeline RAG est reellement operationnel (base vectorielle chargee,
    modele d'embedding resident, fournisseur LLM valide et joignable).

Les visiteurs publics ne recoivent jamais de traceback interne : detail technique part
dans les logs, identifiant de requete part dans la reponse.
"""

import os
import sys
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from core import llm  # noqa: E402
from core.graph import pipeline_status, prepare, run_copilot  # noqa: E402
from core.telemetry import describe_exception, log, step  # noqa: E402


# ============================================================
# 1. GARDE-FOUS DE DEMONSTRATION PUBLIQUE
# ============================================================

MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "800"))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))
MAX_CONCURRENT_RUNS = int(os.getenv("MAX_CONCURRENT_RUNS", "3"))
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "12"))
RATE_LIMIT_WINDOW_S = float(os.getenv("RATE_LIMIT_WINDOW_S", "60"))
INGEST_TOKEN = os.getenv("INGEST_TOKEN", "")

_runs = threading.BoundedSemaphore(MAX_CONCURRENT_RUNS)
_rate_lock = threading.Lock()
_rate_hits: Dict[str, Deque[float]] = defaultdict(deque)

BOOT_TIMEOUT = float(os.getenv("BOOT_TIMEOUT", "300"))
_pipeline_ready = threading.Event()
_boot_error: Dict[str, Optional[str]] = {"detail": None}
# Panne du fournisseur LLM detectee en cours de service (cle revoquee, modele retire, quota
# gratuit du jour epuise) : ni un retry ni un nouvel envoi ne peut la resoudre dans l'heure,
# donc le pipeline est declare non pret et les questions sont refusees avant l'appel.
# `until` porte la duree de blocage — annoncee par le fournisseur ou supputee par nous.
# `announced` distingue les deux : une heure de reprise ne s'affiche que si le fournisseur
# l'a vraiment communiquee (en-tete de reset ou « try again in … »), jamais sur une supputation.
_provider_error: Dict[str, Any] = {"detail": None, "kind": None, "until": None, "announced": None}

# File d'attente bornee : au-dela du semaphore, quelques visiteurs peuvent attendre leur tour,
# mais le nombre d'attentes est plafonne pour ne pas empiler des requetes sans fin sur un
# conteneur a 2 vCPU.
RUN_QUEUE_WAIT_S = float(os.getenv("RUN_QUEUE_WAIT_S", "25"))
MAX_QUEUE_WAITERS = int(os.getenv("MAX_QUEUE_WAITERS", "6"))
_queue_lock = threading.Lock()
_queue_waiters = 0

# La cause affichee au visiteur doit nommer le motif reel. Annoncer « credits epuises » a
# propos d'une cle revoquee enverrait le proprietaire verifier la mauvaise chose.
PROVIDER_CAUSES = {
    "fr": {
        "billing": "les crédits payants du fournisseur d'IA côté serveur sont épuisés",
        "auth": "la clé API du fournisseur d'IA côté serveur est invalide ou révoquée",
        "key_missing": "la clé API du fournisseur d'IA n'a jamais été configurée côté serveur",
        "forbidden": "le compte du fournisseur d'IA côté serveur n'a pas accès à ce modèle",
        "model_missing": "le modèle demandé n'existe plus chez le fournisseur côté serveur",
        "quota_day": "le quota gratuit quotidien du fournisseur d'IA est épuisé",
        "quota_jour": "le quota gratuit quotidien du fournisseur d'IA est épuisé",
        "quota_tokens": "le volume quotidien de tokens du quota gratuit est atteint",
        "network": "le serveur ne parvient pas à joindre le fournisseur d'IA",
        "blocked": "l'accès au fournisseur d'IA est bloqué par un filtre réseau",
        "upstream": "le fournisseur d'IA côté serveur ne répond pas",
        "empty": "le modèle répond vide",
        "budget": "la question mobilise trop d'appels au modèle",
        "rate_limit": "le débit du quota gratuit est temporairement saturé",
        "unknown": "le générateur de réponses côté serveur est hors service",
    },
    "en": {
        "billing": "the paid AI provider credits on the server side are exhausted",
        "auth": "the AI provider API key on the server side is invalid or revoked",
        "key_missing": "the AI provider API key was never configured on the server side",
        "forbidden": "the provider account on the server side cannot access this model",
        "model_missing": "the requested model no longer exists at the server-side provider",
        "quota_day": "the provider's free daily quota is exhausted",
        "quota_jour": "the provider's free daily quota is exhausted",
        "quota_tokens": "the free daily token volume has been reached",
        "network": "the server cannot reach the AI provider",
        "blocked": "access to the AI provider is blocked by a network filter",
        "upstream": "the AI provider is not answering",
        "empty": "the model returned an empty answer",
        "budget": "the question uses too many model calls",
        "rate_limit": "the free rate limit is temporarily saturated",
        "unknown": "the answer generator on the server side is out of service",
    },
}


def provider_block_active() -> bool:
    """Le verrou fournisseur est-il encore juste ? Un quota du jour se leve tout seul."""
    until = _provider_error.get("until")
    if _provider_error["detail"] and until and time.time() >= until:
        log().info("blocage fournisseur echu (reprise du quota) — pipeline rendu a nouveau "
                   "disponible sans redemarrage")
        clear_provider_block()
        _pipeline_ready.set()
        return False
    return bool(_provider_error["detail"])


def clear_provider_block() -> None:
    _provider_error["detail"] = None
    _provider_error["kind"] = None
    _provider_error["until"] = None
    # Sans cette remise a zero, l'heure annoncee par un quota epuise voyagerait jusqu'a un
    # blocage sans rapport (cle revoquee) et mentirait au visiteur sur la reprise.
    _provider_error["announced"] = None


def resume_hint(language: str) -> str:
    """Heure de reprise uniquement quand le fournisseur l'a annoncee — sinon rien.

    Mesure reelle (2026-12-25) : les compteurs gratuits Groq sont par modele et glissants
    (remises a zero lues a +19 h 26 m et +16 h 19 m), donc « a minuit UTC » etait une garantie
    non documentee. Un instant UTC absolu est affiche, pas un compte a rebours : la banniere
    est recalculee a chaque clic et un decompte fige deviendrait faux silencieusement.
    """
    until = _provider_error.get("until")
    if not until or not _provider_error.get("announced"):
        return ""
    if (language or "").lower().startswith("en"):
        return f" (the provider announces a resumption around {time.strftime('%H:%M UTC', time.gmtime(until))})"
    return f" (reprise annoncee vers {time.strftime('%H:%M UTC', time.gmtime(until))})"


def provider_text(language: str) -> str:
    table = USER_MESSAGES["en" if (language or "").lower().startswith("en") else "fr"]
    causes = PROVIDER_CAUSES["en" if (language or "").lower().startswith("en") else "fr"]
    cause = causes.get(_provider_error["kind"] or "unknown", causes["unknown"])
    return table["provider"].format(cause=cause + resume_hint(language))


USER_MESSAGES = {
    "fr": {
        "starting": "⏳ Le copilote démarre encore (chargement du modèle d'embedding et de l'index). Réessayez dans quelques secondes.",
        "busy": "⏳ Le serveur traite déjà le maximum de questions simultanées. Réessayez dans un instant.",
        "rate": "🚦 Trop de questions depuis cette adresse. Patientez quelques secondes avant de renvoyer.",
        "empty": "❌ Aucune question reçue.",
        "too_long": f"❌ Question trop longue : {MAX_QUESTION_CHARS} caractères maximum.",
        "llm": "⚠️ Le générateur est momentanément indisponible. Votre question n'a pas été perdue, réessayez.",
        "provider": "🛑 Le générateur de réponses est hors service : {cause}. Réessayez plus tard : réenvoyer la question maintenant ne peut pas améliorer le résultat.",
        "internal": "⚠️ Traitement de la question interrompu. Réessayez ; si le problème persiste, l'équipe est avertie.",
        "vector": "⚠️ La base documentaire n'est pas joignable. Génération impossible sans sources réelles.",
        "queue_full": "⏳ File d'attente pleine elle aussi (questions déjà en cours et en attente). Réessayez dans une minute.",
    },
    "en": {
        "starting": "⏳ The copilot is still starting up (embedding model and index loading). Please retry in a few seconds.",
        "busy": "⏳ The server is already handling the maximum number of concurrent questions. Please retry shortly.",
        "rate": "🚦 Too many questions from this address. Please wait a few seconds before asking again.",
        "empty": "❌ No question received.",
        "too_long": f"❌ Question too long: {MAX_QUESTION_CHARS} characters maximum.",
        "llm": "⚠️ The generator is momentarily unavailable. Your question was not lost, please retry.",
        "provider": "🛑 The answer generator is out of service: {cause}. Please come back later: resending the question now cannot change the outcome.",
        "internal": "⚠️ Question processing was interrupted. Please retry; if it persists, the team has been notified.",
        "vector": "⚠️ The knowledge base cannot be reached. Generation is not possible without real sources.",
        "queue_full": "⏳ The waiting queue is full too (questions running and queued). Please retry in a minute.",
    },
}


def messages(language: str) -> Dict[str, str]:
    return USER_MESSAGES["en" if (language or "").lower().startswith("en") else "fr"]


def client_key(request: Request) -> str:
    """Identifie le visiteur pour le rate limiting.

    Sur Hugging Face Spaces, le trafic passe par leur proxy : X-Forwarded-For est la
    seule source exploitable. Une adresse spoofable ne protege que du volume accidentel,
    ce qui est l'objectif ici (preserver les credits), pas d'un attaquant determine.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.headers.get("x-real-ip") or (request.client.host if request.client else "inconnu")


def rate_limited(key: str) -> bool:
    now = time.monotonic()
    with _rate_lock:
        hits = _rate_hits[key]
        while hits and now - hits[0] > RATE_LIMIT_WINDOW_S:
            hits.popleft()
        if len(hits) >= RATE_LIMIT_REQUESTS:
            return True
        hits.append(now)
        return False


# ============================================================
# 2. APPLICATION
# ============================================================

app = FastAPI(
    title="Enterprise Knowledge Copilot API",
    description=f"Backend RAG multi-agents : Qdrant embarqué, LangGraph, générateur "
                f"{llm.PROVIDER}, évaluation LLM-as-judge.",
    version="2.1.0",
)


@app.on_event("startup")
def boot_pipeline():
    """Prepare le pipeline avant la premiere requete utilisateur."""
    request_id = f"boot-{uuid.uuid4().hex[:8]}"
    started = time.perf_counter()
    try:
        report = prepare(request_id)
        clear_provider_block()
        _pipeline_ready.set()
        log().info(f"[{request_id}] pipeline operationnel en {time.perf_counter() - started:.1f}s "
                   f"(base={report['vector_store']['backend']}, "
                   f"points={report['vector_store']['points']}, "
                   f"provider={report['llm'].get('provider')}, "
                   f"modeles={report['llm'].get('models')})")
    except Exception as exc:
        info = describe_exception(exc)
        _boot_error["detail"] = f"{info['error_type']}: {info['error']}"[:300]
        log().error(f"[{request_id}] pipeline NON operationnel: {info['exception_chain'][:400]}")
        if note_permanent_provider_failure(request_id, exc):
            reprise = "la reprise du quota" if _provider_error["until"] else "une action de l'operateur"
            log().error(f"[{request_id}] cause : {_provider_error['detail']} — la demonstration "
                        f"refusera les questions jusqu'a {reprise}")


def note_permanent_provider_failure(request_id: str, exc: BaseException) -> Optional[str]:
    """Verrouille le pipeline si le fournisseur LLM est hors service pour un moment long.

    Retourne le message visiteur a afficher, sinon None. Sans ce verrou, chaque visiteur
    relance un pipeline condamne a echouer, et recoit un « reessayez » mensonger.
    """
    details = llm.classify_llm_error(exc)
    if details["kind"] != "permanent":
        return None
    # Toute la chaine est examinee : le graphe enveloppe l'erreur du fournisseur dans un
    # RuntimeError, et verifier seulement l'exception de tete laisserait le pipeline ouvert
    # sur une panne definitive.
    if not describe_exception(exc)["provider_error"] and not details.get("provider_error"):
        return None
    _provider_error["detail"] = f"{details['meaning']} (http={details['http_status']})"[:200]
    code = details.get("code", "unknown")
    # Un quota journalier porte une heure de reprise : le verrou se leve tout seul, une cle
    # revoquee ne se releve jamais toute seule.
    if code in ("quota_day", "quota_jour", "quota_tokens"):
        # « quota_jour » vient du releve local, « quota_day » du 429 du fournisseur : le visiteur
        # voit la meme cause, l'API doit donc exposer un seul code de classe pour l'afficher.
        _provider_error["kind"] = "quota_tokens" if code == "quota_tokens" else "quota_day"
        release, announced = (llm.next_release() if code != "quota_tokens" else (None, False))
        if release is None:
            reset = details.get("retry_after") or _seconds_to_utc_midnight()
            release, announced = time.time() + float(reset), bool(details.get("resume_announced"))
        _provider_error["until"] = release
        _provider_error["announced"] = announced
    else:
        _provider_error["kind"] = code
        _provider_error["until"] = None
        _provider_error["announced"] = None
    _pipeline_ready.clear()
    log().error(f"[{request_id}] fournisseur LLM hors service: "
                f"{_provider_error['detail']} — readiness abaissee, questions refusees avant appel "
                f"(reprise: {'automatique' if _provider_error['until'] else 'intervention operateur'})")
    return _provider_error["detail"]


def _seconds_to_utc_midnight() -> float:
    now = time.gmtime()
    return max(60.0, 86400 - (now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec))


def reserve_queue_slot() -> bool:
    global _queue_waiters
    with _queue_lock:
        if _queue_waiters >= MAX_QUEUE_WAITERS:
            return False
        _queue_waiters += 1
        return True


def release_queue_slot() -> None:
    global _queue_waiters
    with _queue_lock:
        _queue_waiters = max(0, _queue_waiters - 1)


# ============================================================
# 3. SCHMAS
# ============================================================

class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatRequest(BaseModel):
    question: str = ""
    session_id: Optional[str] = None
    chat_history: List[ChatMessage] = Field(default_factory=list)
    response_language: str = "fr"


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    steps: List[str]
    session_id: str
    evaluation: Optional[Dict[str, Any]] = None
    usage: Dict[str, Any] = Field(default_factory=dict)
    request_id: str = ""
    timing_ms: int = 0


class IngestRequest(BaseModel):
    recreate: bool = False


# ============================================================
# 4. NORMALISATION
# ============================================================

def normalize_api_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if text:
                    parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(content, dict):
        return str(content.get("text") or content.get("content") or "")
    return str(content)


def normalize_chat_history(messages_in: List[ChatMessage]) -> List[Dict[str, str]]:
    clean = []
    for msg in messages_in:
        role = msg.role
        content = normalize_api_content(msg.content)
        if role in ("user", "assistant") and content.strip():
            clean.append({"role": role, "content": content.strip()})
    return clean[-MAX_HISTORY_MESSAGES:]


def normalize_response_language(language: str) -> str:
    return "en" if (language or "fr").lower().strip().startswith("en") else "fr"


# ============================================================
# 5. ROUTES
# ============================================================

@app.get("/health")
async def health():
    """Disponibilite du processus uniquement."""
    return {"status": "ok", "service": "Enterprise Knowledge Copilot", "version": "2.1.0"}


@app.get("/ready")
async def ready():
    """Disponibilite operationnelle reelle du pipeline RAG.

    Cette route ne consomme aucun quota fournisseur : elle relit l'etat mesure au demarrage
    et le rele local des appels, sans generer un seul token.
    """
    status = pipeline_status()
    provider_info = status.get("llm", {})
    active = provider_block_active()
    ok = _pipeline_ready.is_set()
    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "pipeline_ready": ok,
            "boot_error": _boot_error["detail"],
            "provider_error": _provider_error["detail"],
            "provider_kind": _provider_error["kind"],
            # Champ omis (None) quand aucune reprise n'a ete annoncee par le fournisseur :
            # l'UI n'a alors rien d'honnete a afficher, et l'abstention est plus vraie qu'une
            # heure calculee par nous.
            "provider_resumes_at": (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(_provider_error["until"]))
                                    if active and _provider_error.get("until")
                                    and _provider_error.get("announced") else None),
            "vector_store_backend": status.get("vector_store", {}).get("backend"),
            # Mode de classement reel (cosine seule ou fusion lexicale) : une mesure de qualite
            # publique doit pouvoir dire quelle configuration a repondu.
            "retrieval": status.get("vector_store", {}).get("retrieval"),
            # Sante de la base : une reconstruction de secours qui a reussi ne doit pas rester
            # invisible, sinon la veille verrait un 200 la ou le service vient de tomber et se
            # retablir.
            "vector_error": status.get("vector_store", {}).get("error"),
            "vector_search_errors": status.get("vector_store", {}).get("search_errors"),
            "vector_recovery_attempts": status.get("vector_store", {}).get("recovery_attempts"),
            "points": status.get("vector_store", {}).get("points"),
            "index_origin": status.get("vector_store", {}).get("index_origin"),
            "sources": status.get("vector_store", {}).get("source_files"),
            "llm_ok": bool(provider_info.get("ok")) and not active,
            "provider": provider_info.get("provider") or llm.PROVIDER,
            "models": provider_info.get("models"),
            "roles": provider_info.get("roles"),
            "quota": llm.quota_snapshot(),
            "telemetry": status.get("telemetry"),
            "checkpoint": status.get("checkpoint"),
            "paid_services_required": False,
            "limits": {
                "max_concurrent_runs": MAX_CONCURRENT_RUNS,
                "max_queue_waiters": MAX_QUEUE_WAITERS,
                "queue_wait_s": RUN_QUEUE_WAIT_S,
                "rate_limit": f"{RATE_LIMIT_REQUESTS}/{int(RATE_LIMIT_WINDOW_S)}s",
                "max_question_chars": MAX_QUESTION_CHARS,
                "max_history_messages": MAX_HISTORY_MESSAGES,
                "max_tokens_per_question": llm.MAX_TOKENS_PER_QUESTION,
                "max_llm_calls_per_question": llm.MAX_CALLS_PER_QUESTION,
                "daily_request_ceiling_per_model": llm.DAILY_REQUEST_LIMIT,
                "daily_token_ceiling_per_model": llm.DAILY_TOKEN_LIMIT,
            },
        },
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request):
    request_id = uuid.uuid4().hex[:10]
    language = normalize_response_language(request.response_language)
    ui = messages(language)
    session_id = (request.session_id or f"anon-{uuid.uuid4().hex[:12]}")[:64]
    started = time.perf_counter()

    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail=ui["empty"])

    if len(question) > MAX_QUESTION_CHARS:
        raise HTTPException(status_code=413, detail=ui["too_long"])

    if provider_block_active():
        log().warning(f"[{request_id}] requete refusee: fournisseur LLM hors service "
                      f"({_provider_error['detail']})")
        raise HTTPException(status_code=503, detail=f"{provider_text(language)} (référence {request_id})")

    if not _pipeline_ready.is_set():
        log().warning(f"[{request_id}] requete refusee: pipeline pas encore pret")
        raise HTTPException(status_code=503, detail=ui["starting"])

    if rate_limited(client_key(http_request)):
        log().warning(f"[{request_id}] rate limit atteint")
        raise HTTPException(status_code=429, detail=ui["rate"])

    if not _runs.acquire(blocking=False):
        # File d'attente bornee : quelques visiteurs peuvent patienter leur tour, au-dela
        # on refuse plutot que d'empiler des requetes que le conteneur ne traitera pas.
        if not reserve_queue_slot():
            log().warning(f"[{request_id}] file d'attente pleine ({MAX_QUEUE_WAITERS} en attente)")
            raise HTTPException(status_code=503, detail=ui["queue_full"])
        try:
            if not _runs.acquire(blocking=True, timeout=RUN_QUEUE_WAIT_S):
                log().warning(f"[{request_id}] attente {RUN_QUEUE_WAIT_S}s sans tour libre")
                raise HTTPException(status_code=503, detail=ui["busy"])
        finally:
            release_queue_slot()

    try:
        history = normalize_chat_history(request.chat_history)
        log().info(f"[{request_id}] chat session={session_id} lang={language} "
                   f"question_chars={len(question)} history={len(history)}")

        with step(request_id, "request", "copilot", session=session_id, language=language):
            result = await _invoke_graph(question, session_id, history, language, request_id)

        answer = result.get("answer", "")
        if not answer:
            raise RuntimeError("réponse vide du pipeline")

        return ChatResponse(
            answer=answer,
            sources=[s for s in result.get("sources", []) if s],
            steps=result.get("steps", []),
            session_id=session_id,
            evaluation=result.get("evaluation"),
            usage=result.get("usage") or {},
            request_id=request_id,
            timing_ms=int((time.perf_counter() - started) * 1000),
        )

    except HTTPException:
        raise
    except Exception as exc:
        info = describe_exception(exc)
        status = info.get("http_status") or getattr(exc, "status_code", None)
        log().error(f"[{request_id}] chat echec type={info['error_type']} status={status} "
                    f"chain={info['exception_chain'][:400]}")

        # La qualification vient de `core.llm`, pas du nom de l'exception de tete : une panne
        # du generateur enveloppee par LangGraph doit rester une erreur fournisseur (502), pas
        # un « erreur interne » 500 qui ferait chercher le bug de ce cote-ci.
        details = llm.classify_llm_error(exc)
        if details.get("provider_error") or details["code"] in (
                "auth", "key_missing", "forbidden", "model_missing", "billing", "rate_limit",
                "quota_day",
                "network", "upstream", "empty", "budget", "blocked"):
            code, detail = 502, ui["llm"]
        elif "VectorStoreError" in type(exc).__name__:
            code, detail = 503, ui["vector"]
        else:
            code, detail = 500, f"{ui['internal']} (référence {request_id})"

        if note_permanent_provider_failure(request_id, exc):
            code, detail = 503, f"{provider_text(language)} (référence {request_id})"

        raise HTTPException(status_code=code, detail=detail) from exc
    finally:
        _runs.release()


async def _invoke_graph(question, session_id, history, language, request_id):
    """Le graphe est synchrone (calls HTTP bloquants) : on l'isole dans un thread."""
    import asyncio

    return await asyncio.to_thread(
        run_copilot,
        question,
        session_id=session_id,
        chat_history=history,
        response_language=language,
        request_id=request_id,
    )


@app.post("/ingest")
async def ingest(request: IngestRequest, x_ingest_token: Optional[str] = Header(default=None)):
    """Re-indexation manuelle. Protégée : la démonstration publique ne doit pas pouvoir l'appeler."""
    request_id = uuid.uuid4().hex[:10]

    if not INGEST_TOKEN:
        log().warning(f"[{request_id}] /ingest refusee : INGEST_TOKEN non configure")
        raise HTTPException(status_code=503, detail="Ingestion manuelle désactivée (INGEST_TOKEN non configuré).")
    if x_ingest_token != INGEST_TOKEN:
        log().warning(f"[{request_id}] /ingest token invalide")
        raise HTTPException(status_code=401, detail="Jeton d'ingestion invalide.")

    from core import vector_store

    try:
        with step(request_id, "ingest", "qdrant", recreate=request.recreate):
            outcome = vector_store.reindex(request_id)
        return {"status": "success", "request_id": request_id, **outcome}
    except Exception as exc:
        info = describe_exception(exc)
        log().error(f"[{request_id}] /ingest echec {info['exception_chain'][:300]}")
        raise HTTPException(status_code=500, detail=f"Échec d'ingestion (référence {request_id}).") from exc
