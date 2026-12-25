"""Orchestrateur RAG multi-agents.

Chemin d'execution reel :

    retrieval (Qdrant embarque) -> routage/grading (Claude) -> [web_search]
        -> generation (Claude) -> evaluation LLM-as-judge (Claude) -> reponse

Contraintes de robustesse :

  * le modele d'embedding et le client Anthropic sont des singletons de processus ;
  * chaque appel reseau a un delai explicite et un nombre de tentatives borne ;
  * une panne du routeur ou de l'evaluation ne bloque jamais la reponse principale ;
  * aucun contexte documentaire n'est invente quand la recherche ne trouve rien.
"""

import json
import os
import sys
import threading
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from core import vector_store  # noqa: E402
from core.telemetry import describe_exception, log, step  # noqa: E402

ORCHESTRATOR_VERSION = "embedded-vector-store-v6-graded-evidence"

ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
LLM_CONNECT_TIMEOUT = float(os.getenv("LLM_CONNECT_TIMEOUT", "10"))
LLM_READ_TIMEOUT = float(os.getenv("LLM_READ_TIMEOUT", "120"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "8"))
# Plancher anti-bruit, pas un juge de pertinence : avec bge-small-en-v1.5 les scores
# top-1 se recouvrent (mesure logs/score_bands.json — medianes 0.687 pour les questions
# couvertes par le PDF, 0.577 hors sujet, 0.689 hors document). Le tri qualite est fait
# par le grader LLM de grade_documents_route, pas par une distance.
SIMILARITY_FLOOR = float(os.getenv("SIMILARITY_FLOOR", "0.20"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))

TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

# Anthropic repond « credit balance is too low » avec un HTTP 400 invalid_request_error,
# pas avec un 402 : sans cette liste, une panne definitive serait lue comme une erreur
# inattendue et le visiteur serait invite a reessayer sans fin.
BILLING_MARKERS = ("credit balance is too low", "purchase credits", "insufficient credits",
                   "billing", "exceeded your current quota")

_anthropic_client = None
_graphs: Dict[str, Any] = {}


# ============================================================
# 1. ETAT DU GRAPHE
# ============================================================

class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]
    request_id: str
    question: str
    response_language: str
    context: str
    sources: List[str]
    steps: List[str]
    answer: str
    evaluation: Optional[Dict[str, Any]]


# ============================================================
# 2. CLIENT ANTHROPIC PARTAGE
# ============================================================

def get_anthropic_client():
    """Un seul client HTTP pour tout le processus : la pool de connexions est reusee."""
    global _anthropic_client
    if _anthropic_client is not None:
        return _anthropic_client

    import httpx
    from anthropic import Anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY absente de l'environnement du conteneur")

    # Le SDK applique deja, pour ces delais et ce nombre de tentatives, un backoff
    # exponentiel borne et ne retente ni 401/403/404 ni les credits epuises.
    _anthropic_client = Anthropic(
        api_key=api_key,
        timeout=httpx.Timeout(LLM_READ_TIMEOUT, connect=LLM_CONNECT_TIMEOUT),
        max_retries=LLM_MAX_RETRIES,
    )
    return _anthropic_client


def classify_llm_error(exc: BaseException) -> Dict[str, Any]:
    """Distingue une panne temporaire d'une panne definitive, sans divulguer de secret.

    `kind` vaut "transient" (le retry a un sens), "permanent" (retourner la meme erreur
    jusqu'a une action humaine) ou "unknown".
    """
    status = getattr(exc, "status_code", None)
    info = describe_exception(exc)
    # Un 401/400 venu du SDK peut arriver enveloppe par le graphe : le statut est alors porte
    # par un maillon de la chaine. Le manquer ferait passer une panne definitive pour une panne
    # inconnue, et le visiteur recevrait un « reessayez » inutile.
    if not isinstance(status, int):
        status = info.get("http_status")
    info["http_status"] = status
    text = (info["error"] or "").lower()
    network = info["error_type"] in ("APIConnectionError", "APITimeoutError")
    info["retryable"] = bool(isinstance(status, int) and status in TRANSIENT_STATUS) or network
    info["kind"] = "transient" if info["retryable"] else "unknown"

    if status == 401:
        info["meaning"] = "cle API invalide ou revoquee"
        info["code"] = "auth"
        info["kind"] = "permanent"
    elif status == 403:
        info["meaning"] = "acces refuse au modele"
        info["code"] = "forbidden"
        info["kind"] = "permanent"
    elif status == 404:
        info["meaning"] = f"modele {ANTHROPIC_MODEL} inexistant pour cette cle"
        info["code"] = "model_missing"
        info["kind"] = "permanent"
    elif status == 402 or any(marker in text for marker in BILLING_MARKERS):
        info["meaning"] = "credits du fournisseur epuises"
        info["code"] = "billing"
        info["kind"] = "permanent"
        info["retryable"] = False
    elif status == 429:
        info["meaning"] = "debit limite : trop de requetes, le quota se reconstitue"
        info["code"] = "rate_limit"
    elif network:
        info["meaning"] = "reseau vers api.anthropic.com coupe"
        info["code"] = "network"
        info["retryable"] = True
        info["kind"] = "transient"
    else:
        info["meaning"] = "erreur inattendue"
        info["code"] = "unknown"
    return info


_usage_lock = threading.Lock()
_usage_by_request: Dict[str, Dict[str, Any]] = {}


def _record_usage(request_id: str, kind: str, usage: Dict[str, int]) -> None:
    """Le routeur est une arete conditionnelle : il ne peut pas ecrire dans l'etat.
    Les compteurs sont donc accumules par requete, puis recoveres a la fin du graphe."""
    with _usage_lock:
        if len(_usage_by_request) > 64:
            for stale in list(_usage_by_request)[:-32]:
                _usage_by_request.pop(stale, None)
        entry = _usage_by_request.setdefault(request_id, {"calls": {}})
        entry["calls"][kind] = usage
        entry["input_tokens"] = sum(c["input"] for c in entry["calls"].values())
        entry["output_tokens"] = sum(c["output"] for c in entry["calls"].values())


def take_usage(request_id: str) -> Dict[str, Any]:
    with _usage_lock:
        return _usage_by_request.pop(request_id, {}) or {}


def call_llm(request_id: str, kind: str, **kwargs) -> str:
    """Appel Claude unique, delays et retry geres au niveau du SDK."""
    client = get_anthropic_client()
    try:
        with step(request_id, f"anthropic.{kind}", "anthropic", model=ANTHROPIC_MODEL):
            message = client.messages.create(model=ANTHROPIC_MODEL, **kwargs)
            text = extract_text_safely(message)
            _record_usage(request_id, kind, token_usage(message))
            return text
    except Exception as exc:
        details = classify_llm_error(exc)
        log().error(f"[{request_id}] anthropic.{kind} echec http_status={details['http_status']} "
                    f"retryable={details['retryable']} meaning={details['meaning']} "
                    f"chain={details['exception_chain'][:200]}")
        raise


def token_usage(message: Any) -> Dict[str, int]:
    usage = getattr(message, "usage", None)
    return {
        "input": int(getattr(usage, "input_tokens", 0) or 0),
        "output": int(getattr(usage, "output_tokens", 0) or 0),
    }


def extract_text_safely(message: Any) -> str:
    """Concatene tous les blocs de texte d'une reponse Anthropic."""
    blocks = getattr(message, "content", None)
    if not blocks:
        return ""

    texts = []
    for block in blocks:
        if isinstance(block, dict) and "text" in block:
            texts.append(str(block["text"]))
        elif hasattr(block, "text"):
            texts.append(str(block.text))
    return "\n".join(texts).strip()


# ============================================================
# 3. HELPERS HISTORIQUE / LANGUE
# ============================================================

def format_message_for_history(message: BaseMessage) -> str:
    if isinstance(message, AIMessage):
        return f"Assistant: {message.content}"
    if isinstance(message, HumanMessage):
        return f"Utilisateur: {message.content}"
    return f"{getattr(message, 'type', 'Message')}: {message.content}"


def format_history(messages: List[BaseMessage], max_messages: int = 12) -> str:
    if not messages:
        return "Aucun historique conversationnel disponible."
    return "\n".join(format_message_for_history(m) for m in messages[-max_messages:])


def get_language_instruction(response_language: str) -> str:
    if (response_language or "fr").lower().strip() == "en":
        return (
            "Language rule: always answer in English. Even if the user asks in French and even "
            "if the source documents are in French, your final answer must be written in clear, "
            "professional English."
        )
    return (
        "Règle de langue : réponds toujours en français. Même si certains documents ou termes "
        "techniques sont en anglais, ta réponse finale doit être rédigée en français clair et "
        "professionnel."
    )


# ============================================================
# 4. NŒUDS DU GRAPHE
# ============================================================

def retrieve_node(state: AgentState) -> Dict[str, Any]:
    request_id = state.get("request_id", "-")

    with step(request_id, "retrieve", vector_store.status().get("backend", "?"),
              collection=vector_store.status().get("collection"), top_k=RETRIEVAL_TOP_K) as info:
        hits = vector_store.search(state["question"], top_k=RETRIEVAL_TOP_K, request_id=request_id)

    usable = [h for h in hits if h["score"] >= SIMILARITY_FLOOR and h["text"]]
    info["raw_hits"] = len(hits)
    info["kept_hits"] = len(usable)
    info["best_score"] = round(max([h["score"] for h in hits], default=0.0), 4)

    context = "\n\n".join(f"[{h['file_name']} — p. {h['page']}]\n{h['text']}" for h in usable)
    sources: List[str] = []
    for hit in usable:
        label = f"{hit['file_name']} — p. {hit['page']}"
        if label not in sources:
            sources.append(label)

    return {
        "context": context,
        "sources": sources,
        "steps": state.get("steps", []) + ["Retrieval vectoriel (Qdrant local)"],
    }


def grade_documents_route(state: AgentState) -> Literal["generate", "web_search"]:
    """Le routeur decide si les documents locaux ou l'historique suffisent."""
    request_id = state.get("request_id", "-")

    if not state.get("context"):
        log().info(f"[{request_id}] routeur: aucun contexte documentaire, tentative de recherche web")
        return "web_search"

    prompt = f"""Analyse la question, l'historique conversationnel et le contexte documentaire.

Tu dois répondre UNIQUEMENT par 'OUI' ou 'NON'.

Réponds OUI si :
- le contexte documentaire contient l'information nécessaire ;
- OU l'historique conversationnel contient l'information nécessaire ;
- OU la question est une question de suivi qui dépend de la conversation précédente.

Réponds NON seulement si ni le contexte documentaire ni l'historique ne permettent de répondre.

Historique conversationnel :
{format_history(state.get("messages", []))}

Question actuelle :
{state['question']}

Contexte documentaire :
{state['context'][:6000]}
"""

    try:
        decision = call_llm(request_id, "router", max_tokens=8,
                            messages=[{"role": "user", "content": prompt}]).upper()
    except Exception as exc:
        # Un routeur indisponible ne doit pas empecher d'exploiter les documents deja trouves.
        log().warning(f"[{request_id}] routeur indisponible ({type(exc).__name__}), "
                      f"generation directe depuis le contexte documentaire")
        return "generate"

    routed = "generate" if ("OUI" in decision or "YES" in decision) else "web_search"
    log().info(f"[{request_id}] routeur: {decision[:20]!r} -> {routed}")
    return routed


def web_search_node(state: AgentState) -> Dict[str, Any]:
    """Recherche web de dernier recours. N'ajoute aucune source si rien n'est trouve.

    Le routeur vient de juger les passages vectoriels insuffisants : ils sont retires
    du contexte et des sources. Sinon une question hors sujet recoit quand meme 8
    passages (le score cosine ne separe pas le pertinent de l'etranger, voir
    logs/score_bands.json) et la reponse s'invente des citations de pages sans
    rapport. Mesure logs/grader_decisions.json : 12/12 questions pertinentes
    gardent leur contexte, 11/11 hors sujet ou hors document passent ici, donc ce
    filtre n'a provoque aucun faux refus.
    """
    request_id = state.get("request_id", "-")
    web_context = ""

    try:
        url = "https://api.duckduckgo.com/?q=" + urllib.parse.quote(state["question"]) + "&format=json&no_html=1"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; NovaTechCopilot/1.0)"})
        with urllib.request.urlopen(req, timeout=8) as response:
            data = json.loads(response.read().decode("utf-8", "replace"))

        web_context = str(data.get("AbstractText") or "")
        if not web_context and data.get("RelatedTopics"):
            first = data["RelatedTopics"][0]
            if isinstance(first, dict):
                web_context = str(first.get("Text") or "")
    except Exception as exc:
        log().warning(f"[{request_id}] recherche web indisponible: {type(exc).__name__}")

    if not web_context:
        return {
            "context": "",
            "sources": [],
            "steps": state.get("steps", []) + ["Web Search: aucune source publique trouvée"],
        }

    return {
        "context": f"[Données web complémentaires, hors base documentaire interne] :\n{web_context}",
        "sources": ["Web (DuckDuckGo Instant Answer)"],
        "steps": state.get("steps", []) + ["Web Search Fallback"],
    }


def generate_node(state: AgentState) -> Dict[str, Any]:
    request_id = state.get("request_id", "-")
    language = state.get("response_language", "fr")
    context = state.get("context", "")

    if context:
        evidence_rule = (
            "N'utilise QUE le contexte documentaire fourni. Cite précisément les valeurs "
            "(chiffres, durées, pourcentages) telles qu'elles apparaissent dans le document. "
            "Si une partie de la question n'est pas couverte, dis-le explicitement."
        )
    else:
        evidence_rule = (
            "Aucun passage pertinent n'a été trouvé dans la base documentaire. Tu dois donc "
            "déclarer clairement que l'information est absente des documents. N'invente AUCUNE "
            "donnée, AUCUN chiffre et AUCUNE source. Tu peux proposer de reformuler la question."
        )

    system_prompt = f"""Tu es un copilote de connaissance d'entreprise pour NovaTech Industries.

Règles :
1. Réponds de façon claire, structurée et professionnelle.
2. {evidence_rule}
3. Utilise l'historique conversationnel pour répondre aux questions de suivi.
4. Ne prétends pas qu'une information manque si elle figure dans l'historique.
5. {get_language_instruction(language)}
"""

    user_prompt = f"""Historique conversationnel :
{format_history(state.get("messages", []))}

Contexte documentaire :
{context if context else "(aucun passage récupéré)"}

Question actuelle :
{state['question']}

Réponds maintenant à la question de l'utilisateur.
"""

    with step(request_id, "generate", "anthropic", model=ANTHROPIC_MODEL) as info:
        final_answer = call_llm(request_id, "generate", max_tokens=MAX_TOKENS,
                                system=system_prompt,
                                messages=[{"role": "user", "content": user_prompt}])
        info["answer_chars"] = len(final_answer)

    if not final_answer:
        raise RuntimeError("Claude a renvoyé une réponse vide")

    return {
        "answer": final_answer,
        "messages": [AIMessage(content=final_answer)],
        "steps": state.get("steps", []) + ["Génération Claude"],
    }


def evaluate_node(state: AgentState) -> Dict[str, Any]:
    """LLM-as-judge. Une panne ici ne doit jamais faire echouer la reponse."""
    request_id = state.get("request_id", "-")

    eval_prompt = f"""Tu es un évaluateur qualité pour un système RAG.
Évalue la réponse selon 3 critères entre 0 et 1 :
- faithfulness : fidélité au contexte fourni, sans hallucination
- relevance : pertinence par rapport à la question
- completeness : complétude de la réponse

Réponds UNIQUEMENT en JSON brut, sans markdown.

Question :
{state['question']}

Contexte :
{state.get('context', '')[:2000]}

Réponse :
{state.get('answer', '')}

Format attendu :
{{"faithfulness": 0.9, "relevance": 0.8, "completeness": 0.7}}"""

    try:
        raw = call_llm(request_id, "evaluate", max_tokens=200,
                       messages=[{"role": "user", "content": eval_prompt}])
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"pas de JSON dans la sortie de l'evaluateur: {raw[:80]!r}")
        scores = json.loads(raw[start:end + 1])
        normalised = {key: round(max(0.0, min(1.0, float(scores[key]))), 2)
                      for key in ("faithfulness", "relevance", "completeness") if key in scores}
        if not normalised:
            raise ValueError("scores absents du JSON rendu")
    except Exception as exc:
        log().warning(f"[{request_id}] evaluation indisponible ({type(exc).__name__}) — reponse conservee")
        return {"evaluation": None, "steps": state.get("steps", []) + ["Évaluation indisponible"]}

    return {"evaluation": normalised, "steps": state.get("steps", []) + ["Évaluation LLM-as-judge"]}


# ============================================================
# 5. COMPOSITION DU GRAPHE
# ============================================================

workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate", generate_node)
workflow.add_node("evaluate", evaluate_node)
workflow.set_entry_point("retrieve")
workflow.add_conditional_edges("retrieve", grade_documents_route,
                               {"generate": "generate", "web_search": "web_search"})
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", "evaluate")
workflow.add_edge("evaluate", END)


def get_graph():
    if "plain" not in _graphs:
        _graphs["plain"] = workflow.compile()
    return _graphs["plain"]


def get_redis_graph(request_id: str):
    """Checkpoint Redis optionnel. Retourne None si Redis n'est pas disponible."""
    if "redis" in _graphs:
        return _graphs["redis"] or None

    url = os.getenv("REDIS_URL", "redis://localhost:6379")
    try:
        # Import paresseux : un paquet absent ou casse ne doit pas empecher le chat.
        from langgraph.checkpoint.redis import RedisSaver

        saver_context = RedisSaver.from_conn_string(url)
        saver = saver_context.__enter__()
        saver.setup()
        _graphs["redis"] = workflow.compile(checkpointer=saver)
        _graphs["redis_context"] = saver_context
        log().info(f"[{request_id}] checkpoint Redis actif (thread_id = session_id)")
    except Exception as exc:
        log().warning(f"[{request_id}] Redis indisponible ({type(exc).__name__}), "
                      f"memoire de session via chat_history")
        _graphs["redis"] = None
    return _graphs["redis"]


# ============================================================
# 6. EXECUTION
# ============================================================

def _wants_redis() -> bool:
    return os.getenv("USE_REDIS_CHECKPOINT", "false").strip().lower() in ("1", "true", "yes", "on")


def _to_langchain_messages(chat_history: Optional[List[Dict[str, Any]]]) -> List[BaseMessage]:
    messages: List[BaseMessage] = []
    for msg in chat_history or []:
        if not isinstance(msg, dict):
            continue
        role, content = msg.get("role"), msg.get("content", "")
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    return messages


def run_agentic_rag(
    question: str,
    session_id: str = "default_session",
    chat_history: Optional[list] = None,
    response_language: str = "fr",
    request_id: str = "-",
) -> dict:
    language = (response_language or "fr").lower().strip()
    if language not in ("fr", "en"):
        language = "fr"

    messages = _to_langchain_messages(chat_history)
    if not messages or messages[-1].content != question:
        messages.append(HumanMessage(content=question))

    inputs: AgentState = {
        "request_id": request_id,
        "question": question,
        "response_language": language,
        "messages": messages,
        "context": "",
        "sources": [],
        "steps": [],
        "answer": "",
        "evaluation": None,
    }

    graph = get_redis_graph(request_id) if _wants_redis() else None
    if graph is None:
        graph = get_graph()

    config = {"configurable": {"thread_id": session_id}}
    with step(request_id, "graph.invoke", "langgraph", session=session_id, language=language) as info:
        output = graph.invoke(inputs, config=config)
        info["answer_chars"] = len(output.get("answer", ""))
        info["sources"] = len([s for s in output.get("sources", []) if s])

    usage = take_usage(request_id)
    if usage:
        log().info(f"[{request_id}] tokens in={usage.get('input_tokens')} "
                   f"out={usage.get('output_tokens')} calls={sorted(usage.get('calls', {}))}")

    return {
        "answer": output.get("answer", ""),
        "sources": [s for s in output.get("sources", []) if s],
        "steps": output.get("steps", []),
        "context": output.get("context", ""),
        "evaluation": output.get("evaluation"),
        "language": language,
        "usage": usage,
    }
