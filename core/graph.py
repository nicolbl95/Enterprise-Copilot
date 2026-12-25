import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict


# ============================================================
# 0. CHEMINS DU PROJET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from agents.orchestrator import ORCHESTRATOR_VERSION, run_agentic_rag  # noqa: E402
from core.telemetry import log, step  # noqa: E402


# ============================================================
# 1. ÉTAT PARTAGÉ DU COPILOT
# ============================================================

class CopilotState(TypedDict, total=False):
    """
    État partagé entre les nœuds du graphe.

    C'est le "plateau" qui circule dans LangGraph :
    question -> agentic_rag -> format_response -> END
    """

    question: str
    session_id: str
    chat_history: List[Dict[str, Any]]
    response_language: str
    request_id: str

    context: str
    sources: List[str]
    steps: List[str]

    raw_answer: str
    final_answer: str
    evaluation: Optional[Dict[str, Any]]
    usage: Optional[Dict[str, Any]]

    trace_id: Optional[str]


# ============================================================
# 2. HELPERS
# ============================================================

def normalize_response_language(language: str | None) -> str:
    """
    Normalise la langue de réponse.

    Valeurs acceptées :
    - fr
    - en
    """

    language = (language or "fr").lower().strip()

    if language not in ["fr", "en"]:
        return "fr"

    return language


# ============================================================
# 3. NŒUD PRINCIPAL : ORCHESTRATEUR AGENTIC RAG
# ============================================================

def agentic_rag_node(state: CopilotState) -> CopilotState:
    """
    Nœud principal qui appelle l'orchestrateur déjà validé.

    agents/orchestrator.py gère :
    - retrieval Qdrant
    - routage / grading
    - génération Claude
    - mémoire conversationnelle
    - évaluation LLM-as-judge
    - langue de réponse FR / EN
    """

    question = state.get("question", "")
    session_id = state.get("session_id", "default_session")
    chat_history = state.get("chat_history", [])
    response_language = normalize_response_language(state.get("response_language", "fr"))

    result = run_agentic_rag(
        question=question,
        session_id=session_id,
        chat_history=chat_history,
        response_language=response_language,
        request_id=state.get("request_id", "-"),
    )

    return {
        **state,
        "response_language": response_language,
        "context": result.get("context", ""),
        "sources": result.get("sources", []),
        "steps": result.get("steps", []),
        "raw_answer": result.get("answer", ""),
        "final_answer": result.get("answer", ""),
        "evaluation": result.get("evaluation"),
        "usage": result.get("usage"),
    }


# ============================================================
# 4. NŒUD DE FORMATAGE FINAL
# ============================================================

def format_response_node(state: CopilotState) -> CopilotState:
    """
    Nœud de sortie.

    Pour l'instant, il ne modifie pas la réponse.
    Il prépare surtout l'étape API REST FastAPI :
    on pourra y standardiser le JSON retourné à l'API.
    """

    final_answer = state.get("final_answer") or state.get("raw_answer") or ""

    return {
        **state,
        "final_answer": final_answer,
    }


# ============================================================
# 5. CONSTRUCTION DU GRAPHE
# ============================================================

def build_copilot_graph():
    """
    Construit le graphe principal du Copilot.

    Structure :
    agentic_rag -> format_response -> END
    """

    graph = StateGraph(CopilotState)

    graph.add_node("agentic_rag", agentic_rag_node)
    graph.add_node("format_response", format_response_node)

    graph.set_entry_point("agentic_rag")

    graph.add_edge("agentic_rag", "format_response")
    graph.add_edge("format_response", END)

    return graph.compile()


# Instance globale utilisée par FastAPI ou Streamlit
copilot = build_copilot_graph()


# ============================================================
# 6. FONCTION D'APPEL SIMPLE POUR FASTAPI / TESTS
# ============================================================

def run_copilot(
    question: str,
    session_id: str = "default_session",
    chat_history: List[Dict[str, Any]] | None = None,
    trace_id: str | None = None,
    response_language: str = "fr",
    request_id: str = "-",
) -> Dict[str, Any]:
    """
    Fonction simple à appeler depuis FastAPI.

    Elle renvoie une réponse structurée :
    - answer
    - sources
    - steps
    - context
    - evaluation
    - trace_id
    - response_language
    """

    clean_response_language = normalize_response_language(response_language)

    state: CopilotState = {
        "question": question,
        "session_id": session_id,
        "chat_history": chat_history or [],
        "trace_id": trace_id,
        "request_id": request_id,
        "response_language": clean_response_language,
    }

    output = copilot.invoke(state)

    return {
        "answer": output.get("final_answer", ""),
        "sources": output.get("sources", []),
        "steps": output.get("steps", []),
        "context": output.get("context", ""),
        "evaluation": output.get("evaluation"),
        "usage": output.get("usage"),
        "trace_id": output.get("trace_id"),
        "response_language": output.get("response_language", clean_response_language),
    }

# ============================================================
# 7. PRET OPERATIONNELLE DU PIPELINE
# ============================================================

_PREPARED: Dict[str, Any] = {"done": False}


def prepare(request_id: str = "boot") -> Dict[str, Any]:
    """Chauffe chaque dependance et mesure son etat reel.

    Un processus FastAPI qui repond n'est pas une preuve que le RAG fonctionne :
    cette fonction verifie la base vectorielle, le modele d'embedding, le
    fournisseur LLM et la validite du modele configure.
    """
    from core import vector_store

    report: Dict[str, Any] = {"orchestrator": ORCHESTRATOR_VERSION}

    with step(request_id, "prepare.vector_store", "qdrant") as info:
        state = vector_store.initialise(request_id)
        probe = vector_store.search("certifications", top_k=1, request_id=request_id)
        report["vector_store"] = {**state, "probe_hit": bool(probe),
                                  "probe_score": probe[0]["score"] if probe else None}
        info["backend"] = state.get("backend")
        info["points"] = state.get("points")

    with step(request_id, "prepare.llm", "anthropic", model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")) as info:
        from agents.orchestrator import ANTHROPIC_MODEL, get_anthropic_client

        try:
            answer = get_anthropic_client().messages.create(
                model=ANTHROPIC_MODEL, max_tokens=4,
                messages=[{"role": "user", "content": "Reply with exactly: READY"}],
            )
            report["llm"] = {"ok": True, "model": ANTHROPIC_MODEL,
                             "reply_chars": len((answer.content[0].text if answer.content else "") or "")}
        except Exception as exc:
            from agents.orchestrator import classify_llm_error

            details = classify_llm_error(exc)
            report["llm"] = {"ok": False, "model": ANTHROPIC_MODEL, **details}
            log().error(f"[{request_id}] validation LLM echouee: {details['meaning']} "
                        f"(status={details['http_status']})")
            raise

    with step(request_id, "prepare.telemetry", "langfuse", required=False) as info:
        report["telemetry"] = _probe_langfuse(request_id)
        info["mode"] = report["telemetry"].get("mode")

    report["checkpoint"] = _probe_redis(request_id)
    report["done"] = True
    _PREPARED.clear()
    _PREPARED.update(report)
    return report


def _probe_langfuse(request_id: str) -> Dict[str, Any]:
    """La telesurveillance est facultative : une panne est journalisee, jamais bloquante."""
    public = os.getenv("LANGFUSE_PUBLIC_KEY")
    secret = os.getenv("LANGFUSE_SECRET_KEY")
    if not (public and secret):
        return {"mode": "desactive", "reason": "LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY absents"}

    try:
        import httpx

        base = os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
        response = httpx.get(f"{base.rstrip('/')}/api/public/health",
                             auth=(public, secret), timeout=6.0)
        return {"mode": "actif", "status": response.status_code}
    except Exception as exc:
        log().warning(f"[{request_id}] Langfuse injoignable ({type(exc).__name__}) — "
                      f"le pipeline continue sans telemetry")
        return {"mode": "degrade", "error": type(exc).__name__}


def _probe_redis(request_id: str) -> Dict[str, Any]:
    if os.getenv("USE_REDIS_CHECKPOINT", "false").strip().lower() not in ("1", "true", "yes", "on"):
        return {"mode": "desactive", "memoire": "chat_history par session"}
    try:
        from agents.orchestrator import get_redis_graph

        return {"mode": "actif" if get_redis_graph(request_id) else "degrade"}
    except Exception as exc:
        return {"mode": "degrade", "error": type(exc).__name__}


def pipeline_status() -> Dict[str, Any]:
    from core import vector_store

    merged = dict(_PREPARED)
    merged["vector_store"] = {**vector_store.status(), **merged.get("vector_store", {})}
    merged["pipeline_ready"] = bool(_PREPARED.get("done"))
    return merged
