"""Orchestrateur RAG multi-agents.

Chemin d'execution reel :

    retrieval (Qdrant embarque) -> routage/grading (LLM) -> [web_search]
        -> generation (LLM) -> evaluation LLM-as-judge (LLM) -> reponse

Le generateur est choisi par `core/llm.py` : Groq gratuit par defaut, Anthropic seulement
si l'operateur le configure. Ce module ne connait ni fournisseur, ni nom de modele, ni
forme de payload — changer de fournisseur ne touche plus le pipeline.

Contraintes de robustesse :

  * le modele d'embedding et le client HTTP sont des singletons de processus ;
  * chaque appel reseau a un delai explicite et un nombre de tentatives borne ;
  * une panne du routeur ou de l'evaluation ne bloque jamais la reponse principale ;
  * aucun contexte documentaire n'est invente quand la recherche ne trouve rien.
"""

import json
import os
import re
import sys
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

from core import llm, vector_store  # noqa: E402
from core.llm import LLMError, classify_llm_error  # noqa: E402  (re-exports : API publique)
from core.telemetry import log, step  # noqa: E402

ORCHESTRATOR_VERSION = "provider-agnostic-v7-groq"

RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "8"))
# Plancher anti-bruit, pas un juge de pertinence : avec bge-small-en-v1.5 les scores
# top-1 se recouvrent (mesure logs/score_bands.json — medianes 0.687 pour les questions
# couvertes par le PDF, 0.577 hors sujet, 0.689 hors document). Le tri qualite est fait
# par le grader LLM de grade_documents_route, pas par une distance.
SIMILARITY_FLOOR = float(os.getenv("SIMILARITY_FLOOR", "0.20"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
ROUTER_MAX_TOKENS = int(os.getenv("ROUTER_MAX_TOKENS", "32"))
JUDGE_MAX_TOKENS = int(os.getenv("JUDGE_MAX_TOKENS", "300"))

# Marqueur partage entre web_search_node et generation_prompts : c'est lui qui distingue
# une reponse appuye sur le PDF d'une reponse appuyee sur un resume web non verifie.
WEB_CONTEXT_MARKER = "[Données web complémentaires, hors base documentaire interne]"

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
# 2. APPEL DU GENERATEUR — delegation totale a core/llm.py
# ============================================================

def call_llm(request_id: str, kind: str, *, system: str = "", prompt: str = "",
             max_tokens: int = MAX_TOKENS, temperature: float = 0.0, optional: bool = False) -> str:
    """Appel du generateur pour une fonction du pipeline.

    `kind` ("router", "generate", "evaluate") choisit le modele via `core.llm` : delais,
    tentatives, secours gratuit et rele de quota y vivent, pas ici. `optional=True` marque
    les appels de second rang, qui se retirent quand le budget de la question est atteint.
    """
    try:
        return llm.complete(request_id, kind, system=system, prompt=prompt,
                            max_tokens=max_tokens, temperature=temperature, optional=optional)
    except LLMError as exc:
        details = classify_llm_error(exc)
        log().error(f"[{request_id}] {kind} echec code={details['code']} kind={details['kind']} "
                    f"http_status={details['http_status']} retryable={details['retryable']} "
                    f"meaning={details['meaning']}")
        raise


def take_usage(request_id: str) -> Dict[str, Any]:
    """Tokens reellement factures pour la question, par le fournisseur reellement utilise."""
    return llm.take_usage(request_id)


def provider_config() -> Dict[str, Any]:
    return {"provider": llm.PROVIDER,
            "generate": llm.role_models("generate"),
            "router": llm.role_models("router"),
            "evaluate": llm.role_models("evaluate"),
            "paid_fallback": llm.ENABLE_PAID_FALLBACK}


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


SOURCE_PAGE = re.compile(r"p\.\s*(\d+)", re.I)


def cited_sources(answer: str, sources: List[str]) -> List[str]:
    """Les citations affichees doivent suivre la reponse, pas la recuperation.

    `retrieve_node` rend une etiquette par passage retenu, jusqu'a RETRIEVAL_TOP_K. Les afficher
    toutes revient a crediter des pages d'un fait qu'aucune affirmation ne reprend — mesure
    evaluation/metrics/answer_audit.json : 3 des 6 pages affichees portaient un fait pertinent.
    Le filtre est nominal quand la reponse ne contient aucune reference de page (reponse web,
    refus, generateur ancien) : supprimer la provenance serait pire que la sur-afficher.
    """
    pages = {int(m.group(1)) for m in SOURCE_PAGE.finditer(answer or "")}
    if not pages:
        return sources
    kept = [s for s in sources if (m := SOURCE_PAGE.search(s)) and int(m.group(1)) in pages]
    if not kept:
        log().warning(f"citations hors contexte reconstitue : reponse {sorted(pages)}, "
                      f"passages retenus "
                      f"{sorted(int(m.group(1)) for s in sources if (m := SOURCE_PAGE.search(s)))}")
        return sources
    return kept


def router_prompt(state: AgentState) -> str:
    """Prompt de grading — construction isolée pour que le benchmark teste le texte reel."""
    return f"""Analyse la question, l'historique conversationnel et le contexte documentaire.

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


def grade_documents_route(state: AgentState) -> Literal["generate", "web_search"]:
    """Le routeur decide si les documents locaux ou l'historique suffisent."""
    request_id = state.get("request_id", "-")

    if not state.get("context"):
        log().info(f"[{request_id}] routeur: aucun contexte documentaire, tentative de recherche web")
        return "web_search"

    prompt = router_prompt(state)

    try:
        decision = call_llm(request_id, "router", prompt=prompt,
                            max_tokens=ROUTER_MAX_TOKENS, optional=True).upper()
    except Exception as exc:
        # Un routeur indisponible ne doit pas empecher d'exploiter les documents deja trouves.
        # Le meme motif ne se reproduira pas necessairement sur la generation : le modele du
        # routeur n'est pas celui du generateur, et un delai plus court le penalise d'abord.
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
    rapport. Mesure evaluation/metrics/grader_decisions.json (phase 0, routeur Claude) :
    12/12 questions pertinentes gardent leur contexte, 11/11 hors sujet ou hors document
    passent ici, donc ce filtre n'a provoque aucun faux refus. Re-emission sur le routeur Groq
    bloquee par le plafond reel du fournisseur (429 « tokens per day », trace
    evaluation/metrics/groq_quota_cut.json) : a rejouer apres la remise a zero glissante.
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

    # L'etiquette doit interdire toute confusion avec une citation du PDF : cette phrase est
    # affichee telle quelle dans le bloc "Sources", et le visiteur n'a aucun moyen de savoir
    # que le texte vient d'ailleurs si elle porte le meme format que les pages locales.
    language = state.get("response_language", "fr")
    caveat = ("non vérifié dans le PDF NovaTech" if language != "en"
              else "not verified against the NovaTech PDF")
    return {
        "context": f"{WEB_CONTEXT_MARKER} :\n{web_context}",
        "sources": [f"Web (DuckDuckGo) — {caveat}"],
        "steps": state.get("steps", []) + ["Web Search Fallback"],
    }


def generation_prompts(state: AgentState) -> tuple:
    """(systeme, question) transmis au generateur, avec la regle de preuve qui change selon
    qu'un contexte documentaire a ete trouve ou non."""
    language = state.get("response_language", "fr")
    context = state.get("context", "")

    if context.startswith(WEB_CONTEXT_MARKER):
        # Le generateur ne doit pas presenter un resume DuckDuckGo comme un fait tire des
        # documents NovaTech : la regle de preuve change, sinon la reponse prend le meme ton
        # affirmatif qu'une citation de page.
        evidence_rule = (
            "Le contexte fourni provient d'une recherche web publique, PAS des documents "
            "NovaTech. Annonce en une phrase que cette information n'a pas été trouvée dans la "
            "base documentaire et qu'elle vient d'une source web non vérifiée. Cite le web "
            "comme source unique, n'attribue AUCUNE page du PDF à ces éléments, et n'ajoute "
            "aucun chiffre que le contexte ne contient pas."
        )
    elif context:
        evidence_rule = (
            "N'utilise QUE le contexte documentaire fourni. Cite précisément les valeurs "
            "(chiffres, durées, pourcentages) telles qu'elles apparaissent dans le document. "
            "Termine chaque affirmation factuelle par sa page d'origine au format (p. N), en "
            "reprenant le numéro de l'en-tête [fichier — p. N] du passage dont tu extrais "
            "l'information ; ne référence aucune page dont tu ne reprends pas un élément. "
            "Quand le document énumère (tableau, liste de certifications, barème), reprend "
            "toutes les lignes de l'énumération, y compris celles marquées « en cours », "
            "« prévu », « planifié » ou « conformité prévue » : le document compte N lignes, la "
            "réponse doit en compter N. N'affirme jamais qu'une liste est exhaustive et "
            "n'écris jamais « aucun autre » : si tu n'es pas certain d'avoir tout repris, dis "
            "plutôt que l'énumération peut être incomplète. "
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
    return system_prompt, user_prompt


def generate_node(state: AgentState) -> Dict[str, Any]:
    request_id = state.get("request_id", "-")
    system_prompt, user_prompt = generation_prompts(state)

    with step(request_id, "generate", llm.PROVIDER, model=llm.role_models("generate")[0]) as info:
        final_answer = call_llm(request_id, "generate", max_tokens=MAX_TOKENS,
                                system=system_prompt, prompt=user_prompt)
        info["answer_chars"] = len(final_answer)

    if not final_answer:
        raise RuntimeError("le générateur a renvoyé une réponse vide")

    return {
        "answer": final_answer,
        "messages": [AIMessage(content=final_answer)],
        "steps": state.get("steps", []) + [f"Génération {llm.PROVIDER}"],
    }


def judge_prompt(state: AgentState) -> str:
    return f"""Tu es un évaluateur qualité pour un système RAG.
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


def evaluate_node(state: AgentState) -> Dict[str, Any]:
    """LLM-as-judge. Une panne ici ne doit jamais faire echouer la reponse."""
    request_id = state.get("request_id", "-")

    try:
        raw = call_llm(request_id, "evaluate", prompt=judge_prompt(state),
                       max_tokens=JUDGE_MAX_TOKENS, optional=True)
        start, end = raw.find("{"), raw.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"pas de JSON dans la sortie de l'evaluateur: {raw[:80]!r}")
        scores = json.loads(raw[start:end + 1])
        normalised = {key: round(max(0.0, min(1.0, float(scores[key]))), 2)
                      for key in ("faithfulness", "relevance", "completeness") if key in scores}
        if not normalised:
            raise ValueError("scores absents du JSON rendu")
    except Exception as exc:
        # L'evaluation est un luxe : un quota epuise ou un juge muet ne doit pas couter au
        # visiteur la reponse deja generee. Le motif exact reste dans les journaux.
        details = classify_llm_error(exc) if isinstance(exc, LLMError) else {}
        log().warning(f"[{request_id}] evaluation indisponible "
                      f"({details.get('code') or type(exc).__name__}) — reponse conservee")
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
        retrieved = [s for s in output.get("sources", []) if s]
        displayed = cited_sources(output.get("answer", ""), retrieved)
        info["sources"] = len(displayed)
        info["sources_retrieved"] = len(retrieved)

    usage = take_usage(request_id)
    if usage:
        log().info(f"[{request_id}] tokens in={usage.get('input_tokens')} "
                   f"out={usage.get('output_tokens')} calls={sorted(usage.get('calls', {}))}")

    return {
        "answer": output.get("answer", ""),
        "sources": displayed,
        "steps": output.get("steps", []),
        "context": output.get("context", ""),
        "evaluation": output.get("evaluation"),
        "language": language,
        "usage": usage,
    }
