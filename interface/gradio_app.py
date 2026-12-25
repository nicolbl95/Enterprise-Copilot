# pyright: reportAttributeAccessIssue=false

import os
import uuid
import base64
from pathlib import Path
from typing import List, Dict, Optional, Any

import gradio as gr
import requests


# ============================================================
# 1. CONFIGURATION API
# ============================================================

API_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
REQUEST_TIMEOUT = float(os.getenv("GRADIO_REQUEST_TIMEOUT", "180"))
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "12"))

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "interface" / "assets" / "NovaTech.pdf"


def build_pdf_download_link() -> str:
    """
    Crée un lien HTML de téléchargement intégré pour le PDF.
    Cette méthode évite les problèmes de chemins Windows avec /file=...
    """

    if not PDF_PATH.exists():
        return "<span style='color:#ff6b6b'>(PDF indisponible)</span>"

    pdf_bytes = PDF_PATH.read_bytes()
    encoded_pdf = base64.b64encode(pdf_bytes).decode("utf-8")

    return (
        f'<a href="data:application/pdf;base64,{encoded_pdf}" '
        f'download="NovaTech.pdf">PDF</a>'
    )


PDF_LINK = build_pdf_download_link()


# ============================================================
# 1.BIS TEXTES FR / EN
# ============================================================

TEXTS = {
    "fr": {
        "title": "# 🤖 NovaTech Copilot",
        "intro": f"""
        <p>
        Ce Copilot IA simule un assistant de connaissance d’entreprise pour
        <strong>NovaTech Industries</strong> ({PDF_LINK}), une entreprise fictive.
        Il interroge une base documentaire interne avec recherche sémantique,
        orchestration multi-agents, réponses sourcées et scoring qualité.
        Posez votre propre question ou testez l’une des questions d’exemple ci-dessous.
        </p>
        """,
        "conversation_label": "Conversation",
        "textbox_label": "Votre question",
        "textbox_placeholder": "Posez votre question...",
        "send_button": "Envoyer",
        "clear_button": "Effacer toute la conversation",
        "examples_title": "### 💡 Questions d’exemple",
        "sources_label": "📁 **Sources :** ",
        "steps_label": "👣 **Parcours des agents :** ",
        "quality_label": "📊 **Qualité** — ",
        "faithfulness": "Fidélité",
        "relevance": "Pertinence",
        "completeness": "Complétude",
        "connection_error": (
            "❌ Le backend interne du copilote n'est pas joignable.\n\n"
            "L'interface a été chargée mais le service de génération ne répond pas. "
            "Réessayez dans quelques instants."
        ),
        "timeout_error": (
            "⏱️ La génération a dépassé le délai attendu. "
            "Réessayez, ou posez une question plus courte."
        ),
        "http_error": "❌ La génération a été interrompue.",
        "generic_error": "❌ Erreur pendant l'appel au service de génération.",
        "unavailable": "⚠️ Évaluation qualité indisponible pour cette réponse.",
        "metrics": "⏱️ {ms} ms",
        "provider_word": "LLM",
        "tokens": " · ≈ {inp}+{out} tokens {provider}",
        "initializing": (
            "⏳ **Initialisation du pipeline** — chargement du modèle d'embedding et de la "
            "base vectorielle. Vous pourrez poser une question dès que le statut passe au vert."
        ),
        "blocked": (
            "🛑 **Démonstration indisponible** — {reason}. La base documentaire reste chargée, "
            "mais aucune réponse ne peut être générée tant que le fournisseur refuse les requêtes. "
            "Ce n'est pas résolvable en réessayant : l'opérateur doit rétablir le compte."
        ),
        "ready": (
            "✅ **Pipeline opérationnel** — {points} passages indexés, générateur `{model}`."
        ),
        "sidebar": """
### 🧠 Architecture

**Ce que démontre cette démo :**

* **RAG d’entreprise** : recherche sémantique dans une base documentaire interne (PDF NovaTech).
* **Qdrant local embarqué** : base vectorielle rechargée depuis l’index versionné et reconstruite automatiquement quand cet index manque, est corrompu ou périmé — sans service externe ni secret.
* **Embeddings BAAI/bge-small-en-v1.5** (384 dims) : modèle chargé une seule fois par processus.
* **Classement hybride** : score cosine fusionné avec un BM25 calculé sur le texte déjà stocké dans l’index (`RETRIEVAL_HYBRID_ALPHA=0,1`), sans service externe ni ré-encodage — rappel hors-jeu mesuré 0,867 → 0,933.
* **Groq — offre gratuite** : génération `openai/gpt-oss-120b`, routage et évaluation `openai/gpt-oss-20b`, avec bascule automatique sur le modèle de secours.
* **Zéro service payant** : aucun abonnement, aucun crédit à recharger ; l’application s’auto-limite sous les quotas gratuits quotidiens du fournisseur.
* **LangGraph** : orchestration multi-agents avec retrieval, grading, génération et évaluation.
* **Recherche web de dernier recours** : quand le routeur juge les passages insuffisants, un résumé public (DuckDuckGo) peut être proposé — sa source est alors marquée « non vérifié dans le PDF NovaTech », jamais présentée comme une page du document.
* **FastAPI + Gradio** : backend REST interne séparé, interface publique sans authentification.
* **Langfuse (optionnel)** : télémétrie isolée, une panne n’interrompt jamais une réponse.
* **LLM-as-judge** : scoring fidélité, pertinence, complétude.

---

### Agents

**Agent 1** : Retrieval vectoriel Qdrant local  
**Agent 2** : Routage / grading LangGraph  
**Agent 3** : Mémoire conversationnelle par session  
**Agent 4** : Évaluation qualité LLM-as-judge  
""",
        "examples": [
            "Quel est le délai de première réponse pour le support Business Critical ?",
            "Quelles certifications NovaTech a-t-elle obtenues, et lesquelles sont en cours ?",
            "Quelle remise obtient-on avec un engagement de 36 mois ?",
            "Quel est le budget formation annuel par collaborateur et combien de jours sont garantis ?",
            "Qu'est-ce que le RPO et le RTO en plan Premium, et que se passe-t-il si le SLA n'est pas atteint ?",
        ],
    },
    "en": {
        "title": "# 🤖 NovaTech Copilot",
        "intro": f"""
        <p>
        This AI Copilot simulates an enterprise knowledge assistant for
        <strong>NovaTech Industries</strong> ({PDF_LINK}), a fictional company.
        It queries an internal knowledge base using semantic search,
        multi-agent orchestration, cited answers, and automated quality scoring.
        Ask your own question or try one of the example questions below.
        </p>
        """,
        "conversation_label": "Conversation",
        "textbox_label": "Your question",
        "textbox_placeholder": "Ask your question...",
        "send_button": "Send",
        "clear_button": "Clear entire conversation",
        "examples_title": "### 💡 Example questions",
        "sources_label": "📁 **Sources:** ",
        "steps_label": "👣 **Agent path:** ",
        "quality_label": "📊 **Quality** — ",
        "faithfulness": "Faithfulness",
        "relevance": "Relevance",
        "completeness": "Completeness",
        "connection_error": (
            "❌ The internal copilot backend cannot be reached.\n\n"
            "The interface loaded, but the generation service is not answering. "
            "Please retry in a moment."
        ),
        "timeout_error": (
            "⏱️ Generation exceeded the expected time. "
            "Please retry, or ask a shorter question."
        ),
        "http_error": "❌ Generation was interrupted.",
        "generic_error": "❌ Error while calling the generation service.",
        "unavailable": "⚠️ Quality evaluation unavailable for this answer.",
        "metrics": "⏱️ {ms} ms",
        "provider_word": "LLM",
        "tokens": " · ≈ {inp}+{out} {provider} tokens",
        "initializing": (
            "⏳ **Pipeline is starting** — loading the embedding model and the vector index. "
            "You can ask a question as soon as the status turns green."
        ),
        "blocked": (
            "🛑 **Demo unavailable** — {reason}. The knowledge base stays loaded, but no answer "
            "can be generated while the provider rejects requests. Retrying will not help: "
            "the operator must restore the account."
        ),
        "ready": (
            "✅ **Pipeline operational** — {points} indexed passages, generator `{model}`."
        ),
        "sidebar": """
### 🧠 Architecture

**What this demo demonstrates:**

- **Enterprise RAG**: semantic search over internal company documentation (NovaTech PDF).
- **Embedded local Qdrant**: vector store loaded from the versioned index and rebuilt automatically when that index is missing, corrupt or out of date — no external service, no secret required.
- **BAAI/bge-small-en-v1.5 embeddings** (384 dims): the model is loaded once per process.
- **Hybrid ranking**: the cosine score is fused with a BM25 computed on the text already stored in the index (`RETRIEVAL_HYBRID_ALPHA=0.1`) — no external service, no re-encoding; measured held-out recall 0.867 → 0.933.
- **Groq, free tier**: generation with `openai/gpt-oss-120b`, routing and evaluation with `openai/gpt-oss-20b`, automatic failover to the backup model.
- **No paid service**: no subscription, no credits to top up — the app self-limits below the provider's free daily quotas.
- **LangGraph**: multi-agent orchestration across retrieval, grading, generation and evaluation.
- **Last-resort web search**: when the router judges the passages insufficient, a public summary (DuckDuckGo) may be offered — its source is labelled "not verified against the NovaTech PDF" and never presented as a document page.
- **FastAPI + Gradio**: separate internal REST backend, public interface with no authentication.
- **Langfuse (optional)**: isolated telemetry — an outage never interrupts an answer.
- **LLM-as-judge**: faithfulness, relevance and completeness scoring.

---

### Agents

**Agent 1**: Local Qdrant vector retrieval  
**Agent 2**: LangGraph routing / grading  
**Agent 3**: Per-session conversational memory  
**Agent 4**: LLM-as-judge quality evaluation  
""",
        "examples": [
            "What is the first response time for Business Critical support?",
            "Which certifications has NovaTech obtained, and which ones are in progress?",
            "What discount is granted for a 36-month commitment?",
            "What is the annual training budget per employee and how many training days are guaranteed?",
            "What are the RPO and RTO in the Premium plan, and what happens if the SLA is not met?",
        ],
    },
}


# ============================================================
# 1.TER STYLE CSS
# ============================================================

CUSTOM_CSS = """
/* ============================================================
   Layout général
   ============================================================ */

* {
    box-sizing: border-box;
}

body,
.gradio-container {
    overflow-x: hidden !important;
}

/* ============================================================
   Boutons langue FR / EN
   ============================================================ */

.language-row {
    display: flex !important;
    justify-content: flex-end !important;
    align-items: center !important;
    gap: 10px !important;
}

.language-button {
    min-width: 48px !important;
    max-width: 60px !important;
    height: 42px !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
}

/* ============================================================
   Chatbot : éviter texte coupé + scroll horizontal
   ============================================================ */

.custom-chatbot {
    width: 100% !important;
    overflow-x: hidden !important;
}

.custom-chatbot,
.custom-chatbot > div,
.custom-chatbot [data-testid],
.custom-chatbot .wrap {
    max-width: 100% !important;
    overflow-x: hidden !important;
}

.custom-chatbot .message,
.custom-chatbot .message-row,
.custom-chatbot .message-wrap,
.custom-chatbot .message-container,
.custom-chatbot .prose,
.custom-chatbot .markdown-body {
    max-width: 100% !important;
    width: 100% !important;
    overflow-x: hidden !important;
}

.custom-chatbot p,
.custom-chatbot li,
.custom-chatbot code,
.custom-chatbot pre {
    max-width: 100% !important;
    overflow-wrap: anywhere !important;
    word-break: break-word !important;
    white-space: normal !important;
}

.custom-chatbot table {
    display: block;
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: auto !important;
}

.custom-chatbot .message,
.custom-chatbot .prose,
.custom-chatbot .markdown-body {
    padding-left: 18px !important;
    padding-right: 18px !important;
}

.custom-chatbot .message {
    border: none !important;
    box-shadow: none !important;
}

/* ============================================================
   Masquer les icônes d'action du chatbot
   Share / Delete / Copy
   ============================================================ */

.custom-chatbot .message-buttons,
.custom-chatbot .message-actions,
.custom-chatbot .copy_code_button,
.custom-chatbot button[aria-label*="Share"],
.custom-chatbot button[aria-label*="share"],
.custom-chatbot button[aria-label*="Delete"],
.custom-chatbot button[aria-label*="delete"],
.custom-chatbot button[aria-label*="Copy"],
.custom-chatbot button[aria-label*="copy"],
.custom-chatbot button[title*="Share"],
.custom-chatbot button[title*="share"],
.custom-chatbot button[title*="Delete"],
.custom-chatbot button[title*="delete"],
.custom-chatbot button[title*="Copy"],
.custom-chatbot button[title*="copy"] {
    display: none !important;
}

.custom-chatbot .icon-button {
    display: none !important;
}

.custom-chatbot .block-label,
.custom-chatbot label {
    visibility: visible !important;
}
"""


# ============================================================
# 2. FONCTIONS API + NORMALISATION HISTORIQUE
# ============================================================

def normalize_message_content(content: Any) -> str:
    """
    Convertit le contenu Gradio en texte simple.

    Gradio peut parfois stocker le contenu sous forme :
    - str
    - list[dict] avec {"text": "...", "type": "text"}
    - dict
    - autre objet
    """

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


def normalize_chat_history(history: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """
    Nettoie l'historique Gradio avant envoi à FastAPI.

    FastAPI doit recevoir uniquement :
    {"role": "...", "content": "..."}
    """

    clean_history: List[Dict[str, str]] = []

    if not history:
        return clean_history

    for msg in history:
        if not isinstance(msg, dict):
            continue

        role = msg.get("role")
        content = normalize_message_content(msg.get("content"))

        if role in ["user", "assistant"] and content.strip():
            clean_history.append(
                {
                    "role": role,
                    "content": content
                }
            )

    return clean_history


def chat_with_copilot(
    message: str,
    history: List[Dict[str, Any]],
    session_id: Optional[str],
    language: str,
):
    """
    Envoie la question à l'API FastAPI /chat,
    puis formate la réponse avec sources, parcours et évaluation.
    """

    lang = language if language in TEXTS else "fr"
    ui = TEXTS[lang]

    if not session_id:
        session_id = str(uuid.uuid4())

    if history is None:
        history = []

    clean_history = normalize_chat_history(history)

    try:
        response = requests.post(
            f"{API_URL}/chat",
            json={
                "question": message,
                "session_id": session_id,
                "chat_history": clean_history,
                "response_language": lang,
            },
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()
        result = response.json()

    except requests.exceptions.ConnectionError:
        return (ui["connection_error"], session_id)

    except requests.exceptions.Timeout:
        return (ui["timeout_error"], session_id)

    except requests.exceptions.HTTPError:
        try:
            detail = response.json().get("detail")
        except Exception:
            detail = None
        # detail est un message utilisateur prepare par l'API, jamais un traceback.
        return (f"{ui['http_error']} — {detail}" if detail else ui["http_error"], session_id)

    except Exception:
        return (ui["generic_error"], session_id)

    answer = result.get("answer", "")

    sources = result.get("sources", [])
    if sources:
        answer += "\n\n---\n" + ui["sources_label"] + ", ".join(sources)
    else:
        answer += "\n\n---\n" + ("📁 **Sources :** aucune (information absente des documents)"
                                 if lang == "fr" else "📁 **Sources:** none (information absent from the documents)")

    steps = result.get("steps", [])
    if steps:
        answer += "\n\n" + ui["steps_label"] + " ➔ ".join(steps)

    evaluation = result.get("evaluation")
    if evaluation:
        faithfulness = evaluation.get("faithfulness", "N/A")
        relevance = evaluation.get("relevance", "N/A")
        completeness = evaluation.get("completeness", "N/A")

        answer += (
            "\n\n"
            + ui["quality_label"]
            + f"{ui['faithfulness']}: {faithfulness} | "
            + f"{ui['relevance']}: {relevance} | "
            + f"{ui['completeness']}: {completeness}"
        )
    else:
        answer += "\n\n" + ui["unavailable"]

    request_id = result.get("request_id")
    timing = result.get("timing_ms")
    if timing:
        footer = ui["metrics"].format(ms=timing)
        usage = result.get("usage") or {}
        if usage.get("input_tokens"):
            footer += ui["tokens"].format(inp=usage["input_tokens"], out=usage["output_tokens"],
                                          provider=usage.get("provider") or ui["provider_word"])
        if request_id:
            footer += f" · id {request_id}"
        answer += f"\n\n<span style='opacity:.55;font-size:.85em'>{footer}</span>"

    return answer, session_id


# ============================================================
# 3. CALLBACKS GRADIO
# ============================================================

_pipeline_ready = False

# L'interface ne devine pas la cause : elle traduit le code renvoye par /ready. Un etat
# « initiaisation en cours » mensonger laisserait les visiteurs cliquer « Envoyer » sans fin.
BLOCKED_REASONS = {
    "fr": {
        "billing": "les crédits payants du fournisseur sont épuisés",
        "auth": "la clé API du fournisseur est invalide ou révoquée",
        "key_missing": "la clé API du fournisseur n'a jamais été configurée dans le conteneur",
        "forbidden": "le fournisseur refuse l'accès à ce modèle",
        "model_missing": "le modèle configuré n'existe pas pour cette clé",
        "quota_day": "le quota gratuit quotidien du fournisseur est épuisé",
        "quota_jour": "le quota gratuit quotidien du fournisseur est épuisé",
        "quota_tokens": "le volume quotidien de tokens du quota gratuit est atteint",
        "network": "le serveur ne parvient pas à joindre le fournisseur",
        "other": "le fournisseur de génération refuse les requêtes",
        # Absent de la cause par défaut : la banniere ne doit citer une heure que quand
        # /ready en porte une annoncee par le fournisseur lui-meme.
        "resumes": " (reprise annoncée vers {time})",
    },
    "en": {
        "billing": "the paid provider credits are exhausted",
        "auth": "the provider API key is invalid or revoked",
        "key_missing": "the provider API key was never configured in this container",
        "forbidden": "the provider refuses access to this model",
        "model_missing": "the configured model does not exist for this key",
        "quota_day": "the provider's free daily quota is exhausted",
        "quota_jour": "the provider's free daily quota is exhausted",
        "quota_tokens": "the free daily token volume has been reached",
        "network": "the server cannot reach the provider",
        "other": "the generation provider is rejecting requests",
        "resumes": " (the provider announces a resumption around {time})",
    },
}


# La cause dicte le geste : « retablir le compte » n'est pas ce qu'on attend quand la variable
# n'a jamais ete installee. Deux bannieres, deux instructions operateur differentes.
BLOCKED_GUIDANCE = {
    "fr": {
        "key_missing": (
            "🛑 **Démonstration indisponible** — {reason}. La base documentaire reste chargée, "
            "mais aucune réponse ne peut être générée sans clé. Le geste est celui de "
            "l'opérateur : ajouter la clé du fournisseur dans les Variables du déploiement, "
            "puis laisser le service redémarrer."
        ),
    },
    "en": {
        "key_missing": (
            "🛑 **Demo unavailable** — {reason}. The knowledge base stays loaded, but no answer "
            "can be generated without a key. This is an operator action: add the provider key to "
            "the deployment Variables and let the service restart."
        ),
    },
}


def status_line(ui, lang: str, ready: bool, payload: Dict[str, Any]) -> str:
    """Bannière d'état : vert si opérationnel, rouge si le fournisseur est hors service,
    sinon « initialisation ». Annoncer une initialisation qui n'aboutira jamais enverrait
    les visiteurs cliquer « Envoyer » dans le vide.

    L'heure de reprise vient de /ready et n'y figure que si le fournisseur l'a annoncée :
    l'interface ne recompte donc jamais une réinitialisation qu'aucune documentation ne garantit.
    """
    if ready:
        roles = payload.get("roles") or {}
        model = payload.get("model") or (roles.get("generate") or ["-"])[0]
        return ui["ready"].format(points=payload.get("points"), model=model)
    kind = payload.get("provider_kind")
    if kind:
        reasons = BLOCKED_REASONS[lang]
        reason = reasons.get(kind, reasons["other"])
        stamp = payload.get("provider_resumes_at")
        if isinstance(stamp, str) and len(stamp) >= 16:
            reason += reasons["resumes"].format(time=stamp[11:16])
        return BLOCKED_GUIDANCE.get(lang, {}).get(kind, ui["blocked"]).format(reason=reason)
    return ui["initializing"]


def probe_ready():
    """Interroge /ready (jamais /health) : un processus vivant ne prouve pas un pipeline utilisable.

    Le corps est lu meme sur 503 : c'est exactement le statut qui porte la cause
    (provider_kind) et donc le message a afficher au visiteur.
    """
    global _pipeline_ready
    try:
        response = requests.get(f"{API_URL}/ready", timeout=4)
        try:
            payload = response.json()
        except ValueError:
            payload = {}
    except requests.RequestException:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    _pipeline_ready = bool(payload.get("pipeline_ready")) and payload.get("points", 0) > 0
    return _pipeline_ready, payload


def check_readiness(language: str):
    """Verrouille l'envoi de question tant que le pipeline n'est pas operationnel."""
    lang = language if language in TEXTS else "fr"
    ui = TEXTS[lang]
    ready, payload = probe_ready()
    status = status_line(ui, lang, ready, payload)
    waiting = "🛑 " if payload.get("provider_kind") else "⏳ ..."
    return (
        status,
        gr.update(interactive=ready,
                  placeholder=ui["textbox_placeholder"] if ready else waiting),
        gr.update(interactive=ready),
        *[gr.update(interactive=ready) for _ in range(len(ui["examples"]))],
    )


def respond(message, history, session_id, language):
    """
    Callback appelé quand l'utilisateur envoie un message.
    Compatible avec le format messages de Gradio récent.
    """

    if not message or not message.strip():
        return "", history, session_id

    if history is None:
        history = []

    lang = language if language in TEXTS else "fr"
    ready, payload = probe_ready()
    if not ready:
        return "", history + [{"role": "user", "content": message},
                              {"role": "assistant", "content": status_line(TEXTS[lang], lang, False, payload)}], session_id

    answer, new_session_id = chat_with_copilot(
        message=message,
        history=history,
        session_id=session_id,
        language=language,
    )

    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})

    if len(history) > MAX_HISTORY_MESSAGES:
        del history[0: len(history) - MAX_HISTORY_MESSAGES]

    return "", history, new_session_id


def clear_conversation():
    """
    Réinitialise l'historique Gradio et la session.
    """

    return [], None


def select_language(language: str):
    """
    Change la langue de l'interface.
    On vide aussi la conversation pour éviter un mélange FR / EN.
    """

    lang = language if language in TEXTS else "fr"
    ui = TEXTS[lang]

    if lang == "fr":
        fr_variant = "primary"
        en_variant = "secondary"
    else:
        fr_variant = "secondary"
        en_variant = "primary"

    # La banniere d'etat ne se traduit que si on la recalcule ici : son autre source est le
    # timer de readiness, que Gradio suspend des que l'onglet passe en arriere-plan. Un
    # visiteur qui bascule en EN avec un fournisseur hors service resterait donc affiche en
    # francais jusqu'au retour de l'onglet. Le verrou d'envoi suit la meme sonde, sinon un
    # voyant « operationnel » pourrait voisiner avec une zone de saisie restee bloquee.
    ready, payload = probe_ready()
    waiting = "🛑 " if payload.get("provider_kind") else "⏳ ..."
    placeholder = ui["textbox_placeholder"] if ready else waiting

    return (
        lang,
        ui["title"],
        ui["intro"],
        gr.update(label=ui["conversation_label"]),
        gr.update(label=ui["textbox_label"], placeholder=placeholder, value="", interactive=ready),
        gr.update(value=ui["send_button"], interactive=ready),
        gr.update(value=ui["clear_button"]),
        ui["examples_title"],
        *[gr.update(value=q, interactive=ready) for q in ui["examples"]],
        ui["sidebar"],
        status_line(ui, lang, ready, payload),
        gr.update(variant=fr_variant),
        gr.update(variant=en_variant),
        [],
        None,
    )


# ============================================================
# 4. INTERFACE GRADIO
# ============================================================

with gr.Blocks(
    title="NovaTech Copilot",
) as demo:

    language_state = gr.State(value="fr")
    session_state = gr.State(value=None)

    with gr.Row():
        with gr.Column(scale=5):
            title_md = gr.Markdown(TEXTS["fr"]["title"])

        with gr.Column(scale=1, elem_classes=["language-row"]):
            with gr.Row():
                fr_btn = gr.Button(
                    "FR",
                    variant="primary",
                    elem_classes=["language-button"],
                )
                en_btn = gr.Button(
                    "EN",
                    variant="secondary",
                    elem_classes=["language-button"],
                )

    intro_html = gr.HTML(TEXTS["fr"]["intro"])
    status_md = gr.Markdown(TEXTS["fr"]["initializing"])

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                height=250,
                label=TEXTS["fr"]["conversation_label"],
                elem_classes=["custom-chatbot"]
            )

            msg = gr.Textbox(
                placeholder=TEXTS["fr"]["textbox_placeholder"],
                label=TEXTS["fr"]["textbox_label"]
            )

            gr.Markdown("")

            with gr.Row():
                submit_btn = gr.Button(TEXTS["fr"]["send_button"], variant="primary")
                clear_btn = gr.Button(TEXTS["fr"]["clear_button"])

            examples_title_md = gr.Markdown(TEXTS["fr"]["examples_title"])

            example_buttons = []
            for question in TEXTS["fr"]["examples"]:
                btn = gr.Button(
                    question,
                    variant="secondary"
                )
                example_buttons.append(btn)

        with gr.Column(scale=1):
            sidebar_md = gr.Markdown(TEXTS["fr"]["sidebar"])

    submit_btn.click(
        respond,
        inputs=[msg, chatbot, session_state, language_state],
        outputs=[msg, chatbot, session_state],
    )

    msg.submit(
        respond,
        inputs=[msg, chatbot, session_state, language_state],
        outputs=[msg, chatbot, session_state],
    )

    clear_btn.click(
        clear_conversation,
        outputs=[chatbot, session_state],
    )

    for index, btn in enumerate(example_buttons):
        btn.click(
            fn=lambda lang, i=index: TEXTS[lang if lang in TEXTS else "fr"]["examples"][i],
            inputs=[language_state],
            outputs=msg,
        )

    language_outputs = [
        language_state,
        title_md,
        intro_html,
        chatbot,
        msg,
        submit_btn,
        clear_btn,
        examples_title_md,
        *example_buttons,
        sidebar_md,
        status_md,
        fr_btn,
        en_btn,
        chatbot,
        session_state,
    ]

    fr_btn.click(
        fn=lambda: select_language("fr"),
        inputs=[],
        outputs=language_outputs,
    )

    en_btn.click(
        fn=lambda: select_language("en"),
        inputs=[],
        outputs=language_outputs,
    )

    readiness_outputs = [status_md, msg, submit_btn, *example_buttons]
    readiness_timer = gr.Timer(float(os.getenv("READINESS_POLL_SECONDS", "4")))
    demo.load(fn=check_readiness, inputs=[language_state], outputs=readiness_outputs)
    readiness_timer.tick(fn=check_readiness, inputs=[language_state], outputs=readiness_outputs)


# ============================================================
# 5. LANCEMENT LOCAL
# ============================================================

if __name__ == "__main__":
    demo.launch(server_port=7860)