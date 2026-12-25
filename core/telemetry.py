"""Instrumentation structuree du pipeline RAG.

Journalise : etape du pipeline, service externe sollicite, duree, type d'exception,
chaine complete des exceptions, statut HTTP eventuel, identifiant de requete.

Les valeurs de secrets ne sont jamais journalisees : seules les longueurs et les
4 derniers caracteres sont visibles, et uniquement pour les champs explicitement
marques comme sensibles.
"""

import logging
import os
import re
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

LOGGER_NAME = "copilot"

SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTHORIZATION", "COOKIE")

# Marqueurs de module proprietaires d'un fournisseur de generation. `httpx` est volontairement
# absent : la telesurveillance et la recherche web l'utilisent aussi, et lire une de leurs
# pannes comme une panne du generateur fausserait le diagnostic de readiness.
PROVIDER_MODULE_MARKERS = ("core.llm", "anthropic", "groq", "openai")

_HTTP_STATUS_ATTRS = ("status_code", "status", "code")

# Identifiants que le fournisseur lui-meme ecrit dans ses messages d'erreur. Un 429 Groq gratuit
# enonce `in organization org_01kv…` : cette chaine remonte dans `describe_exception`, donc dans
# les journaux du Space — or ceux-ci sont lisibles via l'API de logs. Masquee a la source, elle
# ne peut plus finir dans un artefact versionne ni dans une capture de diagnostic.
_SECRET_PATTERNS = (
    (re.compile(r"org_[A-Za-z0-9]{8,}"), "org_redige"),
    (re.compile(r"gsk_[A-Za-z0-9_\-]{8,}"), "groq_key_redigee"),
    (re.compile(r"sk-ant-[A-Za-z0-9_\-]{8,}"), "anthropic_key_redigee"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}"), "cle_redigee"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}"), "Bearer token_redige"),
    (re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}"), "jwt_redige"),
)


def redact(value: Any) -> Any:
    """Remplace toute empreinte de secret ou d'identifiant de compte croisee dans une chaine."""
    if not isinstance(value, str):
        return value
    for pattern, token in _SECRET_PATTERNS:
        value = pattern.sub(token, value)
    return value


class _RedactingFilter(logging.Filter):
    """Filet de securite : aucune ligne ne sort du logger sans passer par `redact`."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.msg)
        if isinstance(record.args, dict):
            record.args = {k: redact(v) for k, v in record.args.items()}
        elif record.args:
            record.args = tuple(redact(a) for a in record.args)
        return True


def configure_logging() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s"))
    handler.addFilter(_RedactingFilter())
    logger.addHandler(handler)
    logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    logger.propagate = False
    return logger


def format_line(message: object, *args: Any) -> str:
    """Ce que le handler ecrirait, exactement — pour qu'un gate puisse prouver le masque."""
    record = logging.LogRecord(LOGGER_NAME, logging.INFO, __file__, 1, message, args, None)
    _RedactingFilter().filter(record)
    return record.getMessage()


def log() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    # Configuration paresseuse : sans ce garde-fou, un processus qui importe `core.telemetry`
    # sans appeler `configure_logging()` (c'etait le cas du backend uvicorn) ne voyait passer que
    # WARNING et plus, via le handler de dernier recours — les traces `step_start`, l'heure de
    # demarrage du pipeline et les lignes `chat session=` disparaissaient des logs du conteneur.
    if not logger.handlers:
        return configure_logging()
    return logger


def exception_chain(exc: BaseException) -> list:
    """L'exception et toutes ses causes, du wrapping le plus externe au maillon d'origine."""
    links, current, seen = [], exc, set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        links.append(current)
        current = current.__cause__ or current.__context__
    return links


def is_provider_module(module: str) -> bool:
    return any(marker in (module or "") for marker in PROVIDER_MODULE_MARKERS)


def describe_exception(exc: BaseException) -> Dict[str, Any]:
    """Type, message, statut HTTP et chaine complete, sans jamais exposer un secret.

    Quand un maillon vient du fournisseur de generation, c'est lui qui decrit la panne : le
    graphe enveloppe parfois l'erreur dans un `RuntimeError`, et un quota epuise ou une cle
    revoquee cache derriere ce wrapping se traduirait par un « erreur interne » 500 mensonger.
    """
    links = exception_chain(exc)
    provider = next((l for l in links if is_provider_module(type(l).__module__ or "")), None)
    source = provider if provider is not None else exc
    status = None
    for link in links:
        status = http_status_of(link)
        if status is not None:
            break
    return {
        "error_type": type(source).__name__,
        "error": redact(str(source)[:400]),
        "exception_chain": redact(" <- ".join(f"{type(l).__name__}: {l}" for l in links)),
        "http_status": status,
        "provider_error": provider is not None,
        "chain_modules": [type(l).__module__ or "" for l in links],
    }


def http_status_of(exc: BaseException) -> Optional[int]:
    for attr in _HTTP_STATUS_ATTRS:
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status if isinstance(status, int) else None


def secret_shape(value: Optional[str]) -> str:
    """Resume non reversible : la longueur seule.

    Les quatre derniers caracteres d'une cle sont encore une piece de secret, et ce resume finit
    dans les journaux du Space, donc publics via l'API de logs : la longueur suffit a prouver
    qu'une variable est presente et correctement configuree.
    """
    if not value:
        return "<absent>"
    return f"<present, {len(value)} caracteres>"


def field(name: str, value: Any) -> str:
    """Formate un champ, en masquant tout ce qui ressemble a un secret."""
    if isinstance(value, str) and any(marker in name.upper() for marker in SECRET_MARKERS):
        return secret_shape(value)
    return str(value)


@contextmanager
def step(request_id: str, step_name: str, service: str = "internal", **extra: Any) -> Iterator[Dict[str, Any]]:
    """Contexte de mesure d'une etape du pipeline.

    L'appelant peut enrichir `result` (ex. statut HTTP d'un service distant).
    Les exceptions sont journalisees puis relancees telles quelles.
    """
    started = time.perf_counter()
    result: Dict[str, Any] = {}
    log().info(f"[{request_id}] step_start step={step_name} service={service} "
               + " ".join(f"{k}={field(k, v)}" for k, v in extra.items()))
    try:
        yield result
    except BaseException as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        info = describe_exception(exc)
        status = result.get("http_status") or http_status_of(exc)
        log().error(
            f"[{request_id}] step_fail step={step_name} service={service} duration_ms={elapsed_ms} "
            f"http_status={status if status is not None else '-'} error_type={info['error_type']} "
            f"error={info['error'][:180]} chain={info['exception_chain'][:300]}"
        )
        raise
    else:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        log().info(f"[{request_id}] step_ok step={step_name} service={service} duration_ms={elapsed_ms} "
                   + " ".join(f"{k}={field(k, v)}" for k, v in result.items()))
