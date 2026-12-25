"""Abstraction du fournisseur LLM : Groq gratuit par defaut, Anthropic facultatif.

Un seul point de contact avec un generateur de texte. Le pipeline (routeur, generateur,
evaluateur) ignore le fournisseur : il demande un role, pas un modele.

Decisions de conception, toutes mesurees avant ecriture :

  * transport `httpx` et non le SDK `groq` : le paquet n'est pas installe dans le
    conteneur, l'API est OpenAI-compatible, et un seul chemin HTTP pour deux fournisseurs
    rend la classification d'erreur identique des deux cotes ;
  * `reasoning_effort="low"` + plafond de tokens releve : gpt-oss compte ses tokens de
    raisonnement dans la reponse, donc un `max_tokens` herite de Claude renvoie une
    reponse vide (`finish_reason="length"`, 0 caractere) ;
  * aucun appel sortant pour la readiness : `GET /models` ne consomme pas de quota, une
    validation par generation si.

Aucun secret n'est lisible ici : la cle vient de l'environnement, n'est jamais journalisee
et ne quitte jamais le conteneur.
"""

import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

from core.telemetry import describe_exception, log, step  # noqa: E402

PROVIDER = (os.getenv("LLM_PROVIDER", "groq") or "groq").strip().lower()

GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
ANTHROPIC_BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1").rstrip("/")
ANTHROPIC_VERSION = os.getenv("ANTHROPIC_VERSION", "2023-06-01")

# Identifiants verifie sur le compte gratuit (GET /models) le 2026-12-25.
GROQ_GENERATION_MODEL = os.getenv("GROQ_GENERATION_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
GROQ_ROUTER_MODEL = os.getenv("GROQ_ROUTER_MODEL", "") or GROQ_FALLBACK_MODEL
GROQ_JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", "") or GROQ_FALLBACK_MODEL
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

# gpt-oss reserve des tokens au raisonnement avant d'ecrire : en dessous de ce plancher,
# la reponse revient vide. Le pipeline remonte le plafond d'un cran au lieu d'abandonner.
MIN_COMPLETION_TOKENS = int(os.getenv("MIN_COMPLETION_TOKENS", "128"))

LLM_CONNECT_TIMEOUT = float(os.getenv("LLM_CONNECT_TIMEOUT", "10"))
LLM_READ_TIMEOUT = float(os.getenv("LLM_READ_TIMEOUT", "90"))
LLM_MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "2"))
LLM_RETRY_WAIT_MAX = float(os.getenv("LLM_RETRY_WAIT_MAX", "15"))

# Auto-limitation : le compte gratuit documente 100 requetes et 200 000 tokens par jour et
# par modele. Rester sous ce plafond cote applicatif evite de transformer une question
# legitime en erreur 429 fournisseur, et reserve la generation plutot que l'evaluation.
DAILY_REQUEST_LIMIT = int(os.getenv("LLM_DAILY_REQUEST_LIMIT", "92"))
DAILY_TOKEN_LIMIT = int(os.getenv("LLM_DAILY_TOKEN_LIMIT", "180000"))
MIN_REQUESTS_RESERVE = int(os.getenv("LLM_MIN_REQUESTS_RESERVE", "3"))
MAX_TOKENS_PER_QUESTION = int(os.getenv("MAX_TOKENS_PER_QUESTION", "9000"))
MAX_CALLS_PER_QUESTION = int(os.getenv("MAX_CALLS_PER_QUESTION", "5"))

TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
MODEL_GONE_MARKERS = ("model is not available", "model_not_found", "is not a valid model",
                      "does not exist", "unsupported model")
DAY_QUOTA_MARKERS = ("today's request limit", "today's requests limit", "daily", "per day",
                     "requests_day", "hourly limit")
BILLING_MARKERS = ("credit balance is too low", "purchase credits", "insufficient credits",
                   "billing", "exceeded your current quota")

# UA explicite : Cloudflare repond 403 (« error code: 1010 ») au UA Python par defaut.
USER_AGENT = "EnterpriseCopilot/2.0 (+https://huggingface.co/spaces/nicolbl95/enterprise-knowledge-copilot)"


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


ENABLE_PAID_FALLBACK = _env_flag("ENABLE_PAID_FALLBACK", False)


class LLMError(RuntimeError):
    """Echec du generateur, deja qualifie : le pipeline n'a plus a deviner un statut HTTP."""

    def __init__(self, message: str, *, status: Optional[int] = None, code: str = "unknown",
                 kind: str = "unknown", retryable: bool = False, meaning: str = "",
                 model: Optional[str] = None, provider: Optional[str] = None,
                 retry_after: Optional[float] = None, chain: str = "") -> None:
        super().__init__(message)
        self.status_code = status
        self.code = code
        self.kind = kind
        self.retryable = retryable
        self.meaning = meaning or message[:200]
        self.model = model
        self.provider = provider or PROVIDER
        self.retry_after = retry_after
        self.chain = chain


# ============================================================
# 1. PLANNING DES MODELES
# ============================================================

def role_models(kind: str) -> List[str]:
    """Modeles acceptables pour une fonction du pipeline, du prefere au dernier recours.

    L'evaluation et le routage sont volontairement deplaces vers le modele leger : ils ne
    consomment plus le quota journalier du modele de generation. La chaine n'impose pas que
    les quotas soient independants — chaque candidat est verifie dans le rele local avant
    appel, donc un second modele epuise n'est pas essaye deux fois.
    """
    if PROVIDER == "anthropic":
        return [ANTHROPIC_MODEL]
    primary = {"generate": GROQ_GENERATION_MODEL, "router": GROQ_ROUTER_MODEL,
               "evaluate": GROQ_JUDGE_MODEL}.get(kind, GROQ_GENERATION_MODEL)
    chain = [primary, GROQ_FALLBACK_MODEL, GROQ_GENERATION_MODEL]
    seen: List[str] = []
    for model in chain:
        if model and model not in seen:
            seen.append(model)
    if ENABLE_PAID_FALLBACK:
        seen.append(ANTHROPIC_MODEL)
    return seen


def api_key_for(provider: str) -> str:
    key = os.getenv("GROQ_API_KEY" if provider == "groq" else "ANTHROPIC_API_KEY", "")
    if not key:
        raise LLMError(f"{provider.upper()}_API_KEY absente de l'environnement du conteneur",
                       status=None, code="auth", kind="permanent",
                       meaning=f"cle {provider} absente du conteneur", provider=provider)
    return key


def endpoint(provider: str, model: str) -> Dict[str, Any]:
    if provider == "groq":
        return {"url": f"{GROQ_BASE_URL}/chat/completions",
                "headers": {"authorization": f"Bearer {api_key_for(provider)}",
                            "content-type": "application/json", "user-agent": USER_AGENT}}
    return {"url": f"{ANTHROPIC_BASE_URL}/messages",
            "headers": {"x-api-key": api_key_for(provider),
                        "anthropic-version": ANTHROPIC_VERSION,
                        "content-type": "application/json", "user-agent": USER_AGENT}}


def provider_root(provider: str) -> Dict[str, Any]:
    if provider == "groq":
        return {"url": f"{GROQ_BASE_URL}/models", "headers": {
            "authorization": f"Bearer {api_key_for(provider)}", "user-agent": USER_AGENT}}
    return {"url": f"{ANTHROPIC_BASE_URL}/models", "headers": {
        "x-api-key": api_key_for(provider), "anthropic-version": ANTHROPIC_VERSION,
        "user-agent": USER_AGENT}}


# ============================================================
# 2. RELE DES CONSOMMATIONS
# ============================================================

class _Ledger:
    """Compteurs locaux : par jour et par modele, plus par question.

    Le rele est en memoire processus. Sur un Space gratuit le conteneur est ephemeraire :
    apres un redemarrage, le compteur repart de zero alors que le quota Groq, lui, ne
    s'est pas reinitialise. C'est le 429 du fournisseur qui reprend alors la main, pas
    ce rele — la distinction est consignee dans le rapport de cloture.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._day = _today()
        self._models: Dict[str, Dict[str, Any]] = {}
        self._requests: Dict[str, Dict[str, Any]] = {}
        self.blocked_until: float = 0.0
        self.block_reason: Optional[str] = None

    def day(self) -> str:
        if _today() != self._day:
            with self._lock:
                self._day = _today()
                self._models.clear()
        return self._day

    def model(self, model: str) -> Dict[str, Any]:
        entry = self._models.setdefault(model, {"requests": 0, "tokens": 0, "errors": 0,
                                                "reset_at": None})
        return entry

    def try_reserve(self, model: str) -> Optional[str]:
        """Reserve un droit d'appel, ou explique pourquoi l'appel est impossible."""
        self.day()
        with self._lock:
            if self.blocked_until > time.time():
                return "quota_jour"
            entry = self.model(model)
            if entry["requests"] >= DAILY_REQUEST_LIMIT:
                return "quota_jour"
            if entry["tokens"] >= DAILY_TOKEN_LIMIT:
                return "quota_tokens"
            if entry["requests"] >= DAILY_REQUEST_LIMIT - MIN_REQUESTS_RESERVE:
                return "reserve_epuisee"
            entry["requests"] += 1
            return None

    def note_error(self, model: str) -> None:
        with self._lock:
            self.model(model)["errors"] += 1

    def refund(self, model: str) -> None:
        """Annule la reservation d'un appel qui n'a jamais atteint le fournisseur.

        Une coupure reseau n'est pas comptee par Groq : la conserver ferait baisser le
        plafond local sous le plafond reel et finirait par refuser des questions alors
        qu'il reste du quota disponible.
        """
        with self._lock:
            entry = self.model(model)
            entry["requests"] = max(0, entry["requests"] - 1)

    def note_usage(self, model: str, tokens: int, reset_in: Optional[float]) -> None:
        with self._lock:
            entry = self.model(model)
            entry["tokens"] += max(0, tokens)
            if reset_in:
                entry["reset_at"] = time.time() + reset_in

    def clear_block_if_recovered(self) -> None:
        """Un appel reussi prouve que le blocage precedent est leve (quota remis, reseau revenu)."""
        with self._lock:
            if self.block_reason and self.blocked_until <= time.time():
                self.block_reason = None

    def block_day(self, reset_in: float) -> None:
        with self._lock:
            self.blocked_until = max(self.blocked_until, time.time() + reset_in)
            self.block_reason = "quota_jour"

    def begin_request(self, request_id: str) -> Dict[str, Any]:
        with self._lock:
            return self._requests.setdefault(request_id, {"calls": {}, "tokens": 0})

    def note_call(self, request_id: str, kind: str, usage: Dict[str, int]) -> None:
        with self._lock:
            entry = self._requests.setdefault(request_id, {"calls": {}, "tokens": 0})
            entry["calls"][kind] = usage
            entry["tokens"] = sum(c.get("total", 0) for c in entry["calls"].values())
            if len(self._requests) > 64:
                for stale in list(self._requests)[:-32]:
                    if stale != request_id:
                        self._requests.pop(stale, None)

    def request(self, request_id: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self._requests.get(request_id, {"calls": {}, "tokens": 0}))

    def snapshot(self) -> Dict[str, Any]:
        self.day()
        with self._lock:
            return {
                "provider": PROVIDER,
                "day_utc": self._day,
                "models": {m: dict(v) for m, v in self._models.items()},
                "daily_request_limit": DAILY_REQUEST_LIMIT,
                "daily_token_limit": DAILY_TOKEN_LIMIT,
                "blocked_until": round(self.blocked_until, 1) if self.blocked_until > time.time() else None,
                "block_reason": self.block_reason if self.blocked_until > time.time() else None,
            }

    def clear_block(self) -> None:
        with self._lock:
            self.blocked_until = 0.0
            self.block_reason = None


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


_ledger = _Ledger()


def take_usage(request_id: str) -> Dict[str, Any]:
    """Consommation reellement factures par la question, puis oubli du compteur."""
    entry = _ledger.request(request_id)
    calls = entry.get("calls", {})
    with _ledger._lock:
        _ledger._requests.pop(request_id, None)
    if not calls:
        return {}
    return {
        "provider": PROVIDER,
        "calls": calls,
        "input_tokens": sum(c.get("input", 0) for c in calls.values()),
        "output_tokens": sum(c.get("output", 0) for c in calls.values()),
        "reasoning_tokens": sum(c.get("reasoning", 0) for c in calls.values()),
        "total_tokens": entry.get("tokens", 0),
        "models": {k: v.get("model") for k, v in calls.items()},
    }


def quota_snapshot() -> Dict[str, Any]:
    return _ledger.snapshot()


# ============================================================
# 3. TRANSPORT
# ============================================================

_client: Optional[httpx.Client] = None
_client_lock = threading.Lock()


def get_client() -> httpx.Client:
    global _client
    with _client_lock:
        if _client is None:
            _client = httpx.Client(
                timeout=httpx.Timeout(LLM_READ_TIMEOUT, connect=LLM_CONNECT_TIMEOUT),
                limits=httpx.Limits(max_connections=8, max_keepalive_connections=4),
            )
        return _client


def _json_error(payload: Any) -> str:
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            return " ".join(str(x) for x in (err.get("type"), err.get("code"), err.get("message")) if x)
        if isinstance(err, str):
            return err
        return str(payload)[:300]
    return str(payload)[:300]


def _retry_after(headers: httpx.Headers) -> Optional[float]:
    raw = headers.get("retry-after") or headers.get("x-ratelimit-reset-requests")
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        return None


def _reset_day(headers: httpx.Headers) -> Optional[float]:
    raw = headers.get("x-ratelimit-reset-requests-day") or headers.get("x-ratelimit-reset-tokens-day")
    try:
        return max(1.0, float(raw)) if raw else None
    except ValueError:
        return None


def classify_response(response: httpx.Response, model: str, provider: str) -> LLMError:
    """Traduit une reponse HTTP d'echec en verdict exploitable par l'API publique."""
    status = response.status_code
    body = response.text or ""
    try:
        detail = _json_error(response.json())
    except Exception:
        detail = re.sub(r"\s+", " ", body)[:220]
    low = detail.lower()
    text = f"{provider} {kind_label(status)} : {detail}"[:300]

    if status == 401:
        return LLMError(text, status=status, code="auth", kind="permanent",
                        meaning=f"cle {provider} invalide ou revoquee", model=model, provider=provider)
    if status == 403:
        if "1010" in body or "cloudflare" in low:
            return LLMError(text, status=status, code="blocked", kind="transient", retryable=True,
                            meaning="acces au fournisseur bloque par un proxy reseau", model=model,
                            provider=provider)
        return LLMError(text, status=status, code="forbidden", kind="permanent",
                        meaning=f"acces refuse au modele {model}", model=model, provider=provider)
    if status == 404 or any(m in low for m in MODEL_GONE_MARKERS):
        return LLMError(text, status=status, code="model_missing", kind="permanent",
                        meaning=f"modele {model} indisponible chez le fournisseur", model=model,
                        provider=provider)
    if status == 402 or any(m in low for m in BILLING_MARKERS):
        return LLMError(text, status=status, code="billing", kind="permanent",
                        meaning="credits payants du fournisseur epuises", model=model,
                        provider=provider)
    if status == 429:
        day = any(m in low for m in DAY_QUOTA_MARKERS)
        return LLMError(text, status=status, code="quota_day" if day else "rate_limit",
                        kind="permanent" if day else "transient", retryable=not day,
                        meaning=("quota journalier gratuit atteint : le compteur se "
                                 "reinitialise a minuit UTC" if day else
                                 "debit limite : trop de requetes simultannees"),
                        model=model, provider=provider, retry_after=_retry_after(response.headers))
    if status in TRANSIENT_STATUS:
        return LLMError(text, status=status, code="upstream", kind="transient", retryable=True,
                        meaning=f"fournisseur momentanement indisponible (HTTP {status})",
                        model=model, provider=provider, retry_after=_retry_after(response.headers))
    return LLMError(text, status=status, code="unknown", kind="unknown",
                    meaning="erreur inattendue du fournisseur", model=model, provider=provider)


def kind_label(status: int) -> str:
    return {401: "authentification", 403: "acces", 404: "modele", 429: "quota",
            402: "facturation"}.get(status, "erreur")


def classify_transport(exc: BaseException, model: str, provider: str) -> LLMError:
    info = describe_exception(exc)
    network = info["error_type"] in ("ConnectError", "ConnectTimeout", "ReadTimeout",
                                     "PoolTimeout", "RemoteProtocolError", "APIConnectionError",
                                     "APITimeoutError")
    if network:
        return LLMError(f"reseau vers le fournisseur {provider} coupe : {info['error']}"[:300],
                        code="network", kind="transient", retryable=True,
                        meaning=f"reseau vers le fournisseur {provider} coupe",
                        model=model, provider=provider, chain=info["exception_chain"])
    return LLMError(f"echec du fournisseur {provider} : {info['error']}"[:300],
                    status=info.get("http_status"), code="unknown", kind="unknown",
                    meaning="erreur inattendue du fournisseur", model=model, provider=provider,
                    chain=info["exception_chain"])


# ============================================================
# 4. CONSTRUCTION DE LA REQUETE / LECTURE DE LA REPONSE
# ============================================================

def _payload(provider: str, model: str, system: str, prompt: str, max_tokens: int,
             temperature: float) -> Dict[str, Any]:
    messages = []
    if provider == "groq":
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: Dict[str, Any] = {"model": model, "messages": messages,
                                "max_completion_tokens": max_tokens,
                                "temperature": temperature}
        if "gpt-oss" in model and GROQ_REASONING_EFFORT in ("low", "medium", "high"):
            body["reasoning_effort"] = GROQ_REASONING_EFFORT
        return body
    return {"model": model, "max_tokens": max_tokens, "temperature": temperature,
            "system": system, "messages": [{"role": "user", "content": prompt}]}


def _read(provider: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if provider == "groq":
        choices = payload.get("choices") or [{}]
        message = choices[0].get("message") or {}
        usage = payload.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return {"text": str(message.get("content") or "").strip(),
                "finish": choices[0].get("finish_reason"),
                "input": int(usage.get("prompt_tokens") or 0),
                "output": int(usage.get("completion_tokens") or 0),
                "reasoning": int(details.get("reasoning_tokens") or 0)}
    blocks = payload.get("content") or []
    texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
    usage = payload.get("usage") or {}
    return {"text": "\n".join(texts).strip(), "finish": payload.get("stop_reason"),
            "input": int(usage.get("input_tokens") or 0),
            "output": int(usage.get("output_tokens") or 0), "reasoning": 0}


# ============================================================
# 5. APPEL UNIFIE
# ============================================================

def complete(request_id: str, kind: str, *, system: str = "", prompt: str = "",
             max_tokens: int = 1024, temperature: float = 0.0, optional: bool = False,
             history: Optional[Sequence[Dict[str, str]]] = None) -> str:
    """Genere un texte pour une fonction du pipeline, en choisissant fournisseur et modele.

    `optional=True` marque les appels de second rang (routeur, evaluateur) : si le budget
    de la question est atteint, ils se retirent au lieu de faire echouer la reponse.
    """
    if not prompt.strip():
        raise LLMError("prompt vide transmis au generateur", code="unknown", kind="unknown",
                       meaning="prompt vide", provider=PROVIDER)

    entry = _ledger.begin_request(request_id)
    spent = entry.get("tokens", 0)
    calls = len(entry.get("calls", {}))
    if calls >= MAX_CALLS_PER_QUESTION or (optional and spent >= MAX_TOKENS_PER_QUESTION):
        raise LLMError(f"budget de la question atteint ({calls} appels, {spent} tokens)",
                       code="budget", kind="quota_request",
                       meaning="budget de tokens ou d'appels par question atteint", provider=PROVIDER)
    if spent >= MAX_TOKENS_PER_QUESTION and not optional:
        raise LLMError(f"budget de tokens de la question atteint ({spent})",
                       code="budget", kind="quota_request",
                       meaning="budget de tokens par question atteint", provider=PROVIDER)

    tried: List[str] = []
    last: Optional[LLMError] = None
    for model in role_models(kind):
        provider = "anthropic" if model.startswith("claude") else "groq"
        blocked = _ledger.try_reserve(model)
        if blocked:
            last = LLMError(f"quota local {blocked} pour {model}", code=blocked,
                            kind="permanent" if blocked != "reserve_epuisee" else "transient",
                            meaning="quota journalier du modele epuise avant l'appel",
                            model=model, provider=provider)
            continue
        tried.append(model)
        tokens = max(max_tokens, MIN_COMPLETION_TOKENS) if provider == "groq" else max_tokens
        try:
            return _attempt(request_id, kind, provider, model, system, prompt,
                            tokens, temperature)
        except LLMError as exc:
            last = exc
            if exc.code == "network":
                _ledger.refund(model)
            if exc.code == "model_missing":
                log().warning(f"[{request_id}] {kind}: modele {model} retire de la liste "
                              f"fournisseur, bascule sur le secours gratuit")
                continue
            if exc.code in ("auth", "billing", "forbidden", "quota_day", "quota_jour",
                            "quota_tokens", "budget"):
                raise
            if exc.kind != "transient":
                raise
            log().warning(f"[{request_id}] {kind}: {model} epuise ({exc.code}), "
                          f"tentative du secours gratuit")
            continue

    if last is None:
        last = LLMError("aucun modele disponible pour cette fonction", code="model_missing",
                        kind="permanent", meaning="aucun modele configure disponible")
    last.args = (f"{last} (modeles essayes: {', '.join(tried) or 'aucun'})",)
    raise last


def _attempt(request_id: str, kind: str, provider: str, model: str, system: str, prompt: str,
             max_tokens: int, temperature: float) -> str:
    spec = endpoint(provider, model)
    client = get_client()
    delay = 0.0
    last_error: Optional[LLMError] = None

    for attempt in range(1, LLM_MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        try:
            with step(request_id, f"{provider}.{kind}", provider, model=model,
                      attempt=attempt) as info:
                response = client.post(spec["url"], json=_payload(provider, model, system, prompt,
                                                                  max_tokens, temperature),
                                       headers=spec["headers"])
                if response.status_code >= 400:
                    _ledger.note_error(model)
                    raise classify_response(response, model, provider)
                result = _read(provider, response.json())
                elapsed = time.perf_counter() - started
                info["latency_ms"] = round(elapsed * 1000, 1)
                info["finish"] = result["finish"]
                info["tokens_in"] = result["input"]
                info["tokens_out"] = result["output"]
                info["reasoning"] = result["reasoning"]
        except LLMError as exc:
            last_error = exc
            if not exc.retryable or attempt >= LLM_MAX_ATTEMPTS:
                if exc.code == "quota_day":
                    _ledger.block_day(exc.retry_after or _seconds_to_midnight())
                raise
            delay = min(max(exc.retry_after or 1.0, 1.0), LLM_RETRY_WAIT_MAX)
            log().warning(f"[{request_id}] {provider}.{kind} retry dans {delay:.1f}s "
                          f"({exc.code}, http={exc.status_code})")
            time.sleep(delay)
            continue
        except (httpx.HTTPError, OSError) as exc:
            last_error = classify_transport(exc, model, provider)
            _ledger.note_error(model)
            if attempt >= LLM_MAX_ATTEMPTS:
                raise last_error
            delay = min(float(attempt), LLM_RETRY_WAIT_MAX)
            log().warning(f"[{request_id}] {provider}.{kind} reseau ({type(exc).__name__}), "
                          f"retry dans {delay:.1f}s")
            time.sleep(delay)
            continue

        if not result["text"] and result["finish"] in ("length", "max_tokens"):
            # gpt-oss a tout passe en raisonnement : un plafond plus haut est la correction,
            # pas un retry a l'identique qui reproduirait la reponse vide.
            if attempt < LLM_MAX_ATTEMPTS:
                max_tokens = min(max_tokens * 4, 4096)
                log().warning(f"[{request_id}] {provider}.{kind} reponse vide (raisonnement), "
                              f"plafond porte a {max_tokens} tokens")
                continue
            raise LLMError(f"{provider} a epuise le plafond de tokens en raisonnement",
                           code="empty", kind="transient", retryable=False,
                           meaning="reponse vide du modele", model=model, provider=provider)

        usage = {"model": model, "input": result["input"], "output": result["output"],
                 "reasoning": result["reasoning"], "total": result["input"] + result["output"],
                 "latency_ms": round(elapsed * 1000, 1)}
        _ledger.note_usage(model, usage["total"], _reset_day_safe(getattr(response, "headers", None)))
        _ledger.note_call(request_id, kind, usage)
        _ledger.clear_block_if_recovered()
        return result["text"]

    raise last_error or LLMError("appel modele interrompu", code="unknown", kind="unknown")


def _seconds_to_midnight() -> float:
    now = time.gmtime()
    return max(60.0, 86400 - (now.tm_hour * 3600 + now.tm_min * 60 + now.tm_sec))


def _reset_day_safe(headers: Any) -> Optional[float]:
    try:
        return _reset_day(headers)
    except Exception:
        return None


# ============================================================
# 6. READINESS SANS CONSOMMER DE QUOTA
# ============================================================

def validate(request_id: str) -> Dict[str, Any]:
    """Verifie cle, reseaux et modeles sans generer un seul token.

    Une generation de test couterait 3 des 100 requetes gratuites du jour a chaque
    redemarrage du conteneur ; la liste des modeles prouve la meme chose (cle valide,
    joignabilite, modele effectivement propose) gratuitement.
    """
    report: Dict[str, Any] = {"provider": PROVIDER, "models": {}}
    for provider in ("groq",) if PROVIDER == "groq" else ("anthropic",):
        spec = provider_root(provider)
        try:
            response = get_client().get(spec["url"], headers=spec["headers"], timeout=15.0)
            if response.status_code >= 400:
                raise classify_response(response, "-", provider)
            available = {m.get("id") or m.get("name") for m in _model_list(response.json())}
            wanted = [m for m in (GROQ_GENERATION_MODEL, GROQ_FALLBACK_MODEL) if m] \
                if provider == "groq" else [ANTHROPIC_MODEL]
            report["provider"] = provider
            report["models_available"] = len(available)
            report["models"] = {m: (m in available) for m in wanted}
            report["roles"] = {"generate": role_models("generate"),
                               "router": role_models("router"),
                               "evaluate": role_models("evaluate")}
            missing = [m for m, ok in report["models"].items() if not ok]
            if missing:
                report["warning"] = f"modeles absents de la liste fournisseur: {', '.join(missing)}"
                log().warning(f"[{request_id}] {report['warning']}")
            report["ok"] = True
        except Exception as exc:
            details = classify_llm_error(exc)
            report.update({"ok": False, "provider": provider, **details})
            log().error(f"[{request_id}] validation fournisseur echouee: {details['meaning']} "
                        f"(status={details['http_status']})")
            raise
    report["quota"] = quota_snapshot()
    return report


def _model_list(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        for key in ("data", "models", "result"):
            if isinstance(payload.get(key), list):
                return payload[key]
    return payload if isinstance(payload, list) else []


# ============================================================
# 7. CLASSIFICATION POUR L'API PUBLIQUE
# ============================================================

_PROVIDER_MODULES = ("core.llm", "groq", "openai", "anthropic", "httpx")


def classify_llm_error(exc: BaseException) -> Dict[str, Any]:
    """Normalise n'importe quelle exception de generation en verdict `kind`/`code`.

    Un `LLMError` est deja qualifie : on le relit au lieu de re-deviner. Le graphe LangGraph
    peut l'envelopper dans un `RuntimeError`, donc toute la chaine est parcourue — manquer
    le maillon transformerait un quota epuise en « erreur interne » 500 mensongere.
    """
    info = describe_exception(exc)
    link = _provider_link(exc)

    if link is not None:
        info.update({
            "http_status": link.status_code,
            "kind": link.kind,
            "code": link.code,
            "meaning": link.meaning,
            "retryable": bool(link.retryable),
            "model": link.model,
            "provider": link.provider,
            "provider_error": True,
            "retry_after": link.retry_after,
        })
        return info

    status = info.get("http_status")
    text = (info["error"] or "").lower()
    from_provider = any(any(p in m for p in _PROVIDER_MODULES) for m in info["chain_modules"])
    info["retryable"] = bool(isinstance(status, int) and status in TRANSIENT_STATUS)
    info["kind"] = "transient" if info["retryable"] else "unknown"
    info["code"] = "unknown"
    info["provider"] = PROVIDER
    info["provider_error"] = from_provider
    info["retry_after"] = None

    if status == 401:
        info.update(kind="permanent", code="auth", meaning="cle API invalide ou revoquee")
    elif status == 403:
        info.update(kind="permanent", code="forbidden", meaning="acces refuse au modele")
    elif status == 404 or any(m in text for m in MODEL_GONE_MARKERS):
        info.update(kind="permanent", code="model_missing", meaning="modele inexistant chez le fournisseur")
    elif status == 402 or any(m in text for m in BILLING_MARKERS):
        info.update(kind="permanent", code="billing", meaning="credits du fournisseur epuises",
                    retryable=False)
    elif status == 429:
        day = any(m in text for m in DAY_QUOTA_MARKERS)
        info.update(kind="permanent" if day else "transient",
                    code="quota_day" if day else "rate_limit",
                    meaning=("quota journalier gratuit atteint" if day else
                             "debit limite : trop de requetes"),
                    retryable=not day)
    elif info["error_type"] in ("APIConnectionError", "APITimeoutError", "ConnectError",
                                "ReadTimeout", "ConnectTimeout"):
        info.update(kind="transient", code="network", retryable=True,
                    meaning=f"reseau vers le fournisseur {PROVIDER} coupe")
    else:
        info["meaning"] = "erreur inattendue"
    return info


def _provider_link(exc: BaseException):
    seen, current = set(), exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, LLMError):
            return current
        current = current.__cause__ or current.__context__
    return None
