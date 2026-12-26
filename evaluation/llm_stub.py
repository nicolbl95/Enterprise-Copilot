"""Bouchon local du fournisseur LLM pour les tests HTTP qui exigent un pipeline pret.

Il parle les deux formes d'API utilisees par `core/llm.py` : `/chat/completions`
(Groq, compatible OpenAI) et `/v1/messages` (Anthropic). Il sait aussi injecter les
pannes reellement observables du fournisseur — 401, 404 modele retire, 429 avec
`Retry-After`, quota journalier, reponse vide par tokens de raisonnement épuises,
coupure reseau, JSON invalide — pour exercer les branches de secours sans attendre
une vraie panne chez Groq.

CELA NE PREUVE PAS LA QUALITE : les reponses sont marquees « stub » et les scores
LLM-as-judge sont des constantes. Les lignes passee ici doivent etre etiquetees
« simule » dans le rapport, a cote des lignes reellement generees par Groq. Les compteurs
de tokens sortants sont des ESTIMATIONS (taille du texte / 4) ; seule la taille du prompt
construit par le pipeline est reellement mesuree.

Usage : `start()` renvoie (serveur, base_url) ; le test pose GROQ_BASE_URL=<base_url>
avant d'importer le pipeline. Deux pilotes de panne coexistent :

  * `STUB_FAULT` (+ `STUB_FAULT_TIMES`, `STUB_FAULT_MODEL`) pour les phases in-processus ;
  * un marqueur dans la cle API factice (`gsk-invalid-...`, `gsk-quota-day-...`) pour les
    serveurs lances en sous-processus, qui ne partagent pas l'environnement du harnais.
"""
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CALLS = []
_lock = threading.Lock()

STUB_ANSWER = (
    "[Réponse produite par le bouchon de test, pas par le modèle] "
    "Le contexte documentaire transmis au générateur commençait par : {snippet}"
)

GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.3-70b-versatile"]

# En-tetes de quota que Groq renvoie reellement, pour tester la lecture des resets.
QUOTA_HEADERS = {
    "x-ratelimit-limit-requests": "100",
    "x-ratelimit-remaining-requests": "97",
    "x-ratelimit-limit-tokens": "8000",
    "x-ratelimit-remaining-tokens": "6100",
    "x-ratelimit-reset-requests": "5",
    "x-ratelimit-reset-requests-day": "42000",
}


def _prompt_blob(payload):
    texts = []
    if payload.get("system"):
        texts.append(str(payload["system"]))
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts += [p.get("text", "") for p in content if isinstance(p, dict)]
    return "\n".join(texts)


def _reply_for(payload):
    """Repond selon la nature de la requete, d'apres le prompt recu."""
    blob = _prompt_blob(payload)

    if "UNIQUEMENT par 'OUI' ou 'NON'" in blob:
        return "OUI"
    if "faithfulness" in blob and "JSON" in blob:
        return '{"faithfulness": 0.8, "relevance": 0.8, "completeness": 0.8}'
    if "SLOWMO" in blob:
        # Marqueur pose par les tests de concurrence : ralentit la generation pour que le
        # semaphore MAX_CONCURRENT_RUNS soit reellement sature pendant la mesure.
        time.sleep(6.0)
    snippet = re.sub(r"\s+", " ", blob)[:240]
    return STUB_ANSWER.format(snippet=snippet)


def _kind_of(blob):
    if "UNIQUEMENT par 'OUI' ou 'NON'" in blob:
        return "router"
    if "faithfulness" in blob:
        return "evaluateur"
    return "generate"


def _fault():
    return os.environ.get("STUB_FAULT", "").strip()


def _fault_left():
    return int(os.environ.get("STUB_FAULT_TIMES", "9999"))


def _consume_fault(model):
    """La panne doit-elle frapper cet appel ? (compteur et modele cible)"""
    fault = _fault()
    if not fault:
        return None
    target = os.environ.get("STUB_FAULT_MODEL", "")
    if target and target != model:
        return None
    if _fault_left() <= 0:
        return None
    os.environ["STUB_FAULT_TIMES"] = str(_fault_left() - 1)
    return fault


# Panne demandee par la cle (factice) utilisee par un sous-processus : un serveur uvicorn
# lance en processus enfant ne peut pas regler STUB_FAULT du harnais. Convention reservee
# aux tests — une cle Groq reelle ne contient aucun de ces marqueurs.
KEY_FAULTS = {"invalid": "auth", "revoked": "auth", "quota-day": "quota_day",
              "account-limit": "account_limit",
              "tpd-window": "tpd_window",
              "rate-limit": "rate_limit", "model-missing": "model_missing",
              "upstream": "upstream", "billing": "billing", "network": "network"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def handle(self):
        # Le client HTTP referme parfois ses connexions sans prevenir : sans ce garde-fou,
        # la biblio standard imprime un traceback sur le fil du serveur et peut bloquer le test.
        try:
            super().handle()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError):
            pass

    def do_GET(self):  # noqa: N802
        """`GET /models` : la liste des modeles, sans consommer de quota — la readiness.

        L'appel est compte : prouver que le demarrage et les sondes de readiness ne touchent
        aucun token exige de distinguer les listes des generations, pas seulement de compter
        les generations.
        """
        if "models" in self.path:
            with _lock:
                CALLS.append({"at": time.time(), "path": self.path, "provider": "groq",
                              "model": "-", "kind": "liste_modeles", "method": "GET",
                              "max_tokens": None, "reasoning_effort": None,
                              "prompt_chars": 0, "in": 0, "out_is_estimate": False})
            auth = (self.headers.get("authorization") or "").lower()
            if "invalid" in auth or "revoked" in auth:
                # Verifie chez Groq : une cle refusee l'est aussi sur la liste des modeles,
                # donc la readiness doit echouer au demarrage et non pretendre le contraire.
                self._send(401, json.dumps({"error": {"type": "authentication_error",
                                                      "message": "invalid API key"}}).encode("utf-8"), {})
                return
            body = json.dumps({"object": "list",
                               "data": [{"id": m, "object": "model", "owned_by": "groq"}
                                        for m in GROQ_MODELS]}).encode("utf-8")
            self._send(200, body, QUOTA_HEADERS)
            return
        self._send(404, b'{"error":"not found"}', {})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            payload = {}
        model = payload.get("model", "?")
        blob = _prompt_blob(payload)

        with _lock:
            CALLS.append({"at": time.time(), "path": self.path, "provider": self.provider(),
                          "model": model, "kind": _kind_of(blob),
                          "max_tokens": payload.get("max_completion_tokens") or payload.get("max_tokens"),
                          "reasoning_effort": payload.get("reasoning_effort"),
                          "prompt_chars": len(blob),
                          "in": max(1, len(blob) // 4), "out_is_estimate": True})

        fault = self._key_fault(model) or _consume_fault(model)
        if fault:
            self._inject(fault, model)
            return

        text = _reply_for(payload)
        if os.environ.get("STUB_BAD_JSON") == "1" and _kind_of(blob) == "evaluateur":
            text = "scores: faithfulness=élevé (pas de JSON)"
        if os.environ.get("STUB_EMPTY") == "1" and _kind_of(blob) == "generate":
            self._send(200, json.dumps(self._groq_body(model, "", "length", blob)).encode("utf-8"),
                       QUOTA_HEADERS)
            return

        delay = float(self.headers.get("X-Stub-Delay", "0")) or 0.0
        if delay:
            time.sleep(delay)

        body = self._anthropic_body(model, text, blob) if self.provider() == "anthropic" \
            else self._groq_body(model, text, "stop", blob)
        self._send(200, json.dumps(body).encode("utf-8"), QUOTA_HEADERS)

    def provider(self):
        return "anthropic" if "messages" in self.path and "chat" not in self.path else "groq"

    def _key_fault(self, model):
        """Panne pilotee par la cle factice du client (voir KEY_FAULTS)."""
        auth = (self.headers.get("authorization") or "").lower()
        for marker, fault in KEY_FAULTS.items():
            if marker not in auth:
                continue
            # « model-missing » ne frappe que le modele primaire : c'est exactement ce que
            # doit traverser la bascule sur le secours gratuit. Attention a la comparaison par
            # sous-chaine : « 20b » est contenu dans « gpt-oss-120b », ce qui masquerait la
            # panne sur le primaire et ferait passer le test sans jamais exercer le secours.
            if fault == "model_missing" and model.rsplit("-", 1)[-1] == "20b":
                return None
            return fault
        return None

    def _inject(self, fault, model):
        if fault == "network":
            # Coupure franche : aucune reponse n'est ecrite, le client lit une erreur de transport.
            try:
                self.connection.shutdown(2)
            except OSError:
                pass
            self.close_connection = True
            return
        if fault == "auth":
            payload = {"error": {"type": "authentication_error",
                                 "message": "invalid x-api-key / groq api key"}}
            self._send(401, json.dumps(payload).encode("utf-8"), {})
            return
        if fault == "model_missing":
            payload = {"error": {"type": "model_not_found",
                                 "message": f"The model '{model}' is not available for your account"}}
            self._send(404, json.dumps(payload).encode("utf-8"), {})
            return
        if fault == "rate_limit":
            self._send(429, json.dumps({"error": {"type": "rate_limit_exceeded",
                                                  "message": "You have exceeded your requests per minute "
                                                            "limit, please try again later"}}).encode("utf-8"),
                       {"retry-after": os.environ.get("STUB_RETRY_AFTER", "2"), **QUOTA_HEADERS})
            return
        if fault == "tpd_window":
            # Copie du refus recu reellement de Groq (mesures 2026-12-25 puis 2026-12-26 sur la
            # Space) : « tokens per day (TPD) » nomme une fenetre glissante — reprise annoncee
            # 4m24s puis 6m55s — pas un compteur quotidien. Un client qui la lit comme un quota
            # du jour verrouille la demonstration jusqu'a minuit pour un creux de quatre minutes.
            # La fin de phrase est gardee telle quelle parce qu'elle contient l'URL de la page de
            # facturation : c'est ce mot « billing » qui, en production, transformait le creux en
            # « credits epuises » sans secours. Un fixture plus propre que le fournisseur cache le
            # defaut au lieu de le tester.
            message = (f"Rate limit reached for model `{model}` in organization org_stub "
                       "service tier `on_demand` on tokens per day (TPD): Limit 200000, "
                       "Used 198906, Requested 1706. Please try again in 4m24.383999999s. "
                       "Need more tokens? Upgrade to Dev Tier today at "
                       "https://console.groq.com/settings/billing")
            self._send(429, json.dumps({"error": {"type": "rate_limit_exceeded",
                                                  "message": message}}).encode("utf-8"),
                       {"retry-after": "264",
                        "x-ratelimit-remaining-requests": "4",
                        "x-ratelimit-reset-requests": "23h2m24s",
                        "x-ratelimit-reset-tokens": "4m24.384s", **QUOTA_HEADERS})
            return
        if fault == "account_limit":
            # Plafond porte par le compte entier : le fournisseur ne nomme aucun modele. Un
            # secours sur un autre modele du meme compte ne peut que repayer le meme refus,
            # donc la chaine doit s'arreter au lieu d'user les appels restants.
            self._send(429, json.dumps({"error": {
                "type": "rate_limit_exceeded",
                "message": "Rate limit reached for your organization across all models: "
                           "Limit 200000, Used 199940, Requested 900. Please try again in 30s"
            }}).encode("utf-8"), {"retry-after": "30", **QUOTA_HEADERS})
            return
        if fault == "quota_day":
            self._send(429, json.dumps({"error": {"type": "requests_day",
                                                  "message": "You have exceeded your today's requests limit. "
                                                            "Try again in 3600 seconds."}}).encode("utf-8"),
                       {"retry-after": "3600", **QUOTA_HEADERS})
            return
        if fault == "billing":
            self._send(400, json.dumps({"error": {"type": "invalid_request_error",
                                                  "message": "credit balance is too low"}}).encode("utf-8"), {})
            return
        if fault == "forbidden":
            self._send(403, json.dumps({"error": {"type": "permission_error",
                                                  "message": "access to this model is forbidden"}}).encode("utf-8"), {})
            return
        if fault == "upstream":
            self._send(503, b'<html>upstream unavailable</html>', {"retry-after": "1"})
            return
        self._send(500, b'{"error":{"message":"unhandled stub fault"}}', {})

    def _tokens(self, blob, text):
        return max(1, len(blob) // 4), max(8, len(text) // 4)

    def _groq_body(self, model, text, finish, blob):
        in_est, out_est = self._tokens(blob, text)
        reasoning = 0 if finish == "stop" else out_est
        return {"id": f"chatcmpl_stub_{int(time.time()*1000)}", "object": "chat.completion",
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": finish}],
                "usage": {"prompt_tokens": in_est, "completion_tokens": out_est,
                          "total_tokens": in_est + out_est,
                          "completion_tokens_details": {"reasoning_tokens": reasoning}}}

    def _anthropic_body(self, model, text, blob):
        in_est, out_est = self._tokens(blob, text)
        return {"id": f"msg_stub_{int(time.time()*1000)}", "type": "message", "role": "assistant",
                "model": model, "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": in_est, "output_tokens": out_est}}

    def _send(self, status, body, extra_headers):
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.send_header("request-id", f"stub-{len(CALLS):04d}")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def start(port=8199):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}/v1"


def calls():
    with _lock:
        return list(CALLS)


def reset():
    with _lock:
        CALLS.clear()
