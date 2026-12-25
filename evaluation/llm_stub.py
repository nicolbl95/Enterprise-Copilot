"""Bouchon local du fournisseur LLM, pour les tests HTTP qui exigent un pipeline pret.

Le compte Anthropic de developpement a ses credits epuises : sans reponse du fournisseur,
`/ready` reste 503 et les tests de concurrence, de limite de frequence ou de fenetre de
demarrage ne peuvent pas etre exerces. Ce module repond a `POST /v1/messages` avec un
document JSON valide pour le SDK, en echoed du contexte recu.

Ce n'est PAS une mesure de qualite : les reponses sont marquees "stub" et les scores
LLM-as-judge rendus sont des constantes. Toute ligne passee ici doit etre etiquetee
« simule » dans le rapport, a cote des lignes reellement generees par Claude.

Les compteurs de tokens sortants sont des ESTIMATIONS (taille du prompt / 4) : seule la
taille du prompt construit par le pipeline est reellement mesuree ici, la facture Claude
depend du texte que le modele aurait produit.
"""
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CALLS = []
_lock = threading.Lock()

STUB_ANSWER = (
    "[Réponse produite par le bouchon de test, pas par Claude] "
    "Le contexte documentaire transmis au générateur commençait par : {snippet}"
)


def _prompt_blob(payload):
    texts = []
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
    if "Reply with exactly: READY" in blob:
        return "READY"
    if "SLOWMO" in blob:
        # Marqueur pose par les tests de concurrence : ralentit la generation pour que le
        # semaphore MAX_CONCURRENT_RUNS soit reellement sature pendant la mesure.
        time.sleep(6.0)
    snippet = re.sub(r"\s+", " ", blob)[:240]
    return STUB_ANSWER.format(snippet=snippet)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def handle(self):
        # Le SDK referme ses connexions keep-alive sans prevenir : sans ce garde-fou, la
        # bibli standard imprime une tracebur sur le fil du serveur et peut bloquer le test.
        try:
            super().handle()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError):
            pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            payload = {}
        blob = _prompt_blob(payload)
        text = _reply_for(payload)
        # Le bouchon ne tokenise pas : les compteurs sont des estimations a partir de la
        # taille reelle du prompt recu (~4 caracteres par token), pas des chiffres Claude.
        in_estimate = max(1, len(blob) // 4)
        out_estimate = max(8, len(text) // 4)
        body = json.dumps({
            "id": f"msg_stub_{int(time.time()*1000)}",
            "type": "message",
            "role": "assistant",
            "model": payload.get("model", "claude-sonnet-4-6"),
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": in_estimate, "output_tokens": out_estimate},
        }).encode("utf-8")

        with _lock:
            CALLS.append({"at": time.time(), "model": payload.get("model"),
                          "max_tokens": payload.get("max_tokens"),
                          "prompt_chars": len(blob),
                          "in": in_estimate, "out": out_estimate,
                          "in_is_estimate": True,
                          "kind": ("router" if "OUI' ou 'NON" in str(payload) else
                                   "evaluateur" if "faithfulness" in str(payload) else "generate")})

        delay = float(self.headers.get("X-Stub-Delay", "0")) or 0.0
        if delay:
            time.sleep(delay)
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.send_header("request-id", f"stub-{len(CALLS):04d}")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def start(port=8199):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{port}/"


def calls():
    with _lock:
        return list(CALLS)
