"""Base vectorielle embarquee pour le Copilot.

Par defaut, la demonstration publique n depend d aucun service externe :

  * un index vectoriel pre-calculé est versionne dans `knowledge/novatech_index.json` ;
  * il est charge dans un Qdrant local embarque en memoire ;
  * si le fichier est absent, corrompu ou incompatible (modele, dimension, source),
    l index est automatiquement reconstruit depuis les documents sources ;
  * Qdrant Cloud reste supporte en option via QDRANT_URL, sans en dependre.

Le choix du stockage en memoire (et non sur disque) est volontaire : les Spaces
Hugging Face gratuits n ont pas de stockage persistant garanti. Un redemarrage, une
sortie de veille ou une reconstruction du conteneur repart donc d un etat propre,
toujours operationnel.
"""

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

SCHEMA_VERSION = 1
# Modifier l'apparence des chunks doit invalider l'index stocke : ce parametre est
# donc encode dans CHUNKER_VERSION, pas seulement lu au moment du decoupage.
CHUNK_STRIP_BOILERPLATE = os.getenv("CHUNK_STRIP_BOILERPLATE", "true").lower() == "true"
CHUNKER_VERSION = "page-word-window-v2" + ("-boilerplate-stripped" if CHUNK_STRIP_BOILERPLATE else "-raw")
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
ENCODER_BACKEND = "sentence-transformers"
# Instruction officiellement documentee pour BGE v1.5 cote requete.
QUERY_INSTRUCTION = os.getenv(
    "EMBED_QUERY_INSTRUCTION",
    "Represent this sentence for searching relevant passages: ",
)
# Modeles exigeant un prefixe cote document aussi (multilingual-e5 : "passage: ").
PASSAGE_INSTRUCTION = os.getenv("EMBED_PASSAGE_INSTRUCTION", "")
VECTOR_DIM = int(os.getenv("EMBED_DIM", "384"))
DISTANCE = "Cosine"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "novatech_docs")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "110"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "20"))

INDEX_PATH = Path(os.getenv("VECTOR_INDEX_PATH", str(PROJECT_ROOT / "knowledge" / "novatech_index.json")))
SOURCE_DIR = Path(os.getenv("KNOWLEDGE_SOURCE_DIR", str(PROJECT_ROOT / "interface" / "assets")))

_lock = threading.RLock()
_embed_model = None
_state: Dict[str, Any] = {
    "backend": None,
    "collection": COLLECTION_NAME,
    "points": 0,
    "built_in_s": None,
    "index_origin": None,
    "source_files": [],
    "error": None,
}
_client = None


class VectorStoreError(RuntimeError):
    """Index vectoriel indisponible ou invalide."""


# ============================================================
# 1. MODELE D'EMBEDDING : un seul chargement par processus
# ============================================================

def get_embed_model():
    """Charge le modele d'embedding une seule fois par processus (singleton thread-safe)."""
    global _embed_model
    if _embed_model is not None:
        return _embed_model

    with _lock:
        if _embed_model is not None:
            return _embed_model

        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(int(os.getenv("TORCH_NUM_THREADS", "2")))
        torch.set_grad_enabled(False)

        started = time.perf_counter()
        model = SentenceTransformer(EMBED_MODEL_NAME, device=os.getenv("EMBED_DEVICE", "cpu"))
        model.max_seq_length = int(os.getenv("EMBED_MAX_SEQ_LENGTH", "512"))

        probe = model.encode(["dimension probe"], normalize_embeddings=True, convert_to_numpy=True)[0]
        if int(probe.shape[0]) != VECTOR_DIM:
            raise VectorStoreError(
                f"Dimension inattendue du modele d'embedding : {int(probe.shape[0])} != {VECTOR_DIM}")

        _embed_model = model
        _state["embed_load_s"] = round(time.perf_counter() - started, 2)
        return _embed_model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Vecteurs de documents, avec l'eventuelle instruction de passage du modele."""
    model = get_embed_model()
    payloads = [PASSAGE_INSTRUCTION + text for text in texts] if PASSAGE_INSTRUCTION else list(texts)
    vectors = model.encode(
        payloads,
        normalize_embeddings=True,
        batch_size=int(os.getenv("EMBED_BATCH_SIZE", "16")),
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return [[float(x) for x in vector] for vector in vectors]


def embed_query(text: str) -> List[float]:
    """Vecteur de requete avec l'instruction BGE, mesuree meilleure que sans (MRR 1.000 vs 0.917)."""
    model = get_embed_model()
    vector = model.encode(
        [QUERY_INSTRUCTION + text] if QUERY_INSTRUCTION else [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )[0]
    return [float(x) for x in vector]


# ============================================================
# 2. EXTRACTION DETERMINISTE DES DOCUMENTS SOURCES
# ============================================================

def _normalize(text: str) -> str:
    return " ".join(text.replace("\x0c", " ").split())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _split_window(tokens: List[str], size: int, overlap: int) -> List[str]:
    if not tokens:
        return []
    step = max(1, size - overlap)
    windows = []
    for start in range(0, len(tokens), step):
        chunk = tokens[start:start + size]
        if chunk:
            windows.append(" ".join(chunk))
        if start + size >= len(tokens):
            break
    return windows


def _edge_boilerplate(pages: List[List[str]], from_start: bool, ratio: float = 0.6,
                      max_tokens: int = 24) -> int:
    """Compte les tokens de tete (ou de pied) repetes sur la majorite des pages.

    Le bandeau "NovaTech Industries Manuel d'Entreprise — Confidentiel ... Page N"
    occupait 17 des ~180 mots de chaque chunk : il monopolisait la similarite
    vectorielle au profit du nom de l'entreprise et releguait les tableaux de
    conformite hors du top-k.
    """
    if len(pages) < 5:
        return 0

    edge = 0
    while edge < max_tokens:
        counts: Dict[str, int] = {}
        for tokens in pages:
            if len(tokens) <= edge:
                continue
            token = tokens[edge] if from_start else tokens[-1 - edge]
            counts[token] = counts.get(token, 0) + 1
        if not counts or max(counts.values()) / len(pages) < ratio:
            break
        edge += 1
    return edge


_PAGE_MARK = re.compile(r"^(?:page\s+\d+\s*)+", re.IGNORECASE)


def _strip_page_furniture(pages: List[Tuple[int, List[str]]]) -> List[Tuple[int, List[str]]]:
    tokens_by_page = [tokens for _, tokens in pages]
    head = _edge_boilerplate(tokens_by_page, from_start=True)
    tail = _edge_boilerplate(tokens_by_page, from_start=False)
    cleaned = []
    for number, tokens in pages:
        body = tokens[head:]
        if tail:
            body = body[:-tail]
        text = _PAGE_MARK.split(" ".join(body), maxsplit=1)[-1]
        cleaned.append((number, text.split()))
    return cleaned


def extract_chunks() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Decoupe chaque PDF en fenetres de mots, en conservant la page d'origine."""
    import pypdf

    chunks: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []

    pdf_files = sorted(SOURCE_DIR.glob("*.pdf"))
    if not pdf_files:
        raise VectorStoreError(f"Aucun document source PDF dans {SOURCE_DIR}")

    for pdf_path in pdf_files:
        reader = pypdf.PdfReader(str(pdf_path))
        source = {
            "file_name": pdf_path.name,
            "sha256": _sha256(pdf_path),
            "pages": len(reader.pages),
        }
        sources.append(source)

        pages = [
            (number, _normalize(page.extract_text() or "").split())
            for number, page in enumerate(reader.pages, start=1)
        ]
        pages = [(number, tokens) for number, tokens in pages if len(" ".join(tokens)) >= 40]
        if CHUNK_STRIP_BOILERPLATE:
            pages = _strip_page_furniture(pages)

        for page_number, tokens in pages:
            for window in _split_window(tokens, CHUNK_SIZE, CHUNK_OVERLAP):
                if len(window) < 40:
                    continue
                chunks.append({
                    "file_name": pdf_path.name,
                    "page": page_number,
                    "text": window,
                })

    if not chunks:
        raise VectorStoreError("Extraction terminee sans aucun chunk exploitable.")

    for index, chunk in enumerate(chunks):
        chunk["id"] = index
    return chunks, sources


# ============================================================
# 3. INDEX PRE-CALCULE : chargement ou reconstruction
# ============================================================

def _fingerprint(sources: List[Dict[str, Any]]) -> str:
    payload = json.dumps(sources, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_records() -> Dict[str, Any]:
    started = time.perf_counter()
    chunks, sources = extract_chunks()
    vectors = embed_texts([chunk["text"] for chunk in chunks])
    records = {
        "schema_version": SCHEMA_VERSION,
        "chunker_version": CHUNKER_VERSION,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embed_model": EMBED_MODEL_NAME,
        "encoder_backend": ENCODER_BACKEND,
        "embed_query_instruction": QUERY_INSTRUCTION,
        "embed_passage_instruction": PASSAGE_INSTRUCTION,
        "dim": VECTOR_DIM,
        "distance": DISTANCE,
        "collection": COLLECTION_NAME,
        "fingerprint": _fingerprint(sources),
        "sources": sources,
        "points": [
            {
                "id": chunk["id"],
                "file_name": chunk["file_name"],
                "page": chunk["page"],
                "text": chunk["text"],
                "vector": [round(float(value), 6) for value in vector],
            }
            for chunk, vector in zip(chunks, vectors)
        ],
    }
    records["build_seconds"] = round(time.perf_counter() - started, 2)
    return records


def _valid_on_disk(records: Any) -> bool:
    if not isinstance(records, dict):
        return False
    points = records.get("points")
    if not isinstance(points, list) or not points:
        return False
    return (
        records.get("schema_version") == SCHEMA_VERSION
        and records.get("chunker_version") == CHUNKER_VERSION
        and records.get("chunk_size") == CHUNK_SIZE
        and records.get("chunk_overlap") == CHUNK_OVERLAP
        and records.get("embed_model") == EMBED_MODEL_NAME
        and records.get("encoder_backend") == ENCODER_BACKEND
        and records.get("embed_query_instruction") == QUERY_INSTRUCTION
        and records.get("embed_passage_instruction", "") == PASSAGE_INSTRUCTION
        and records.get("dim") == VECTOR_DIM
        and records.get("collection") == COLLECTION_NAME
        and all(isinstance(p, dict) and len(p.get("vector") or []) == VECTOR_DIM and p.get("text")
                for p in points)
    )


def load_records(request_id: str = "-") -> Dict[str, Any]:
    """Retourne un index valide, en le reconstruisant si necessaire."""
    from core.telemetry import log

    if INDEX_PATH.exists():
        try:
            records = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            log().warning(f"[{request_id}] index illegible ({type(exc).__name__}), reconstruction")
            records = None

        if _valid_on_disk(records):
            chunks, sources = extract_chunks()
            if _fingerprint(sources) == records.get("fingerprint"):
                _state["index_origin"] = "preindexed"
                return records
            log().warning(f"[{request_id}] index perime face aux sources, reconstruction")
        elif records is not None:
            log().warning(f"[{request_id}] index incompatible (modele/dimension/version), reconstruction")

    log().info(f"[{request_id}] reconstruction de l'index vectoriel depuis {SOURCE_DIR}")
    records = _build_records()
    try:
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        INDEX_PATH.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        log().info(f"[{request_id}] index ecrit dans {INDEX_PATH.name} ({len(records['points'])} points)")
    except OSError as exc:
        log().warning(f"[{request_id}] index non persistable ({exc.__class__.__name__}), garde en memoire")
    _state["index_origin"] = "rebuilt"
    return records


# ============================================================
# 4. CLIENT QDRANT (embarque par defaut, cloud optionnel)
# ============================================================

def _make_cloud_client():
    from qdrant_client import QdrantClient

    url = os.getenv("QDRANT_URL", "").strip()
    if not url:
        return None, "QDRANT_URL absent"
    try:
        client = QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY") or None,
                              check_compatibility=False, timeout=int(os.getenv("QDRANT_TIMEOUT", "10")))
        client.get_collections()
        return client, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _make_embedded_client(records: Dict[str, Any], request_id: str):
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance as QDistance
    from qdrant_client.models import PointStruct, VectorParams

    started = time.perf_counter()
    client = QdrantClient(":memory:")
    client.recreate_collection(
        collection_name=records["collection"],
        vectors_config=VectorParams(size=VECTOR_DIM, distance=QDistance.COSINE),
    )
    points = [
        PointStruct(id=p["id"], vector=p["vector"],
                    payload={"text": p["text"], "file_name": p["file_name"], "page": p.get("page")})
        for p in records["points"]
    ]

    for offset in range(0, len(points), 64):
        client.upsert(collection_name=records["collection"], points=points[offset:offset + 64])

    _state["built_in_s"] = round(time.perf_counter() - started, 2)
    _state["points"] = len(points)
    return client


def initialise(request_id: str = "-") -> Dict[str, Any]:
    """Met en place la base vectorielle. Idempotent et sur par threads."""
    global _client
    from core.telemetry import log

    with _lock:
        if _client is not None:
            return dict(_state)

        _state["error"] = None
        cloud_client, cloud_error = (None, "desactive (QDRANT_EMBEDDED_DEFAULT=true)")
        if os.getenv("QDRANT_PREFER_CLOUD", "false").lower() == "true":
            cloud_client, cloud_error = _make_cloud_client()

        if cloud_client is not None:
            _client = cloud_client
            _state["backend"] = "qdrant_cloud"
            _state["points"] = _client.count(COLLECTION_NAME).count
            log().info(f"[{request_id}] base vectorielle: Qdrant Cloud, {COLLECTION_NAME}")
            return dict(_state)

        if cloud_error:
            _state["cloud_fallback_reason"] = cloud_error[:200]
            log().warning(f"[{request_id}] Qdrant Cloud indisponible ({cloud_error[:120]}), repli embarque")

        records = load_records(request_id)
        _client = _make_embedded_client(records, request_id)
        _state["backend"] = "qdrant_embedded"
        _state["collection"] = records["collection"]
        _state["source_files"] = [s["file_name"] for s in records["sources"]]
        log().info(f"[{request_id}] base vectorielle embarquee prete: {len(records['points'])} vecteurs "
                   f"en {_state['built_in_s']}s")
        return dict(_state)


def ready() -> bool:
    return _client is not None


def status() -> Dict[str, Any]:
    with _lock:
        snapshot = dict(_state)
    snapshot["ready"] = _client is not None
    snapshot["embed_model"] = EMBED_MODEL_NAME
    snapshot["dim"] = VECTOR_DIM
    snapshot["chunking"] = {"chunk_size_words": CHUNK_SIZE, "overlap_words": CHUNK_OVERLAP}
    snapshot["index_path"] = INDEX_PATH.name
    return snapshot


# ============================================================
# 5. RECHERCHE VECTORIELLE
# ============================================================

def search(query: str, top_k: int = 3, request_id: str = "-") -> List[Dict[str, Any]]:
    global _client
    from core.telemetry import log

    with _lock:
        if _client is None:
            try:
                initialise(request_id)
            except Exception as exc:
                _state["error"] = f"{type(exc).__name__}: {exc}"
                raise VectorStoreError(_state["error"]) from exc

        collection = _state["collection"] if _state["backend"] == "qdrant_cloud" else COLLECTION_NAME
        response = _client.query_points(
            collection_name=collection,
            query=embed_query(query),
            limit=top_k,
            with_payload=True,
        )
        hits = response.points

    results = []
    for hit in hits:
        payload = hit.payload or {}
        results.append({
            "text": payload.get("text", ""),
            "file_name": payload.get("file_name", "source_inconnue"),
            "page": payload.get("page"),
            "score": round(float(hit.score), 4),
        })
    if not results:
        log().warning(f"[{request_id}] aucun passage rendu par la recherche vectorielle")
    return results


def reindex(request_id: str = "-") -> Dict[str, Any]:
    """Reconstruit l'index depuis les sources et le recharge en memoire (usage admin)."""
    from core.telemetry import log

    with _lock:
        global _client
        records = _build_records()
        try:
            INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
            INDEX_PATH.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            log().warning(f"[{request_id}] index non persistable: {type(exc).__name__}")

        if _state["backend"] == "qdrant_cloud" and _client is not None:
            raise VectorStoreError("reindex() cloud non supporte ; utiliser agents.ingestion")

        _client = _make_embedded_client(records, request_id)
        _state["index_origin"] = "rebuilt"
        _state["source_files"] = [s["file_name"] for s in records["sources"]]
        log().info(f"[{request_id}] index reconstruit: {len(records['points'])} points "
                   f"en {records.get('build_seconds')}s")
        return {"points": len(records["points"]), "build_seconds": records.get("build_seconds"),
                "sources": [s["file_name"] for s in records["sources"]]}
