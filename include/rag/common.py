"""Shared helpers for the RAG DAGs: config, Ollama, Qdrant, chunking, text extraction.

Everything here is imported lazily inside tasks, so nothing in this module runs at
DAG-parse time.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import requests

# Connection IDs (defined in .env as AIRFLOW_CONN_*)
OLLAMA_CONN_ID = "ollama_default"
QDRANT_CONN_ID = "qdrant_default"
POSTGRES_CONN_ID = "rag_postgres"

# Asset emitted when the vector store changes
RAG_ASSET_NAME = "rag_docs_collection"

# Stable namespace so a given (file, chunk index) always maps to the same point ID
_POINT_NAMESPACE = uuid.UUID("6f1c2b1e-6a3c-4f5e-9d2a-8a4b7f0c1d23")

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class RagConfig:
    collection: str
    embed_model: str
    chat_model: str
    docs_dir: str
    chunk_size: int
    chunk_overlap: int


def get_config() -> RagConfig:
    """Read tunables from Airflow Variables, with sensible local defaults."""
    from airflow.sdk import Variable

    airflow_home = os.environ.get("AIRFLOW_HOME", "/usr/local/airflow")
    return RagConfig(
        collection=Variable.get("rag_collection", default="rag_docs"),
        embed_model=Variable.get("rag_embed_model", default="nomic-embed-text"),
        chat_model=Variable.get("rag_chat_model", default="llama3.2"),
        docs_dir=Variable.get("rag_docs_dir", default=f"{airflow_home}/include/docs"),
        chunk_size=int(Variable.get("rag_chunk_size", default="1000")),
        chunk_overlap=int(Variable.get("rag_chunk_overlap", default="150")),
    )


def _base_url(conn_id: str) -> str:
    from airflow.sdk import Connection

    conn = Connection.get(conn_id)
    scheme = conn.schema or "http"
    port = f":{conn.port}" if conn.port else ""
    return f"{scheme}://{conn.host}{port}"


# --------------------------------------------------------------------------- Ollama


def ollama_url() -> str:
    return _base_url(OLLAMA_CONN_ID)


def embed(texts: list[str], model: str, kind: str = "document", batch_size: int = 32) -> list[list[float]]:
    """Embed texts with Ollama. nomic-embed-text expects task prefixes for best recall."""
    prefix = ""
    if model.startswith("nomic-embed-text"):
        prefix = "search_document: " if kind == "document" else "search_query: "

    url = f"{ollama_url()}/api/embed"
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = [prefix + t for t in texts[i : i + batch_size]]
        resp = requests.post(url, json={"model": model, "input": batch}, timeout=300)
        resp.raise_for_status()
        vectors.extend(resp.json()["embeddings"])
    return vectors


def chat(model: str, system: str, user: str) -> str:
    resp = requests.post(
        f"{ollama_url()}/api/chat",
        json={
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0.1},
        },
        timeout=600,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


# --------------------------------------------------------------------------- Qdrant


def qdrant_client():
    from qdrant_client import QdrantClient

    return QdrantClient(url=_base_url(QDRANT_CONN_ID), timeout=60)


def point_id(source: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{source}::{chunk_index}"))


# --------------------------------------------------------------------------- Documents


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scan_docs(docs_dir: str) -> dict[str, str]:
    """Map relative POSIX path -> sha256 for every supported file under docs_dir."""
    root = Path(docs_dir)
    root.mkdir(parents=True, exist_ok=True)
    return {
        p.relative_to(root).as_posix(): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    }


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Paragraph-aware chunking with character overlap. No external deps."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    overlap = min(overlap, chunk_size // 2)

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        # Hard-split paragraphs that are larger than a chunk on their own
        while len(para) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(para[:chunk_size])
            para = para[chunk_size - overlap :]

        if not current or len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}" if current else para
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{para}" if tail else para

    if current:
        chunks.append(current)
    return chunks
