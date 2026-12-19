"""RAG component with embedding/vector-store abstraction and citation checks.

Status: prototype in this repository. The default embedder is deterministic
(hashed bag-of-words) and the default vector store is in-memory so tests and
local runs need no external services. ``PgVectorStore`` is the production
integration target when ``psycopg`` and pgvector are available.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from src.agents.pii import mask_pii
from src.config import settings

CITATION_RE = re.compile(r"\[([a-z][a-z0-9]*-[a-z0-9]+)\]")


@dataclass
class RetrievalChunk:
    id: str
    text: str
    source: str
    score: float


@dataclass
class RetrievalResult:
    chunks: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def citation_context(self) -> str:
        return "\n".join(
            f"[{item['id']}] ({item['source']}) {item['text']}" for item in self.citations
        )


DEFAULT_DOCUMENTS: list[dict] = [
    {
        "id": "camp-1",
        "text": "End-of-season discount campaign up to 15% on sports and outdoor products.",
        "source": "campaign_history",
    },
    {
        "id": "camp-2",
        "text": "Loyalty discount in the home decoration and kitchen products category.",
        "source": "campaign_history",
    },
    {
        "id": "cat-1",
        "text": "New season products for electronic accessories and gadgets.",
        "source": "product_catalog",
    },
    {
        "id": "tone-1",
        "text": "Brand tone: friendly, short sentences, address the customer by name, KVKK compliant.",
        "source": "brand_guidelines",
    },
]


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class EmbeddingProvider(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Deterministic local embedder for offline prototype and tests."""

    def __init__(self, dimensions: int = 128) -> None:
        if dimensions < 4:
            raise ValueError("dimensions must be at least 4")
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimensions
            for token in _tokenize(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimensions
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vector[index] += sign
            norm = math.sqrt(sum(value * value for value in vector))
            if norm > 0:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors


class OpenAIEmbedder:
    """Optional third-party embedding provider using OpenAI embeddings API."""

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        self.model = model

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not settings.openai_api_key:
            raise RuntimeError("OpenAI embeddings require OPENAI_API_KEY")
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key, timeout=settings.llm_timeout_seconds)
        response = client.embeddings.create(model=self.model, input=texts)
        return [list(item.embedding) for item in response.data]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return dot / (norm_left * norm_right)


class VectorStore(Protocol):
    def upsert(self, documents: list[dict], vectors: list[list[float]]) -> None: ...
    def search(self, vector: list[float], top_k: int) -> list[tuple[dict, float]]: ...


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._items: dict[str, tuple[dict, list[float]]] = {}

    def upsert(self, documents: list[dict], vectors: list[list[float]]) -> None:
        for document, vector in zip(documents, vectors, strict=True):
            self._items[str(document.get("id"))] = (document, vector)

    def search(self, vector: list[float], top_k: int) -> list[tuple[dict, float]]:
        scored = [
            (doc, cosine_similarity(vector, item_vector))
            for doc, item_vector in self._items.values()
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, top_k)]


class PgVectorStore:
    """pgvector-backed store (requires psycopg and a configured DATABASE_URL)."""

    def __init__(self, dsn: str | None = None, table: str = "rag_documents") -> None:
        self.dsn = dsn or getattr(settings, "rag_database_url", "")
        if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", table):
            raise ValueError(f"Invalid table name: {table}")
        self.table = table

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:  # noqa: BLE001
            raise RuntimeError("PgVectorStore requires psycopg") from exc
        if not self.dsn:
            raise RuntimeError("PgVectorStore requires a database URL")
        return psycopg.connect(self.dsn)

    def upsert(self, documents: list[dict], vectors: list[list[float]]) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(  # nosec B608
                    f"CREATE TABLE IF NOT EXISTS {self.table} "
                    "(id TEXT PRIMARY KEY, text TEXT, source TEXT, embedding vector)"
                )
                for document, vector in zip(documents, vectors, strict=True):
                    cur.execute(  # nosec B608
                        f"INSERT INTO {self.table} (id, text, source, embedding) VALUES (%s, %s, %s, %s) "  # nosec B608
                        "ON CONFLICT (id) DO UPDATE SET text = EXCLUDED.text, source = EXCLUDED.source, "
                        "embedding = EXCLUDED.embedding",
                        (
                            str(document.get("id")),
                            mask_pii(str(document.get("text", ""))),
                            str(document.get("source", "")),
                            json.dumps(vector),
                        ),
                    )
            conn.commit()

    def search(self, vector: list[float], top_k: int) -> list[tuple[dict, float]]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(  # nosec B608
                f"SELECT id, text, source, 1 - (embedding <=> %s::vector) AS score "  # nosec B608
                f"FROM {self.table} ORDER BY embedding <=> %s::vector LIMIT %s",
                (json.dumps(vector), json.dumps(vector), max(1, top_k)),
            )
            rows = cur.fetchall()
        return [
            (
                {"id": row[0], "text": row[1], "source": row[2]},
                float(row[3] if len(row) > 3 else 0.0),
            )
            for row in rows
        ]


class RAGRetriever:
    """Context retriever using an embedding provider and vector store."""

    def __init__(
        self,
        documents: list[dict] | None = None,
        embedder: EmbeddingProvider | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.documents = documents if documents is not None else DEFAULT_DOCUMENTS
        self.embedder = embedder or HashingEmbedder()
        normalized_docs = [
            {
                "id": str(doc.get("id", f"doc-{index}")),
                "text": str(doc.get("text", "")),
                "source": str(doc.get("source", "unknown")),
            }
            for index, doc in enumerate(self.documents)
        ]
        self.documents = normalized_docs
        self.vector_store = vector_store if vector_store is not None else InMemoryVectorStore()
        vectors = self.embedder.embed([doc["text"] for doc in normalized_docs])
        self.vector_store.upsert(normalized_docs, vectors)

    def retrieve(self, query: str, top_k: int = 5) -> RetrievalResult:
        """Return the most relevant document chunks with citation metadata."""
        query_vector = self.embedder.embed([query])[0]
        top = self.vector_store.search(query_vector, top_k)
        citations: list[dict[str, Any]] = []
        for doc, score in top:
            citations.append(
                {
                    "id": str(doc.get("id")),
                    "text": str(doc.get("text", "")),
                    "source": str(doc.get("source", "unknown")),
                    "score": round(float(score), 6),
                }
            )
        return RetrievalResult(
            chunks=[item["text"] for item in citations],
            sources=[item["source"] for item in citations],
            scores=[item["score"] for item in citations],
            citations=citations,
        )


def verify_citations(
    content: str,
    result: RetrievalResult | None,
    require_at_least_one: bool = True,
) -> dict[str, Any]:
    """Verify that inline [doc-id] citations refer to retrieved chunks."""
    available = {str(item["id"]) for item in (result.citations if result else [])}
    cited = CITATION_RE.findall(content or "")
    unknown = sorted({cite for cite in cited if cite not in available})
    valid = not unknown and (bool(cited) or not require_at_least_one)
    return {
        "valid": valid,
        "cited": cited,
        "unknown": unknown,
        "available": sorted(available),
        "missing": bool(require_at_least_one and not cited),
    }
