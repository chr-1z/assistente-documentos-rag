"""Base de conhecimento: SQLite guarda trechos, metadados e vetores.

A busca compara a pergunta com todos os trechos (força bruta). Para alguns
milhares de trechos isso é simples e rápido; com volume maior, a troca por um
índice vetorial (pgvector, FAISS) fica restrita a este arquivo.
"""
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..models import REVIEW_BELOW, Chunk, IngestResult, SearchHit

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, embedding_model TEXT NOT NULL,
    pages INTEGER NOT NULL, ocr_pages INTEGER NOT NULL, chunks INTEGER NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL, text TEXT NOT NULL, source TEXT NOT NULL,
    ocr_confidence REAL, embedding BLOB NOT NULL
);
"""


class KnowledgeStore:
    def __init__(self, db_path: Path):
        self._path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self._path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:  # confirma no sucesso, desfaz em caso de erro
                yield db
        finally:
            db.close()

    def get(self, document_id: str, embedding_model: str) -> IngestResult | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM documents WHERE id = ? AND embedding_model = ?",
                (document_id, embedding_model),
            ).fetchone()
        if row is None:
            return None
        return IngestResult(
            row["id"], row["name"], row["pages"], row["ocr_pages"], row["chunks"], from_cache=True
        )

    def save(self, doc: IngestResult, model: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Grava documento e trechos juntos: ou entra tudo, ou nada."""
        with self._connect() as db:
            db.execute("DELETE FROM documents WHERE id = ?", (doc.document_id,))
            db.execute(
                "INSERT INTO documents (id, name, embedding_model, pages, ocr_pages, chunks) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (doc.document_id, doc.name, model, doc.pages, doc.ocr_pages, doc.chunks),
            )
            db.executemany(
                "INSERT INTO chunks (document_id, page, text, source, ocr_confidence, embedding) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (c.document_id, c.page, c.text, c.source, c.ocr_confidence,
                     np.asarray(v, dtype=np.float32).tobytes())
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    def list_documents(self) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, name, pages, ocr_pages, chunks, "
                "(SELECT COUNT(DISTINCT page) FROM chunks c WHERE c.document_id = d.id "
                " AND ocr_confidence < ?) AS review_pages "
                "FROM documents d ORDER BY created_at, name",
                (REVIEW_BELOW,),
            ).fetchall()
        return [dict(r) for r in rows]

    def other_versions(self, doc: IngestResult) -> list[str]:
        """Outros documentos com o mesmo nome."""
        with self._connect() as db:
            rows = db.execute("SELECT id FROM documents WHERE name = ? AND id <> ?", (doc.name, doc.document_id))
            return [r["id"] for r in rows]

    def delete(self, document_id: str) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount > 0

    def search(self, query: np.ndarray, model: str, top_k: int, min_score: float) -> list[SearchHit]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT c.*, d.name FROM chunks c JOIN documents d ON d.id = c.document_id "
                "WHERE d.embedding_model = ?",  # vetores de modelos diferentes não se comparam
                (model,),
            ).fetchall()
        if not rows:
            return []

        matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        scores = matrix @ query
        best = np.argsort(scores)[::-1][:top_k]
        return [
            SearchHit(
                Chunk(r["document_id"], r["name"], r["page"], r["text"], r["source"], r["ocr_confidence"]),
                round(float(scores[i]), 3),
            )
            for i in best
            if scores[i] >= min_score
            for r in [rows[i]]
        ]
