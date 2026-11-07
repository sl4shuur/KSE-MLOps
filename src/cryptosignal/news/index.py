"""Corpus to chunks to embeddings to a pgvector table, and nearest-chunk search."""

import hashlib
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql
from pydantic import AwareDatetime, BaseModel
from sentence_transformers import SentenceTransformer

from cryptosignal.config import Config
from cryptosignal.news.sources import FileNewsSource, NewsItem

TABLE = sql.Identifier("news_chunks")


class Chunk(BaseModel):
    doc_id: str
    index: int
    text: str
    published_at: AwareDatetime


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def chunk_item(item: NewsItem, size: int, overlap: int) -> list[Chunk]:
    """Split title and text into word windows of `size` that share `overlap` words."""
    words = f"{item.title}. {item.text}".split()
    starts = range(0, max(len(words) - overlap, 1), size - overlap)
    return [
        Chunk(
            doc_id=item.id,
            index=number,
            text=" ".join(words[start : start + size]),
            published_at=item.published_at,
        )
        for number, start in enumerate(starts)
    ]


@lru_cache
def load_embedder(name: str) -> SentenceTransformer:
    # https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2#usage-sentence-transformers
    return SentenceTransformer(name, device="cpu")


def embed(config: Config, texts: list[str]) -> np.ndarray:
    return np.asarray(load_embedder(config.news.embedding_model).encode(texts))


def connect_vectors(config: Config) -> psycopg.Connection:
    """Open the warehouse with pgvector enabled: https://github.com/pgvector/pgvector-python#psycopg-3"""
    connection = psycopg.connect(config.warehouse.url)

    # https://github.com/pgvector/pgvector#getting-started
    connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(connection)
    return connection


def rebuild_index(config: Config, corpus: Path) -> tuple[int, int]:
    """Replace the index with `corpus`; return the document and chunk counts."""
    items = FileNewsSource(corpus).fetch()
    chunks = [
        chunk
        for item in items
        for chunk in chunk_item(item, config.news.chunk_size, config.news.chunk_overlap)
    ]
    vectors = embed(config, [chunk.text for chunk in chunks])
    corpus_hash = file_sha256(corpus)
    with connect_vectors(config) as connection, connection.cursor() as cursor:
        cursor.execute(sql.SQL("DROP TABLE IF EXISTS {}").format(TABLE))
        cursor.execute(
            sql.SQL(
                "CREATE TABLE {} (doc_id text NOT NULL, chunk_index int NOT NULL, "
                "text text NOT NULL, published_at timestamptz NOT NULL, "
                "corpus_sha256 text NOT NULL, embedding vector({}) NOT NULL, "
                "PRIMARY KEY (doc_id, chunk_index))"
            ).format(TABLE, sql.Literal(config.news.embedding_dimensions))
        )
        cursor.executemany(
            sql.SQL("INSERT INTO {} VALUES (%s, %s, %s, %s, %s, %s)").format(TABLE),
            [
                (c.doc_id, c.index, c.text, c.published_at, corpus_hash, Vector(vector))
                for c, vector in zip(chunks, vectors, strict=True)
            ],
        )
    return len(items), len(chunks)


def index_corpus_hash(config: Config) -> str | None:
    with connect_vectors(config) as connection:
        query = sql.SQL("SELECT min(corpus_sha256) FROM {}").format(TABLE)
        row = connection.execute(query).fetchone()
    return None if row is None else row[0]


def search(config: Config, question: str, as_of: datetime, top_k: int) -> list[Chunk]:
    """Nearest chunks by cosine distance among items published before `as_of`."""
    if top_k == 0:
        return []
    vector = Vector(embed(config, [question])[0])
    with connect_vectors(config) as connection:
        # Cosine distance operator: https://github.com/pgvector/pgvector#querying
        query = sql.SQL(
            "SELECT doc_id, chunk_index, text, published_at FROM {} "
            "WHERE published_at < %s ORDER BY embedding <=> %s LIMIT %s"
        ).format(TABLE)
        rows = connection.execute(query, (as_of, vector, top_k)).fetchall()
    return [Chunk(doc_id=r[0], index=r[1], text=r[2], published_at=r[3]) for r in rows]
