#!/usr/bin/env python3
"""
Self-hosted RAG: PostgreSQL + pgvector + Ollama. No API keys, no telemetry.

Usage:
  python rag.py init                    # create schema + HNSW index
  python rag.py ingest <dir>            # embed and store .md/.txt files
  python rag.py query "<question>"      # retrieve top-k + generate answer
  python rag.py stats                   # corpus + index stats
"""
import argparse
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import ollama
import psycopg
from pgvector.psycopg import register_vector

DB_DSN = os.environ.get("RAG_DSN", "postgresql:///rag")
EMBED_MODEL = os.environ.get("RAG_EMBED", "nomic-embed-text")
EMBED_DIM = int(os.environ.get("RAG_EMBED_DIM", "768"))
CHAT_MODEL = os.environ.get("RAG_CHAT", "llama3.1:8b")
CHUNK_TOKENS = int(os.environ.get("RAG_CHUNK_TOKENS", "800"))
CHUNK_OVERLAP = int(os.environ.get("RAG_OVERLAP", "100"))
TOP_K = int(os.environ.get("RAG_TOP_K", "5"))
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

oclient = ollama.Client(host=OLLAMA_HOST)

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    source      TEXT NOT NULL UNIQUE,
    title       TEXT,
    sha256      TEXT NOT NULL,
    bytes       INTEGER NOT NULL,
    ingested_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_idx   INTEGER NOT NULL,
    content     TEXT NOT NULL,
    tokens      INTEGER NOT NULL,
    embedding   vector(768) NOT NULL,
    content_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    UNIQUE (document_id, chunk_idx)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS chunks_content_tsv_gin
    ON chunks USING gin (content_tsv);
"""


def db():
    c = psycopg.connect(DB_DSN, autocommit=False)
    register_vector(c)
    return c


def cmd_init():
    with db() as c, c.cursor() as cur:
        cur.execute(SCHEMA)
        c.commit()
    print("schema ready")


# --- chunking ----------------------------------------------------------------

TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def tokens(text):
    return len(TOKEN_RE.findall(text))


def split_text(text, target=CHUNK_TOKENS, overlap=CHUNK_OVERLAP):
    """Recursive split: paragraphs first, sentences if a paragraph is too big."""
    paras = re.split(r"\n\s*\n", text)
    out, buf, buf_tokens = [], [], 0
    for p in paras:
        pt = tokens(p)
        if buf_tokens + pt <= target:
            buf.append(p)
            buf_tokens += pt
            continue
        if buf:
            out.append("\n\n".join(buf))
        if pt > target:
            sents = re.split(r"(?<=[.!?])\s+", p)
            sb, st = [], 0
            for s in sents:
                sti = tokens(s)
                if st + sti > target and sb:
                    out.append(" ".join(sb))
                    sb, st = [], 0
                sb.append(s)
                st += sti
            if sb:
                out.append(" ".join(sb))
            buf, buf_tokens = [], 0
        else:
            buf, buf_tokens = [p], pt
    if buf:
        out.append("\n\n".join(buf))

    if overlap and len(out) > 1:
        bridged = [out[0]]
        for prev, cur in zip(out, out[1:]):
            tail = " ".join(TOKEN_RE.findall(prev)[-overlap:])
            bridged.append(tail + " " + cur)
        return bridged
    return out


# --- embedding ---------------------------------------------------------------

def embed(texts):
    out = []
    for t in texts:
        r = oclient.embed(model=EMBED_MODEL, input=t)
        out.append(r["embeddings"][0])
    return out


# --- ingest ------------------------------------------------------------------

def cmd_ingest(directory):
    found = list(Path(directory).rglob("*.md")) + list(Path(directory).rglob("*.txt"))
    # Skip macOS AppleDouble shadow files and hidden files.
    files = sorted(p for p in found if not p.name.startswith("."))
    print(f"scanning {directory}: {len(files)} files")
    t0 = time.time()
    n_chunks = 0
    n_tokens = 0
    with db() as c, c.cursor() as cur:
        for i, fp in enumerate(files, 1):
            data = fp.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            source = str(fp.resolve())
            title = fp.stem.replace("-", " ").title()
            cur.execute("SELECT id, sha256 FROM documents WHERE source = %s", (source,))
            row = cur.fetchone()
            if row and row[1] == sha:
                continue
            if row:
                cur.execute("DELETE FROM documents WHERE id = %s", (row[0],))
            cur.execute(
                "INSERT INTO documents (source, title, sha256, bytes) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (source, title, sha, len(data)),
            )
            doc_id = cur.fetchone()[0]
            text = data.decode("utf-8", "replace").replace("\x00", "")
            chs = split_text(text)
            embs = embed(chs)
            rows = [
                (doc_id, idx, ck, tokens(ck), emb)
                for idx, (ck, emb) in enumerate(zip(chs, embs))
            ]
            cur.executemany(
                "INSERT INTO chunks (document_id, chunk_idx, content, tokens, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                rows,
            )
            n_chunks += len(rows)
            n_tokens += sum(r[3] for r in rows)
            if i % 5 == 0 or i == len(files):
                print(f"  [{i}/{len(files)}] {fp.name}  ({len(rows)} chunks)")
        c.commit()
    dt = time.time() - t0
    print(
        f"\ningest done: {n_chunks} chunks, ~{n_tokens} tokens in {dt:.1f}s "
        f"({n_chunks / max(dt, 0.001):.1f} chunks/s)"
    )


# --- query -------------------------------------------------------------------

def retrieve(question, k=TOP_K, candidates=20, rrf_k=60):
    """
    Hybrid retrieval with Reciprocal Rank Fusion.

    Pulls top-`candidates` by cosine similarity and top-`candidates` by
    full-text rank, fuses ranks via RRF: score = sum(1 / (rrf_k + rank)).
    Pure vector search alone misses lexical matches (e.g. product names,
    flag tokens); pure full-text alone misses paraphrased queries. RRF is
    the simplest robust combiner that needs no score normalisation.
    """
    qe = embed([question])[0]
    with db() as c, c.cursor() as cur:
        cur.execute(
            """
            WITH vec AS (
                SELECT c.id,
                       ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector) AS r,
                       c.embedding <=> %s::vector AS distance
                FROM chunks c
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
            ),
            fts AS (
                SELECT c.id,
                       ROW_NUMBER() OVER (
                           ORDER BY ts_rank_cd(c.content_tsv, plainto_tsquery('english', %s)) DESC
                       ) AS r,
                       ts_rank_cd(c.content_tsv, plainto_tsquery('english', %s)) AS rank
                FROM chunks c
                WHERE c.content_tsv @@ plainto_tsquery('english', %s)
                ORDER BY rank DESC
                LIMIT %s
            ),
            fused AS (
                SELECT id,
                       SUM(score) AS rrf_score
                FROM (
                    SELECT id, 1.0 / (%s + r) AS score FROM vec
                    UNION ALL
                    SELECT id, 1.0 / (%s + r) AS score FROM fts
                ) u
                GROUP BY id
            )
            SELECT d.title, d.source, c.content,
                   COALESCE(v.distance, NULL)::double precision AS cosine_distance,
                   f.rrf_score
            FROM fused f
            JOIN chunks c ON c.id = f.id
            JOIN documents d ON d.id = c.document_id
            LEFT JOIN vec v ON v.id = f.id
            ORDER BY f.rrf_score DESC
            LIMIT %s
            """,
            (qe, qe, qe, candidates, question, question, question, candidates, rrf_k, rrf_k, k),
        )
        return cur.fetchall()


def cmd_query(question):
    t0 = time.time()
    hits = retrieve(question)
    t_retrieve = (time.time() - t0) * 1000

    parts = []
    sources = []
    for i, (title, source, content, dist, rrf) in enumerate(hits, 1):
        sources.append((i, title, source, dist, rrf))
        parts.append(f"[{i}] from {title}:\n{content}")
    context = "\n\n".join(parts)

    system = (
        "You answer technical questions strictly from the provided context. Rules:\n"
        "1. Only state facts that appear in the context. Never invent commands, "
        "version numbers, file paths, or library names.\n"
        "2. Quote command lines verbatim from the context. Do not paraphrase code.\n"
        "3. After every fact you state, cite the source number in brackets like [1].\n"
        "4. If the context does not contain the answer, reply exactly: "
        '"The provided context does not answer this question." Then stop.\n'
        "5. Do not add unrelated information from other context blocks.\n"
        "6. Do not give multi-part answers covering things the user did not ask."
    )
    prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    print(f"\n=== Question\n{question}")
    print(f"\n=== Retrieved {len(hits)} chunks in {t_retrieve:.0f}ms (hybrid RRF)")
    for i, title, source, dist, rrf in sources:
        d = f"{dist:.3f}" if dist is not None else "  -  "
        print(f"  [{i}] {title}  rrf={rrf:.4f}  cosine={d}")

    print("\n=== Answer")
    t1 = time.time()
    n_chunks = 0
    n_chars = 0
    for chunk in oclient.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        options={"temperature": 0.1, "num_ctx": 8192},
        stream=True,
    ):
        text = chunk["message"]["content"]
        sys.stdout.write(text)
        sys.stdout.flush()
        n_chunks += 1
        n_chars += len(text)
    print()
    t_gen = time.time() - t1
    print(
        f"\n=== Timings\nretrieve: {t_retrieve:.0f}ms  "
        f"generate: {t_gen:.2f}s  ({n_chunks} stream chunks, {n_chars} chars, "
        f"{n_chars / max(t_gen, 0.001):.0f} char/s)"
    )


def cmd_stats():
    with db() as c, c.cursor() as cur:
        cur.execute("SELECT COUNT(*), COALESCE(SUM(bytes), 0) FROM documents")
        n_docs, doc_bytes = cur.fetchone()
        cur.execute("SELECT COUNT(*), COALESCE(SUM(tokens), 0) FROM chunks")
        n_chunks, n_tokens = cur.fetchone()
        cur.execute("SELECT pg_size_pretty(pg_total_relation_size('chunks'))")
        chunks_size = cur.fetchone()[0]
        cur.execute("SELECT pg_size_pretty(pg_total_relation_size('chunks_embedding_hnsw'))")
        idx_size = cur.fetchone()[0]
    print(f"documents: {n_docs:>5}   total: {doc_bytes / 1024:.1f} KB")
    print(f"chunks:    {n_chunks:>5}   tokens: {n_tokens}")
    print(f"chunks table:   {chunks_size}")
    print(f"hnsw index:     {idx_size}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("init")
    pi = sp.add_parser("ingest")
    pi.add_argument("path")
    pq = sp.add_parser("query")
    pq.add_argument("question", nargs="+")
    sp.add_parser("stats")
    args = p.parse_args()

    if args.cmd == "init":
        cmd_init()
    elif args.cmd == "ingest":
        cmd_ingest(args.path)
    elif args.cmd == "query":
        cmd_query(" ".join(args.question))
    elif args.cmd == "stats":
        cmd_stats()


if __name__ == "__main__":
    main()
