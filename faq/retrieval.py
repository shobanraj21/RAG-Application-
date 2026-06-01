import re
import math
import asyncio

from config import (
    faq_log, TOP_K,
    EMBEDDING_BACKEND,
    _get_pg_table, _get_pg_pool, _get_pg_vector_dim,
    _get_local_embedding_model, _get_reranker, get_ollama_embedding,
)

# ──────────────────────────────────────────────
# Noise Filter
# ──────────────────────────────────────────────
_NOISE_PATTERNS = re.compile(r'^News\s*&\s*Press Releases', re.IGNORECASE)


def _is_noisy_chunk(text: str) -> bool:
    if bool(_NOISE_PATTERNS.match(text.strip())):
        return True
    text_lower = text.lower()
    if text_lower.startswith('cholamandalam securities') or text_lower.startswith('csec'):
        return True
    return False


# ──────────────────────────────────────────────
# Embedding
# ──────────────────────────────────────────────
async def get_embedding(text: str) -> list:
    if EMBEDDING_BACKEND == "ollama":
        embedding_list = await asyncio.to_thread(get_ollama_embedding, text)
    else:
        model = _get_local_embedding_model()
        embedding = await asyncio.to_thread(model.encode, text, normalize_embeddings=True)
        embedding_list = embedding.tolist()
    expected_dim = _get_pg_vector_dim()
    if expected_dim is not None and len(embedding_list) != expected_dim:
        raise ValueError(
            f"Embedding dimension mismatch: model returned {len(embedding_list)} "
            f"dimensions but table stores {expected_dim}."
        )
    return embedding_list


# ──────────────────────────────────────────────
# Semantic Retrieval
# ──────────────────────────────────────────────
def retrieve_semantic_chunks(query_embedding: list, top_k: int = TOP_K) -> list:
    table = _get_pg_table()
    pool = _get_pg_pool()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT chunk_text, url, 1 - (embedding <=> %s::vector) AS similarity, section
                FROM {table}
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_embedding, query_embedding, top_k),
            )
            rows = cur.fetchall()
        return [
            {"text": row[0], "url": row[1], "similarity": row[2], "section": row[3] or ""}
            for row in rows
            if row[2] > 0.2 and not _is_noisy_chunk(row[0])
        ]
    finally:
        pool.putconn(conn)


# ──────────────────────────────────────────────
# URL Retrieval  (used for ENUMERATE intent)
# Fetches ALL non-noisy chunks from a given URL,
# then reranks them against the search query so
# the LLM receives them in relevance order.
# ──────────────────────────────────────────────
def retrieve_url_chunks(url: str, query: str) -> list:
    table = _get_pg_table()
    pool = _get_pg_pool()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT chunk_text, url, section FROM {table} WHERE url = %s;",
                (url,)
            )
            rows = cur.fetchall()
        chunks = [
            {"text": row[0], "url": row[1], "section": row[2] or "", "similarity": 1.0}
            for row in rows
            if not _is_noisy_chunk(row[0])
        ]
    finally:
        pool.putconn(conn)

    if not chunks:
        return []

    # Rerank so the most relevant chunks come first
    reranker = _get_reranker()
    pairs = [(query, c["text"]) for c in chunks]
    scores = reranker.predict(pairs)
    for i, chunk in enumerate(chunks):
        chunk["rerank_score"] = float(scores[i])
    return sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)


# ──────────────────────────────────────────────
# BM25
# ──────────────────────────────────────────────
def _tokenize(text: str) -> list:
    from config import _get_nlp
    nlp = _get_nlp()
    doc = nlp(text.lower())
    return [token.lemma_ for token in doc if not token.is_punct and not token.is_space]


def _build_bm25_index(corpus: list) -> tuple:
    df = {}
    total_len = 0
    tokenized = []
    for doc in corpus:
        tokens = _tokenize(doc)
        tokenized.append(tokens)
        total_len += len(tokens)
        for t in set(tokens):
            df[t] = df.get(t, 0) + 1
    avgdl = total_len / max(len(corpus), 1)
    return tokenized, df, avgdl


def _bm25_score(query_tokens, doc_tokens, df, n_docs, avgdl, k1=1.5, b=0.75) -> float:
    score = 0.0
    dl = len(doc_tokens)
    tf_map = {}
    for t in doc_tokens:
        tf_map[t] = tf_map.get(t, 0) + 1
    for t in query_tokens:
        if t not in tf_map:
            continue
        tf = tf_map[t]
        idf = math.log((n_docs - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1)
        score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(avgdl, 1)))
    return score


def _bm25_rerank(query: str, chunks: list) -> list:
    if not chunks:
        return []
    corpus = [c["text"] for c in chunks]
    tokenized, df, avgdl = _build_bm25_index(corpus)
    query_tokens = _tokenize(query)
    n_docs = len(corpus)
    for i, doc_tokens in enumerate(tokenized):
        chunks[i]["bm25_score"] = _bm25_score(query_tokens, doc_tokens, df, n_docs, avgdl)
    return chunks


# ──────────────────────────────────────────────
# Cross-Encoder Reranker
# ──────────────────────────────────────────────
def rerank_with_cross_encoder(query: str, chunks: list, top_k: int) -> list:
    if not chunks:
        return []
    reranker = _get_reranker()
    pairs = [(query, c["text"]) for c in chunks]
    scores = reranker.predict(pairs)
    for i, chunk in enumerate(chunks):
        chunk["rerank_score"] = float(scores[i])
    ranked = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    return ranked[:top_k]


# ──────────────────────────────────────────────
# Merge + Rerank  (semantic → BM25 RRF → cross-encoder)
# ──────────────────────────────────────────────
def merge_and_rerank(semantic: list, query: str, limit: int = 8) -> list:
    if not semantic:
        return []

    # BM25 over the semantic candidates
    candidates = [dict(c) for c in semantic]
    candidates = _bm25_rerank(query, candidates)

    # RRF fusion: semantic rank + BM25 rank
    sem_rank  = {c["text"]: i for i, c in enumerate(semantic)}
    bm25_sorted = sorted(candidates, key=lambda c: c.get("bm25_score", 0), reverse=True)
    bm25_rank = {c["text"]: i for i, c in enumerate(bm25_sorted)}

    for c in candidates:
        t = c["text"]
        s = sem_rank.get(t, len(candidates))
        b = bm25_rank.get(t, len(candidates))
        c["rrf_score"] = (1 / (60 + s)) + (1 / (60 + b))

    fused = sorted(candidates, key=lambda c: c["rrf_score"], reverse=True)

    # Cross-encoder rerank on top-20 fused candidates
    top_candidates = fused[:min(20, len(fused))]
    return rerank_with_cross_encoder(query, top_candidates, top_k=limit)


# ──────────────────────────────────────────────
# Context Compression  (used by llm.py)
# ──────────────────────────────────────────────
def compress_chunk(chunk: dict, query: str) -> dict:
    sentences = re.split(r'(?<=[.!?])\s+', chunk["text"].strip())
    if len(sentences) <= 3:
        return chunk
    query_words = [w for w in query.lower().split() if len(w) > 3]
    section_words = [w.lower() for w in re.split(r'\W+', chunk.get("section", "")) if len(w) > 3]
    keywords = set(query_words + section_words)
    kept = [s for s in sentences if any(kw in s.lower() for kw in keywords)]
    if not kept:
        kept = sentences[:2]
    compressed = dict(chunk)
    compressed["text"] = " ".join(kept)
    return compressed
