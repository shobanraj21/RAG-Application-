import os
import re
import logging
import logging.handlers
import psycopg2
import psycopg2.pool
import spacy
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"), override=True)

# ──────────────────────────────────────────────
# Logger
# ──────────────────────────────────────────────
def _setup_faq_logger() -> logging.Logger:
    logger = logging.getLogger("faq_agent")
    if logger.handlers:
        return logger
    log_dir = os.path.join(os.path.dirname(__file__), "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "faq_agent.log")
    handler = logging.handlers.TimedRotatingFileHandler(log_path, when="midnight", backupCount=7, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    logger.propagate = False
    return logger

faq_log = _setup_faq_logger()

# ──────────────────────────────────────────────
# Env Config
# ──────────────────────────────────────────────
PG_HOST      = os.getenv("PG_HOST")
PG_PORT      = os.getenv("PG_PORT")
PG_DB        = os.getenv("PG_DB")
PG_USER      = os.getenv("PG_USER")
PG_PASSWORD  = os.getenv("PG_PASSWORD")
PG_TABLE     = os.getenv("PG_TABLE", "faq_embeddings")

EMBEDDING_MODEL            = os.getenv("EMBEDDING_MODEL")
EMBEDDING_BACKEND          = os.getenv("EMBEDDING_BACKEND")
OLLAMA_URL                 = os.getenv("OLLAMA_URL").rstrip("/")
OLLAMA_LLM_MODEL           = os.getenv("OLLAMA_LLM_MODEL").strip()
OLLAMA_HELPER_MODEL        = os.getenv("OLLAMA_HELPER_MODEL").strip()
GEMINI_API_KEY             = os.getenv("GEMINI_API_KEY").strip()
GEMINI_MODEL               = os.getenv("GEMINI_MODEL").strip()
LOCAL_EMBEDDING_MODEL_PATH = os.getenv("LOCAL_EMBEDDING_MODEL_PATH").strip()
RERANKER_MODEL             = os.getenv("RERANKER_MODEL", "D:/AI/Agent/ms-marco-reranker")
TOP_K                      = int(os.getenv("TOP_K"))
HISTORY_MAX_TOKENS         = int(os.getenv("HISTORY_MAX_TOKENS"))
CHATBOT_NAME               = os.getenv("CHATBOT_NAME")
COMPANY_NAME               = os.getenv("COMPANY_NAME")
CONTACT_INFO               = os.getenv("CONTACT_INFO", "Toll Free: 1800 102 4565 / 1800 123 4565 | Email: customercare@chola.murugappa.com | Mon-Sat 9AM-7PM | www.cholamandalam.com")

# ──────────────────────────────────────────────
# Singletons
# ──────────────────────────────────────────────
_pg_pool: psycopg2.pool.ThreadedConnectionPool | None = None
_pg_vector_dim: int | None = None
_local_embedding_model = None
_reranker_model = None
_nlp = None


def _get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return _nlp


def _get_pg_table() -> str:
    table = (PG_TABLE or "").strip()
    if not table:
        raise ValueError("PG_TABLE is not configured.")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
        raise ValueError(f"Invalid PG_TABLE value: {table!r}")
    return table


def _get_pg_pool() -> psycopg2.pool.ThreadedConnectionPool:
    global _pg_pool
    if _pg_pool is None:
        _pg_pool = psycopg2.pool.ThreadedConnectionPool(
            minconn=1, maxconn=10,
            host=PG_HOST, port=PG_PORT,
            dbname=PG_DB, user=PG_USER, password=PG_PASSWORD,
        )
    return _pg_pool


def _get_pg_vector_dim() -> int | None:
    global _pg_vector_dim
    if _pg_vector_dim is not None:
        return _pg_vector_dim
    table = _get_pg_table()
    pool = _get_pg_pool()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT vector_dims(embedding) FROM {table} WHERE embedding IS NOT NULL LIMIT 1;")
            row = cur.fetchone()
            _pg_vector_dim = row[0] if row and row[0] else None
    finally:
        pool.putconn(conn)
    return _pg_vector_dim


def _get_local_embedding_model() -> SentenceTransformer:
    global _local_embedding_model
    if _local_embedding_model is None:
        model_path = LOCAL_EMBEDDING_MODEL_PATH or EMBEDDING_MODEL
        _local_embedding_model = SentenceTransformer(model_path, local_files_only=True)
    return _local_embedding_model


def get_ollama_embedding(text: str) -> list:
    import requests as _requests
    response = _requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBEDDING_MODEL, "prompt": text},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def _get_reranker() -> CrossEncoder:
    global _reranker_model
    if _reranker_model is None:
        import ssl
        os.environ["CURL_CA_BUNDLE"] = ""
        os.environ["REQUESTS_CA_BUNDLE"] = ""
        ssl._create_default_https_context = ssl._create_unverified_context
        _reranker_model = CrossEncoder(RERANKER_MODEL)
    return _reranker_model


def _summarize_message_for_log(content: str, limit: int = 160) -> str:
    compact = re.sub(r"\s+", " ", (content or "")).strip()
    return compact if len(compact) <= limit else compact[:limit] + "..."


def _normalize_history(history: list) -> list:
    normalized = []
    for msg in (history or []):
        role    = msg.get('role') or ('user' if msg.get('isUser') else 'assistant')
        content = msg.get('content') or msg.get('message', '')
        if role in ('user', 'assistant') and content:
            normalized.append({'role': role, 'content': content})
    return normalized


def _last_user_message(history: list) -> str | None:
    for msg in reversed(history or []):
        role = msg.get('role') or ('user' if msg.get('isUser') else 'assistant')
        content = msg.get('content') or msg.get('message', '')
        if role == 'user' and content:
            return content
    return None


def save_message(session_id: str, role: str, message: str) -> None:
    pool = _get_pg_pool()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chat_history (session_id, role, message) VALUES (%s, %s, %s)",
                (session_id, role, message),
            )
            conn.commit()
    except Exception as e:
        print(f"Error saving message: {e}")
    finally:
        pool.putconn(conn)


def _extract_keywords(query: str) -> list:
    nlp = _get_nlp()
    doc = nlp(query.lower())
    return list(dict.fromkeys(
        token.lemma_
        for token in doc
        if not token.is_stop      # remove what, are, the, for
        and not token.is_punct    # remove . , ! ?
        and not token.is_space    # remove whitespace
        and token.is_alpha        # remove loan?, rate.
        and len(token.lemma_) >= 3  # remove "is", "a"
    ))
