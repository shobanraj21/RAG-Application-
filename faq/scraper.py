import os
import re
import json
import hashlib
from datetime import datetime
from urllib.parse import urljoin, urlparse
import psycopg2
import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright
from sentence_transformers import SentenceTransformer
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
PG_HOST     = os.getenv("PG_HOST")
PG_PORT     = os.getenv("PG_PORT")
PG_DB       = os.getenv("PG_DB")
PG_USER     = os.getenv("PG_USER")
PG_PASSWORD = os.getenv("PG_PASSWORD")
PG_TABLE    = os.getenv("PG_TABLE")

OLLAMA_URL        = os.getenv("OLLAMA_URL").rstrip("/")
EMBEDDING_MODEL   = os.getenv("EMBEDDING_MODEL")
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND").strip().lower()
LOCAL_EMBEDDING_MODEL_PATH = os.getenv("LOCAL_EMBEDDING_MODEL_PATH", "").strip()

SCRAPER_URLS  = [u.strip() for u in os.getenv("SCRAPER_URLS").split(",") if u.strip()]
FOOTER_BASE_URL = os.getenv("FOOTER_BASE_URL")
FOOTER_TOPICS   = [t.strip() for t in os.getenv("FOOTER_TOPICS").split(",") if t.strip()]

DEBUG_MODE = os.getenv("DEBUG_MODE").lower() == "true"
DEBUG_DIR  = os.getenv("DEBUG_DIR")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE"))

if DEBUG_MODE and not os.path.exists(DEBUG_DIR):
    os.makedirs(DEBUG_DIR)

_local_embedding_model = None


def _get_local_embedding_model() -> SentenceTransformer:
    global _local_embedding_model
    if _local_embedding_model is None:
        model_path = LOCAL_EMBEDDING_MODEL_PATH or EMBEDDING_MODEL
        _local_embedding_model = SentenceTransformer(model_path, local_files_only=True)
    return _local_embedding_model


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────
def _save_debug_file(filename: str, content):
    if not DEBUG_MODE:
        return
    filepath = os.path.join(DEBUG_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        if isinstance(content, (dict, list)):
            json.dump(content, f, indent=2, ensure_ascii=False)
        else:
            f.write(content)
    print(f"  ✓ Saved: {filename}")


def _url_hash(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:8]


def _is_scrapable_url(url: str, base_url: str) -> bool:
    parsed = urlparse(url)
    base_domain = urlparse(base_url).netloc
    if parsed.netloc and parsed.netloc != base_domain:
        return False
    if any(url.lower().endswith(ext) for ext in [".pdf", ".jpg", ".png", ".svg", ".mp4", ".zip"]):
        return False
    if url.startswith("#") or not url.startswith("http"):
        return False
    return True


# ──────────────────────────────────────────────
# Fetch + Clean + Markdown
# ──────────────────────────────────────────────
@retry(
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8)
)
def _fetch_url(url: str) -> str:
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(6000)
        html = page.content()
        browser.close()
        return html


def _clean_html(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript",
                     "svg", "iframe", "img", "picture", "form", "button",
                     "input", "select", "textarea", "aside"]):
        tag.decompose()
    for a in soup.find_all("a"):
        a.unwrap()
    for tag in soup.find_all(True):
        text = tag.get_text(separator=" ", strip=True)
        has_block_child = any(
            c.name in {"p", "ul", "ol", "li", "h1", "h2", "h3", "h4", "table", "div"}
            for c in tag.children if hasattr(c, "name")
        )
        if not has_block_child and len(text) < 60 and tag.name in {"div", "span", "section", "article"}:
            tag.unwrap()
    return str(soup)


def _html_to_markdown(html: str) -> str:
    content = md(html, heading_style="ATX")
    content = re.sub(r'!\[.*?\]\(.*?\)', '', content)
    content = re.sub(r'https?://\S+', '', content)
    content = re.sub(r'\n{3,}', '\n\n', content)
    # Promote list-wrapped headings: "* #### Name" -> "#### Name"
    content = re.sub(r'^\*\s+(#{1,6}\s+)', r'\1', content, flags=re.MULTILINE)
    # Promote plain "Mr./Ms./Mrs. Name (NN years)" lines into #### headings
    content = re.sub(
        r'^((?:Mr|Ms|Mrs|Dr)\. [A-Z][^\n]{3,60}\(\d{2} years\)[^\n]*)',
        r'#### \1',
        content, flags=re.MULTILINE
    )
    return content.strip()


# ──────────────────────────────────────────────
# Parsing — works for any page structure
# ──────────────────────────────────────────────
def _extract_faq_pairs(markdown: str) -> list:
    subsections = []
    for match in re.finditer(r'^\*\s+(.+\?)\s*\n((?:(?!\*\s).+\n?)*)', markdown, re.MULTILINE):
        question = match.group(1).strip()
        answer = re.sub(r'\s+', ' ', match.group(2).strip())
        if question and answer and len(answer) > 20:
            subsections.append({'level': 3, 'title': question, 'content': answer, 'subsections': []})

    for match in re.finditer(r'Q[:\.]?\s*(.+\?)\s*\n+A[:\.]?\s*(.+?)(?=\nQ[:\.]?|\Z)', markdown, re.DOTALL | re.MULTILINE):
        question = match.group(1).strip()
        answer = re.sub(r'\s+', ' ', match.group(2).strip())
        if question and answer and len(answer) > 20:
            subsections.append({'level': 3, 'title': question, 'content': answer, 'subsections': []})
    return subsections


def _extract_plain_paragraphs(markdown: str) -> str:
    paragraphs = []
    for line in markdown.split('\n'):
        stripped = line.strip()
        if re.match(r'^#+\s', stripped):
            continue
        if re.match(r'^\*\s+\S.{0,40}$', stripped) and not re.search(r'[.!?:]', stripped):
            continue
        if len(stripped) > 40:
            paragraphs.append(stripped)
    return ' '.join(paragraphs)


def _parse_sections(markdown: str) -> list:
    markdown = re.sub(r'!\[.*?\]\(.*?\)', '', markdown)
    markdown = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', markdown)
    markdown = re.sub(r'https?://\S+', '', markdown)
    markdown = re.sub(r'\n{3,}', '\n\n', markdown)

    lines = markdown.split('\n')
    sections, current_h2, current_h3, current_h4, buffer = [], None, None, None, []

    def flush(target):
        if buffer and target is not None:
            text = ' '.join(' '.join(buffer).split())
            text = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', text)
            if text:
                target['content'] = (target.get('content', '') + ' ' + text).strip()
        buffer.clear()

    current_h4 = None

    for line in lines:
        stripped = line.strip()
        h1 = re.match(r'^#\s+(.+)$', stripped)
        h2 = re.match(r'^##\s+(.+)$', stripped)
        h3 = re.match(r'^###\s+(.+)$', stripped)
        h4 = re.match(r'^####\s+(.+)$', stripped)

        if (h2 or h1) and not stripped.startswith('###'):
            flush(current_h4 if current_h4 else current_h3 if current_h3 else current_h2)
            title = (h2 or h1).group(1).strip()
            current_h2 = {'level': 2, 'title': title, 'content': '', 'subsections': []}
            current_h3 = None
            current_h4 = None
            sections.append(current_h2)
        elif h3 and not stripped.startswith('####'):
            flush(current_h4 if current_h4 else current_h3 if current_h3 else current_h2)
            title = h3.group(1).strip()
            if re.match(r'^[\d,\.₹\+\s]{1,25}$', title) and not re.search(r'[a-zA-Z]', title):
                # Number-only heading - skip the heading but keep following text in current section
                current_h4 = None
                continue
            current_h3 = {'level': 3, 'title': title, 'content': '', 'subsections': []}
            current_h4 = None
            if current_h2:
                current_h2['subsections'].append(current_h3)
        elif h4:
            flush(current_h4 if current_h4 else current_h3 if current_h3 else current_h2)
            title = h4.group(1).strip()
            # Strip markdown bold/italic from name
            title = re.sub(r'\*{1,2}([^*]+)\*{1,2}', r'\1', title).strip()
            if not title:
                continue
            current_h4 = {'level': 4, 'title': title, 'content': '', 'subsections': []}
            parent = current_h3 if current_h3 else current_h2
            if parent:
                parent['subsections'].append(current_h4)
        else:
            if stripped:
                buffer.append(stripped)

    flush(current_h4 if current_h4 else current_h3 if current_h3 else current_h2)

    # Type 2: FAQ pairs
    faq_sections = _extract_faq_pairs(markdown)
    if faq_sections:
        sections.append({'level': 2, 'title': 'FAQs', 'content': '', 'subsections': faq_sections})

    # Type 3: Plain paragraph fallback
    if not sections:
        plain = _extract_plain_paragraphs(markdown)
        if plain:
            sections.append({'level': 2, 'title': 'Content', 'content': plain, 'subsections': []})

    def has_content(s):
        return s.get('content', '').strip() or any(sub.get('content', '').strip() for sub in s.get('subsections', []))

    return [s for s in sections if has_content(s)]


def _sections_to_chunks(sections: list, url: str, topic: str = "", link_text: str = "") -> list:
    chunks, seen = [], set()

    def process(section, parent_title=""):
        title = section.get("title", "")
        content = section.get("content", "")
        full_title = f"{parent_title} > {title}" if parent_title else title

        if content:
            full_text = f"{full_title}: {content}" if full_title else content
            words = full_text.split()
            current = ""
            for word in words:
                candidate = f"{current} {word}".strip()
                if len(candidate) > CHUNK_SIZE:
                    if current and current not in seen:
                        seen.add(current)
                        chunks.append({"url": url, "text": current, "section": full_title,
                                       "topic": topic, "link_text": link_text})
                    current = word
                else:
                    current = candidate
            if current and current not in seen:
                seen.add(current)
                chunks.append({"url": url, "text": current, "section": full_title,
                               "topic": topic, "link_text": link_text})

        for sub in section.get("subsections", []):
            process(sub, full_title)

    for s in sections:
        process(s)
    return chunks


# ──────────────────────────────────────────────
# Scrape a URL
# ──────────────────────────────────────────────
def scrape_page(url: str, topic: str = "", link_text: str = "") -> list:
    print(f"\n  🔗 Scraping: {url}")
    try:
        html = _fetch_url(url)
        _save_debug_file(f"raw_{_url_hash(url)}.html", html)

        clean = _clean_html(html)
        markdown = _html_to_markdown(clean)
        _save_debug_file(f"page_{_url_hash(url)}.md", markdown)

        sections = _parse_sections(markdown)
        _save_debug_file(f"extracted_{_url_hash(url)}.json", sections)

        chunks = _sections_to_chunks(sections, url, topic, link_text)
        _save_debug_file(f"chunks_{_url_hash(url)}.json", chunks)

        print(f"     ✓ {len(chunks)} chunks")
        return chunks
    except Exception as e:
        print(f"     ✗ Error: {e}")
        return []


# ──────────────────────────────────────────────
# Footer scraping
# ──────────────────────────────────────────────
def scrape_footer_topics(base_url: str, wanted_topics: list) -> list:
    print(f"\n📋 Extracting footer from: {base_url}")
    html = _fetch_url(base_url)
    soup = BeautifulSoup(html, "html.parser")

    footer = soup.find("footer")
    if not footer:
        print("  ✗ No <footer> tag found")
        return []

    # Extract all topics and their links from footer
    all_topics = {}
    heading_tags = {'h2', 'h3', 'h4', 'h5', 'strong', 'b'}
    for container in footer.find_all(True):
        if container.name not in heading_tags:
            continue
        topic_name = container.get_text(strip=True)
        if not topic_name or len(topic_name) > 60:
            continue
        links = []
        for sibling in container.find_next_siblings():
            if sibling.name in heading_tags:
                break
            for a in (sibling.find_all('a') if sibling.name != 'a' else [sibling]):
                href = a.get('href', '').strip()
                text = a.get_text(strip=True)
                if href and text:
                    links.append({'text': text, 'url': urljoin(base_url, href)})
        if links:
            all_topics[topic_name] = links

    _save_debug_file("footer_all_topics.json", all_topics)
    print(f"  ✓ Found topics: {list(all_topics.keys())}")

    missing = [t for t in wanted_topics if t not in all_topics]
    if missing:
        print(f"  ⚠ Topics not found: {missing}")

    all_chunks = []
    seen_urls = set()

    for topic in wanted_topics:
        if topic not in all_topics:
            continue
        links = all_topics[topic]
        print(f"\n  📂 Topic: {topic} ({len(links)} links)")
        for link in links:
            url = link["url"]
            if url in seen_urls or not _is_scrapable_url(url, base_url):
                continue
            seen_urls.add(url)
            chunks = scrape_page(url, topic=topic, link_text=link["text"])
            all_chunks.extend(chunks)

    return all_chunks


# ──────────────────────────────────────────────
# Embeddings + Storage
# ──────────────────────────────────────────────
@retry(
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8)
)
def _get_embedding(text: str) -> list:
    if EMBEDDING_BACKEND == "local_hf":
        model = _get_local_embedding_model()
        return model.encode(text, normalize_embeddings=True).tolist()

    response = httpx.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBEDDING_MODEL, "prompt": text},
        timeout=httpx.Timeout(300.0, read=300.0, connect=30.0),
    )
    response.raise_for_status()
    return response.json()["embedding"]


def store_embeddings(all_chunks: list):
    print(f"\n💾 Storing {len(all_chunks)} chunks...\n")
    conn = psycopg2.connect(host=PG_HOST, port=PG_PORT, dbname=PG_DB, user=PG_USER, password=PG_PASSWORD)
    cur = conn.cursor()

    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute(f"DROP TABLE IF EXISTS {PG_TABLE};")
    conn.commit()
    cur.execute(f"""
        CREATE TABLE {PG_TABLE} (
            id SERIAL PRIMARY KEY,
            url TEXT,
            chunk_text TEXT,
            section TEXT,
            topic TEXT,
            link_text TEXT,
            embedding vector(1024)
        );
    """)
    cur.execute(f"TRUNCATE TABLE {PG_TABLE} RESTART IDENTITY;")
    conn.commit()

    for i, chunk in enumerate(all_chunks, 1):
        embedding = _get_embedding(chunk["text"])
        cur.execute(
            f"INSERT INTO {PG_TABLE} (url, chunk_text, section, topic, link_text, embedding) VALUES (%s, %s, %s, %s, %s, %s)",
            (chunk["url"], chunk["text"], chunk.get("section", ""),
             chunk.get("topic", ""), chunk.get("link_text", ""), embedding)
        )
        if i % 5 == 0 or i == len(all_chunks):
            conn.commit()
            print(f"  [{i}/{len(all_chunks)}] stored")

    cur.close()
    conn.close()
    print("✓ All chunks stored!")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def run():

    print("SCRAPER")

    all_chunks = []
    seen_texts = set()

    def add_chunks(chunks):
        for chunk in chunks:
            if chunk["text"] not in seen_texts:
                seen_texts.add(chunk["text"])
                all_chunks.append(chunk)

    # Mode 1: Scrape direct URLs
    if SCRAPER_URLS:
        print(f"\n📄 Scraping {len(SCRAPER_URLS)} direct URL(s)...")
        for url in SCRAPER_URLS:
            add_chunks(scrape_page(url))

    # Mode 2: Scrape footer topics
    if FOOTER_BASE_URL and FOOTER_TOPICS:
        print(f"\n🔗 Scraping footer topics: {FOOTER_TOPICS}")
        add_chunks(scrape_footer_topics(FOOTER_BASE_URL, FOOTER_TOPICS))

    if not all_chunks:
        print("\n⚠ No chunks extracted. Check SCRAPER_URLS or FOOTER_BASE_URL in .env")
        return

    print(f"\nTotal unique chunks: {len(all_chunks)}")
    _save_debug_file(f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json", {
        "timestamp": datetime.now().isoformat(),
        "total_chunks": len(all_chunks),
        "scraper_urls": SCRAPER_URLS,
        "footer_base_url": FOOTER_BASE_URL,
        "footer_topics": FOOTER_TOPICS,
        "table": PG_TABLE,
        "embedding_model": EMBEDDING_MODEL,
    })

    store_embeddings(all_chunks)

    print("SCRAPING COMPLETE!")


if __name__ == "__main__":
    run()
