import asyncio
import time

from config import (
    faq_log, TOP_K,
    _normalize_history, _summarize_message_for_log, save_message,
)
from retrieval import (
    get_embedding, retrieve_semantic_chunks, retrieve_url_chunks,
    merge_and_rerank,
)
from llm import rewrite_query, generate_answer
from token_debug import (
    estimate_token_count, history_token_stats, print_and_log_history_debug,
)


async def invoke_faq_agent(
    query: str,
    session_id: str = None,
    history: list = None,
) -> dict:
    try:
        faq_log.info("=" * 100)
        faq_log.info(f"[SESSION: {session_id}] RECEIVED QUERY: {query}")

        norm_history = _normalize_history(history)
        print_and_log_history_debug(session_id, norm_history, faq_log)
        if norm_history:
            history_stats = history_token_stats(norm_history)
            faq_log.debug(
                "[SESSION: %s] HISTORY LENGTH: %d messages | chars=%d | estimated_tokens=%d",
                session_id,
                history_stats["total_messages"],
                history_stats["total_chars"],
                history_stats["estimated_tokens"],
            )

        query_lower = query.lower()
        if any(w in query_lower for w in ["repossession", "repo", "vehicle seized", "foreclosure"]):
            return {"status_code": 200, "result_text": "For repossession queries contact Customer Care: 1800 102 4565 | customercare@chola.murugappa.com | Mon-Sat 9AM-7PM."}
        if any(w in query_lower for w in ["complaint", "rude", "poor service", "harassment", "dissatisfied"]):
            return {"status_code": 200, "result_text": "I understand your concern. Contact Customer Care: 1800 102 4565 | customercare@chola.murugappa.com | Mon-Sat 9AM-7PM."}

        # Step 1: Rewrite query using Gemini + conversation history
        rewrite_start = time.perf_counter()
        rewritten = await rewrite_query(query, norm_history)
        faq_log.debug(
            "[SESSION: %s] QUERY REWRITE | elapsed=%.2fs | intent=%s | search_query=%r",
            session_id, time.perf_counter() - rewrite_start,
            rewritten.get("intent"), rewritten.get("search_query"),
        )

        search_query = rewritten.get("search_query") or query
        intent = rewritten.get("intent", "FACTUAL")
        language = rewritten.get("language", "english")

        # Step 2: Embed + Retrieve
        faq_log.debug(f"[SESSION: {session_id}] GENERATING EMBEDDINGS...")
        embedding = await get_embedding(search_query)
        faq_log.debug(f"[SESSION: {session_id}]   Embeddings generated")

        faq_log.debug(f"[SESSION: {session_id}] RETRIEVAL | intent={intent}")

        if intent == "ENUMERATE":
            semantic_chunks = await asyncio.to_thread(retrieve_semantic_chunks, embedding, TOP_K)

            # Collect top 3 unique URLs. Board members and lists are often
            # spread across multiple pages.
            seen_urls = []
            for chunk in semantic_chunks:
                url = chunk.get("url")
                if url and url not in seen_urls:
                    seen_urls.append(url)
                if len(seen_urls) >= 3:
                    break

            faq_log.debug(f"[SESSION: {session_id}]   ENUMERATE urls={seen_urls}")

            all_chunks = []
            for url in seen_urls:
                url_chunks = await asyncio.to_thread(retrieve_url_chunks, url, search_query)
                all_chunks.extend(url_chunks)

            # Deduplicate by text prefix.
            seen_texts = set()
            ranked_chunks = []
            for chunk in all_chunks:
                key = chunk["text"][:80]
                if key not in seen_texts:
                    seen_texts.add(key)
                    ranked_chunks.append(chunk)

            faq_log.debug(f"[SESSION: {session_id}]   ENUMERATE total chunks after merge={len(ranked_chunks)}")
        else:
            rerank_limit = 10 if intent == "DETAIL" else 8
            semantic_chunks = await asyncio.to_thread(retrieve_semantic_chunks, embedding, TOP_K)
            faq_log.debug(f"[SESSION: {session_id}]   Semantic: {len(semantic_chunks)}")
            ranked_chunks = await asyncio.to_thread(merge_and_rerank, semantic_chunks, search_query, rerank_limit)

        faq_log.debug(f"[SESSION: {session_id}]   Final chunks: {len(ranked_chunks)}")
        for index, chunk in enumerate(ranked_chunks):
            faq_log.debug(
                "[SESSION: %s]   chunk[%d/%d] section=%r sim=%.3f rerank=%.3f | %r",
                session_id, index + 1, len(ranked_chunks),
                chunk.get("section", ""), chunk.get("similarity", 0.0),
                chunk.get("rerank_score", 0.0), chunk["text"][:150].replace("\n", " "),
            )

        if not ranked_chunks:
            faq_log.warning(f"[SESSION: {session_id}] NO CHUNKS FOUND")
            return {"status_code": 200, "result_text": "Sorry, I do not have any information about that topic."}

        # Step 3: Generate answer
        # TODO: remove sleep when moving to paid tier
        faq_log.debug(f"[SESSION: {session_id}] RATE LIMIT SLEEP (free tier)...")
        await asyncio.sleep(20)

        llm_start = time.perf_counter()
        faq_log.debug(
            "[SESSION: %s] LLM REQUEST | query_chars=%d | query_estimated_tokens=%d | "
            "history_estimated_tokens=%d | chunks=%d | intent=%s",
            session_id,
            len(query),
            estimate_token_count(query),
            history_token_stats(norm_history)["estimated_tokens"],
            len(ranked_chunks),
            intent,
        )
        faq_log.debug(f"[SESSION: {session_id}] LLM QUERY SNAPSHOT: {_summarize_message_for_log(query)}")

        answer = await generate_answer(
            original_query=query,
            search_query=search_query,
            intent=intent,
            context_chunks=ranked_chunks,
            history=norm_history,
            language=language,
        )

        faq_log.debug(f"[SESSION: {session_id}] LLM END | elapsed={time.perf_counter() - llm_start:.2f}s | answer_chars={len(answer)}")
        faq_log.info(f"[SESSION: {session_id}] ANSWER GENERATED: {answer[:200]}...")

        if session_id:
            faq_log.debug(f"[SESSION: {session_id}] SAVING TO DATABASE...")
            save_message(session_id, "user", query)
            save_message(session_id, "assistant", answer)

        faq_log.info(f"[SESSION: {session_id}] RESPONSE COMPLETE - Status: 200")
        faq_log.info("=" * 100)
        return {"status_code": 200, "result_text": answer}

    except Exception as e:
        faq_log.error(f"[SESSION: {session_id}] ERROR: {type(e).__name__}: {str(e)}", exc_info=True)
        faq_log.error("=" * 100)
        return {"status_code": 500, "result_text": "We ran into a technical issue. Please try again later."}


def _get_llm_model_name() -> str:
    from config import GEMINI_MODEL
    return GEMINI_MODEL or "unknown"
