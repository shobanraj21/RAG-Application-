import json
import re
import requests as _requests


def summarize_for_log(content: str, limit: int = 160) -> str:
    compact = re.sub(r"\s+", " ", (content or "")).strip()
    return compact if len(compact) <= limit else compact[:limit] + "..."


def estimate_token_count(text: str) -> int:
    """Best-effort token estimate when provider tokenizer data is unavailable."""
    if not text:
        return 0
    compact = re.sub(r"\s+", " ", str(text)).strip()
    if not compact:
        return 0
    return max(1, (len(compact) + 3) // 4)


def history_token_stats(history: list) -> dict:
    messages = []
    total_tokens = 0
    total_chars = 0
    for index, msg in enumerate(history or [], start=1):
        content = msg.get("content", "")
        chars = len(content)
        tokens = estimate_token_count(content)
        total_chars += chars
        total_tokens += tokens
        messages.append({
            "index": index,
            "role": msg.get("role"),
            "chars": chars,
            "estimated_tokens": tokens,
        })
    return {
        "messages": messages,
        "total_messages": len(messages),
        "total_chars": total_chars,
        "estimated_tokens": total_tokens,
    }


def print_and_log_history_debug(session_id: str, history: list, logger) -> None:
    stats = history_token_stats(history)
    header = (
        f"[SESSION: {session_id}] FAQ HISTORY TOKENS | "
        f"messages={stats['total_messages']} | chars={stats['total_chars']} | "
        f"estimated_tokens={stats['estimated_tokens']}"
    )
    logger.debug(header)
    logger.debug("[SESSION: %s] FAQ HISTORY: %s", session_id, json.dumps(history or [], ensure_ascii=False))


def message_token_stats(messages: list) -> dict:
    per_message = []
    totals = {
        "system": {"chars": 0, "tokens": 0},
        "user": {"chars": 0, "tokens": 0},
        "assistant": {"chars": 0, "tokens": 0},
        "other": {"chars": 0, "tokens": 0},
    }
    for index, message in enumerate(messages or [], start=1):
        role = message.get("role", "other")
        bucket = role if role in totals else "other"
        content = message.get("content", "")
        chars = len(content)
        tokens = estimate_token_count(content)
        totals[bucket]["chars"] += chars
        totals[bucket]["tokens"] += tokens
        per_message.append({
            "index": index,
            "role": role,
            "chars": chars,
            "estimated_tokens": tokens,
            "preview": summarize_for_log(content, 120),
        })
    total_chars = sum(item["chars"] for item in totals.values())
    total_tokens = sum(item["tokens"] for item in totals.values())
    return {
        "per_message": per_message,
        "totals": totals,
        "total_chars": total_chars,
        "estimated_tokens": total_tokens,
    }


def print_and_log_llm_token_debug(call_name: str, model: str, messages: list, max_tokens: int, logger) -> dict:
    stats = message_token_stats(messages)
    # Only log chars — real token counts come from Gemini usageMetadata after the call
    logger.debug(
        "[GEMINI] SENDING | call=%s | model=%s | max_output_tokens=%d | chars=system:%d user:%d assistant:%d total:%d",
        call_name, model, max_tokens,
        stats["totals"]["system"]["chars"],
        stats["totals"]["user"]["chars"],
        stats["totals"]["assistant"]["chars"],
        stats["total_chars"],
    )
    return stats


# ──────────────────────────────────────────────
# Gemini Request / Response Log Helpers
# ──────────────────────────────────────────────

def log_gemini_response(logger, call_name: str, model: str, elapsed: float,
                        finish_reason, usage: dict) -> None:
    """Log real token counts from Gemini usageMetadata after a generateContent call."""
    logger.debug(
        "[GEMINI] RESPONSE | call=%s | model=%s | wall=%.2fs | finish=%s | "
        "prompt_tokens=%s | output_tokens=%s | total_tokens=%s | cached_tokens=%s",
        call_name, model, elapsed, finish_reason,
        usage.get("promptTokenCount", "n/a"),
        usage.get("candidatesTokenCount", "n/a"),
        usage.get("totalTokenCount", "n/a"),
        usage.get("cachedContentTokenCount", "n/a"),
    )


def log_gemini_quota_exceeded(logger, error: dict, response_headers: dict,
                               error_message: str) -> None:
    """Log a 429 quota exceeded error from Gemini."""
    retry_after = response_headers.get("Retry-After") or _extract_retry_seconds(error_message)
    logger.error(
        "[GEMINI] QUOTA EXCEEDED | status=%s | retry_after=%s | message=%s",
        error.get("status", "RESOURCE_EXHAUSTED"),
        retry_after,
        error_message[:300].replace("\n", " "),
    )


def _extract_retry_seconds(error_message: str) -> str:
    m = re.search(r"retry in ([0-9.]+)s", error_message or "", re.IGNORECASE)
    return m.group(1) if m else "n/a"


# ──────────────────────────────────────────────
# Gemini countTokens API
# ──────────────────────────────────────────────

def count_tokens_via_api(
    model: str,
    api_key: str,
    messages: list,
    logger=None,
) -> dict | None:
    """
    Call Gemini countTokens API to get real pre-call token counts.
    Returns dict with total_tokens, system_tokens, user_tokens, assistant_tokens.
    Returns None on any failure so callers can fall back to estimates.

    messages: same format as _call_gemini_llm — list of {role, content} dicts.
    """
    system_text = "\n\n".join(
        m.get("content", "") for m in messages
        if m.get("role") == "system" and m.get("content")
    )
    contents = []
    for m in messages:
        role    = m.get("role")
        content = m.get("content", "")
        if role == "system" or not content:
            continue
        contents.append({
            "role": "model" if role == "assistant" else "user",
            "parts": [{"text": content}],
        })

    if not contents:
        return None

    payload = {"contents": contents}
    if system_text:
        payload["systemInstruction"] = {"parts": [{"text": system_text}]}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:countTokens"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

    try:
        resp = _requests.post(url, headers=headers, json=payload, timeout=10)
        if resp.status_code == 429:
            if logger:
                logger.debug("[COUNT_TOKENS] Rate limited — skipping")
            return None
        resp.raise_for_status()
        total = resp.json().get("totalTokens", 0)

        # countTokens API returns only a grand total, not per-role breakdown.
        # We split proportionally by char ratio as the best available approximation.
        system_chars = len(system_text)
        user_chars   = sum(len(m.get("content", "")) for m in messages if m.get("role") == "user")
        asst_chars   = sum(len(m.get("content", "")) for m in messages if m.get("role") == "assistant")
        total_chars  = (system_chars + user_chars + asst_chars) or 1

        return {
            "total_tokens":     total,
            "system_tokens":    round(total * system_chars / total_chars),
            "user_tokens":      round(total * user_chars   / total_chars),
            "assistant_tokens": round(total * asst_chars   / total_chars),
            "source":           "countTokens_api",
        }
    except Exception as e:
        if logger:
            logger.debug("[COUNT_TOKENS] Failed: %s: %s", type(e).__name__, e)
        return None
