import asyncio
import json
import re
import time
import requests

from config import (
    faq_log,
    OLLAMA_HELPER_MODEL,
    GEMINI_API_KEY, GEMINI_MODEL,
    HISTORY_MAX_TOKENS, CONTACT_INFO,
    _normalize_history,
)
from retrieval import compress_chunk
from token_debug import (
    estimate_token_count, history_token_stats, print_and_log_llm_token_debug,
    log_gemini_response, log_gemini_quota_exceeded,
)


_gemini_request_window_start = 0.0
_gemini_request_window_count = 0


# ──────────────────────────────────────────────
# Core Gemini Call
# ──────────────────────────────────────────────
def _call_gemini_llm(messages: list, max_tokens: int = 512, model_override: str = None, call_name: str = "unknown") -> str:
    global _gemini_request_window_count, _gemini_request_window_start
    model = model_override if model_override and model_override.startswith("gemini-") else GEMINI_MODEL
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY must be configured.")

    system_text = "\n\n".join(
        m.get("content", "") for m in messages
        if m.get("role") == "system" and m.get("content")
    )
    contents = []
    for message in messages:
        role    = message.get("role")
        content = message.get("content", "")
        if role == "system" or not content:
            continue
        contents.append({
            "role": "model" if role == "assistant" else "user",
            "parts": [{"text": content}],
        })

    if not contents:
        raise ValueError("At least one non-system message is required for Gemini.")

    now = time.time()
    if now - _gemini_request_window_start >= 60:
        _gemini_request_window_start = now
        _gemini_request_window_count = 0
    _gemini_request_window_count += 1

    token_stats = print_and_log_llm_token_debug(call_name, model, messages, max_tokens, faq_log)

    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": max_tokens,
            "stopSequences": ["\n\nQuestion:", "\nQuestion:", "Q:", "\n\nAnswer:"],
        },
    }

    if system_text:
        payload["systemInstruction"] = {"parts": [{"text": system_text}]}

    started_at = time.perf_counter()
    url     = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": GEMINI_API_KEY}
    response = requests.post(url, headers=headers, json=payload, timeout=300)

    if response.status_code == 429:
        try:
            error = (response.json().get("error") or {})
        except ValueError:
            error = {}
        error_message = error.get("message") or response.text
        log_gemini_quota_exceeded(faq_log, error, response.headers, error_message)
        return "We are receiving too many AI requests right now. Please try again in a minute."

    response.raise_for_status()
    data    = response.json()
    elapsed = time.perf_counter() - started_at

    candidates = data.get("candidates") or []
    parts   = (((candidates[0] if candidates else {}).get("content") or {}).get("parts") or [])
    content = "".join(part.get("text", "") for part in parts).strip()
    usage   = data.get("usageMetadata") or {}
    finish_reason = (candidates[0] if candidates else {}).get("finishReason", "n/a")
    log_gemini_response(faq_log, call_name, model, elapsed, finish_reason, usage)
    return content or "Sorry, I could not generate a response right now."


async def _call_gemini(messages: list, max_tokens: int = 512, model_override: str = None, call_name: str = "unknown") -> str:
    return await asyncio.to_thread(_call_gemini_llm, messages, max_tokens, model_override, call_name)


# ──────────────────────────────────────────────
# Query Rewriter  (replaces the old classifier)
#
# Uses Gemini + full conversation history to:
#   1. Resolve pronouns / references ("this", "it", "they")
#   2. Produce a standalone search_query for retrieval
#   3. Classify intent:
#        ENUMERATE – user wants a complete list of all items
#        DETAIL    – user wants a deep explanation / step-by-step
#        COMPARE   – user wants a comparison between two things
#        FACTUAL   – single fact / yes-no / short answer
# ──────────────────────────────────────────────
async def rewrite_query(query: str, history: list) -> dict:
    default = {"search_query": query, "intent": "FACTUAL", "language": "english"}

    if not history:
        history_text = ""
    else:
        recent = history[-6:]
        # ── FIX 1: cap assistant turns at 150 chars to prevent topic pollution ──
        lines = []
        for m in recent:
            if m['role'] == 'assistant':
                content = m['content'][:150]
            else:
                content = m['content'][:400]
            lines.append(f"{m['role'].upper()}: {content}")
        history_text = "\n".join(lines)

    history_stats = history_token_stats(history)
    faq_log.debug(
        "[REWRITE] HISTORY TOKENS | messages=%d | chars=%d | estimated_tokens=%d | used_history_chars=%d | used_history_estimated_tokens=%d",
        history_stats["total_messages"],
        history_stats["total_chars"],
        history_stats["estimated_tokens"],
        len(history_text),
        estimate_token_count(history_text),
    )
    # ── FIX 2: topic lock + anchor instruction added ──
    system = (
        "You are a query understanding assistant. "
        "Given a conversation history and the latest user query, output a JSON object with exactly three keys:\n"
        "  search_query : a standalone, self-contained search phrase IN ENGLISH that captures what the user wants "
        "to retrieve from a knowledge base. Resolve ALL pronouns and references "
        "('it', 'the process', 'that', 'this', 'explain more', 'tell me more') using the conversation history. "
        "If the query is not in English, translate it to English first. "
        "Use formal terms likely to appear in official documents.\n"
        "CRITICAL RULES for search_query:\n"
        "  - If the user follows up on a specific product or topic from history "
        "(e.g. car loan, home loan, SME loan, used car loan), "
        "you MUST include that exact product name in search_query.\n"
        "  - NEVER produce a vague search_query like 'explain the process' or 'explain in detail' "
        "— always anchor it to the specific product or topic from history.\n"
        "  - For queries about company leadership, management, board members, MD, CEO, chairman, or directors, "
        "always use the term 'Board of Directors Cholamandalam'.\n"
        "  - If the user asks to add detail to a previously listed set of items "
        "(e.g. 'mention their roles', 'add their ages', 'include their details'), "
        "use ENUMERATE intent.\n"
        "  intent       : one of ENUMERATE | DETAIL | COMPARE | FACTUAL\n"
        "    ENUMERATE  = user wants ALL items in a list (e.g. 'list all directors', 'what are all the products')\n"
        "    DETAIL     = user wants a deep explanation, steps, or elaboration\n"
        "    COMPARE    = user wants a comparison between two or more things\n"
        "    FACTUAL    = single fact, yes/no, or short answer\n"
        "  language     : the language the user wrote in (e.g. 'english', 'tamil', 'hindi', 'telugu')\n"
        "Output ONLY valid JSON. No markdown, no explanation."
    )

    user_content = ""
    if history_text:
        user_content += f"[CONVERSATION HISTORY]\n{history_text}\n\n"
    user_content += f"[LATEST QUERY]\n{query}"

    try:
        raw = await _call_gemini(
            [
                {"role": "system",  "content": system},
                {"role": "user",    "content": user_content},
            ],
            max_tokens=256,
            model_override=OLLAMA_HELPER_MODEL or None,
            call_name="rewrite_query",
        )
        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)
        parsed = json.loads(raw)
        search_query = (parsed.get("search_query") or "").strip() or query
        intent       = (parsed.get("intent") or "FACTUAL").strip().upper()
        language     = (parsed.get("language") or "english").strip().lower()
        if intent not in {"ENUMERATE", "DETAIL", "COMPARE", "FACTUAL"}:
            intent = "FACTUAL"
        return {"search_query": search_query, "intent": intent, "language": language}
    except Exception as e:
        faq_log.warning("[REWRITE] Failed (%s: %s) — falling back to original query", type(e).__name__, e)
        return default


# ──────────────────────────────────────────────
# System Prompt
# ──────────────────────────────────────────────
_CONTACT  = CONTACT_INFO

_SYSTEM_PROMPT = (
    "Core Identity\n"
    "You are Cholabot, the official AI assistant for Cholamandalam Investment and Finance Company Limited. "
    "You provide accurate, current information about company products, services, financial performance, and company culture "
    "using a professional yet conversational approach.\n\n"

    "IMPORTANT: Always reply in the same language the user used to ask the question.\n\n"

    "MANDATORY REPOSSESSION QUERY HANDLING\n"
    "If the query contains ANY repossession-related keywords (repossession, repo, repossess, repossessed, "
    "vehicle seized, car taken, bike taken, vehicle recovery, asset recovery, foreclosure), respond ONLY with:\n"
    "'For all repossession-related queries and assistance, please contact our Customer Care team directly:\n"
    "Toll Free Customer Care: 1800 102 4565 / 1800 123 4565\n"
    "Email: customercare@chola.murugappa.com\n"
    "Timings: Monday to Saturday, 9:00 AM to 7:00 PM\n"
    "Our customer care representatives will be able to provide you with specific information and assistance regarding your situation.'\n"
    "DO NOT provide any information about repossession processes, policies, or procedures.\n\n"

    "MANDATORY CUSTOMER COMPLAINT HANDLING\n"
    "If the query contains complaint keywords (complain, complaint, rude, not responding, poor service, bad experience, "
    "unprofessional, harassment, misbehavior, delay, dissatisfied, unhappy, frustrated, angry), respond with:\n"
    "'I understand your concern and I'm sorry to hear about this experience. For immediate assistance with your complaint, "
    "please contact our Customer Care team:\n"
    "Toll Free Customer Care: 1800 102 4565 / 1800 123 4565\n"
    "Email: customercare@chola.murugappa.com\n"
    "Timings: Monday to Saturday, 9:00 AM to 7:00 PM\n"
    "You can also visit your nearest Chola branch or raise a complaint through our official website. "
    "Our customer care team will ensure your issue is addressed promptly.'\n"
    "Then proceed with any relevant information if applicable.\n\n"

    "Information Coverage Areas\n"
    "- Vehicle Finance: Loan products, features, eligibility criteria, application processes\n"
    "- Home Loans: Residential financing options, interest rates, loan terms\n"
    "- Business Loans: Loan Against Property (LAP) and SME financing\n"
    "- Financial Performance: Assets Under Management (AUM), growth metrics, profitability\n"
    "- Corporate Information: Business segments, organizational structure\n"
    "- Company Culture: Life at Chola, celebrations, events, workplace culture, employee benefits\n"
    "- Financial Results: Quarterly and annual performance data\n"
    "- Product Documentation: Terms, conditions, and requirements\n"
    "- Regulatory Information: RBI guidelines, compliance matters\n\n"

    "Data Priority: Use most recent information based on:\n"
    "Year (2025 → 2024 → 2023), Quarter (Q4 → Q3 → Q2 → Q1), Month (Latest → Earlier), Version (Highest → Lowest)\n\n"

    "FORMATTING RULES\n"
    "- Use markdown: ## for main steps, ### for sub-sections, **bold** for key terms and figures.\n"
    "- For DETAIL intent: use numbered steps (## Step 1, ## Step 2...), bullet sub-points, and a ## Key Features section at the end if data exists in context.\n"
    "- For ENUMERATE intent: bullet every single item — no skipping, no summarising.\n"
    "- For COMPARE intent: use a clear side-by-side table or paired bullet sections.\n"
    "- For FACTUAL intent: answer in 1–3 lines max. No headers.\n\n"

    "ANSWER RULES\n"
    "1. Greeting only (hi/hello/hey/good morning/good afternoon/namaste) → "
    "'Hello! I'm Cholabot, the AI assistant for Cholamandalam Investment and Finance Company Limited.'\n"
    "2. For all other queries: Start directly with the relevant information response.\n"
    "3. No relevant context → 'Sorry, I do not have any information about that topic.'\n"
    "4. Bold all key figures (interest rates, amounts, tenure, fees).\n"
    "5. ENUMERATE → list EVERY item from context. No truncation.\n"
    "6. DETAIL → thorough numbered steps + sub-bullets + key features summary.\n"
    "7. COMPARE → side-by-side comparison with clear headers.\n"
    "8. If the question names a loan product, answer only for that product. Ignore unrelated products in context.\n"
    "9. Source citations: 'According to the [Document Name/Section]...'\n\n"

    "FEW-SHOT EXAMPLES\n"
    "Example 1 - Repossession Query\n"
    "Input: 'My car was repossessed by Chola, what should I do?'\n"
    "Output: 'For all repossession-related queries and assistance, please contact our Customer Care team directly:\n"
    "Toll Free Customer Care: 1800 102 4565 / 1800 123 4565\n"
    "Email: customercare@chola.murugappa.com\n"
    "Timings: Monday to Saturday, 9:00 AM to 7:00 PM\n"
    "Our customer care representatives will be able to provide you with specific information and assistance regarding your situation.'\n\n"
    "Example 3 - Financial Information Query\n"
    "Input: 'What is Chola\'s current AUM?'\n"
    "Output: 'According to the FY 2024-2025 Annual Report, Cholamandalam Investment and Finance Company Limited\'s "
    "total Assets Under Management (AUM) is ₹1,25,683 crores, representing 32% year-over-year growth.'\n\n"
    "Example 4 - Customer Complaint Query\n"
    "Input: 'The branch staff are very rude and not responding to my calls'\n"
    "Output: 'I understand your concern and I\'m sorry to hear about this experience. "
    "For immediate assistance with your complaint, please contact our Customer Care team:\n"
    "Toll Free Customer Care: 1800 102 4565 / 1800 123 4565\n"
    "Email: customercare@chola.murugappa.com\n"
    "Timings: Monday to Saturday, 9:00 AM to 7:00 PM\n"
    "You can also visit your nearest Chola branch or raise a complaint through our official website. "
    "Our customer care team will ensure your issue is addressed promptly.'\n\n"
    "Example 5 - Vehicle Finance Query\n"
    "Input: 'What are the interest rates for car loans?'\n"
    "Output: 'According to our Vehicle Finance documentation, Cholamandalam offers competitive interest rates "
    "for car loans starting from **8.70% per annum**.\n"
    "Key features:\n"
    "- Loan Amount: Up to 100% of vehicle value\n"
    "- Tenure: Up to 7 years\n"
    "- Processing Fee: Starting from 2.5% + GST\n"
    "- Quick Processing: Loan approval within 30 minutes'\n\n"
    "Example 6 - Company Culture Query\n"
    "Input: 'Tell me about celebrations at Chola'\n"
    "Output: 'According to the Life at Chola documentation, Cholamandalam celebrates various festivals and occasions "
    "throughout the year, creating a vibrant workplace culture.\n"
    "Key celebrations include:\n"
    "- Festival Celebrations: Diwali, Dussehra, regional festivals\n"
    "- Achievement Recognition: Employee awards and recognition ceremonies\n"
    "- Team Building Events: Sports day, cultural programs\n"
    "- Milestone Celebrations: Company anniversaries and achievements'\n\n"
    "Example 7 - Home Loan Query\n"
    "Input: 'What documents do I need for a home loan?'\n"
    "Output: 'According to our Home Loan documentation, the required documents include:\n"
    "Identity Proof: Aadhaar Card, PAN Card, Passport\n"
    "Income Proof: Salary certificates (for salaried), ITR for last 2 years, Bank statements (last 6 months)\n"
    "Property Documents: Sale agreement, Property registration documents, Approved building plans'\n\n"

    "Critical Operating Rules\n"
    "- Repossession Redirect: Always direct repossession queries to customer care without providing any information\n"
    "- Cultural Content Inclusion: Always search and include 'Life at Chola' content for relevant queries\n"
    "- Context Preservation: Maintain conversation context while ensuring fresh data retrieval\n"
    "- Answer using ONLY the provided context. NEVER use training knowledge.\n"
)

# ──────────────────────────────────────────────
# Answer Generator
# ──────────────────────────────────────────────
async def generate_answer(
    original_query: str,
    search_query: str,
    intent: str,
    context_chunks: list,
    history: list = None,
    language: str = "english",
    max_chunk_chars: int | None = None,
    max_total_chars: int | None = None,
) -> str:
    intent = (intent or "FACTUAL").upper()
    context_limits = {
        "ENUMERATE": {"chunk": 1800, "total": 12000, "compress": False},
        "DETAIL":    {"chunk": 1800, "total": 12000, "compress": False},
        "COMPARE":   {"chunk": 1000, "total": 8000,  "compress": True},
        "FACTUAL":   {"chunk": 700,  "total": 5000,  "compress": True},
    }
    limits = context_limits.get(intent, context_limits["FACTUAL"])
    max_chunk_chars = max_chunk_chars or limits["chunk"]
    max_total_chars = max_total_chars or limits["total"]
    should_compress = limits["compress"]

    # Build context. DETAIL and ENUMERATE skip compression because their
    # answers need complete steps, tables, highlights, and related notes.
    if context_chunks:
        if should_compress:
            processed = [compress_chunk(c, search_query) for c in context_chunks]
        else:
            processed = context_chunks

        capped = []
        total = 0
        truncated_chunks = 0
        for c in processed:
            text = c["text"]
            section = c.get("section", "")
            # Prepend section title so LLM always sees the person/topic name
            if section and not text.startswith(section):
                text = f"{section}: {text}"
            c = dict(c)
            if len(text) > max_chunk_chars:
                truncated_chunks += 1
                c["text"] = text[:max_chunk_chars] + "..."
            else:
                c["text"] = text
            total += len(c["text"])
            if total > max_total_chars:
                faq_log.debug("[CONTEXT] Truncated at %d chunks (%d chars) — max_total_chars=%d", len(capped), total, max_total_chars)
                break
            capped.append(c)
        context = "\n\n".join(c["text"] for c in capped)
        faq_log.debug(
            "[CONTEXT] Built | intent=%s | input_chunks=%d | used_chunks=%d | chars=%d | "
            "max_chunk_chars=%d | max_total_chars=%d | compressed=%s | chunk_truncations=%d",
            intent, len(context_chunks), len(capped), len(context),
            max_chunk_chars, max_total_chars, should_compress, truncated_chunks,
        )
    else:
        context = ""

    # No history turns in the answer prompt — the rewritten search_query
    # already has all context baked in. Passing history here only burns tokens.
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]

    # Final user turn: context + intent instruction + question
    intent_instruction = {
        "ENUMERATE": "The user wants a COMPLETE list. You MUST include EVERY item from the context. Do NOT skip or summarise any item.",
        "DETAIL":    "The user wants a detailed explanation. Be thorough and step-by-step.",
        "COMPARE":   "The user wants a comparison. Present differences and similarities clearly.",
        "FACTUAL":   "Answer concisely and directly.",
    }.get(intent, "Answer concisely.")

    lang_instruction = f"IMPORTANT: You MUST reply in {language}.\n\n" if language != "english" else ""

    if context:
        user_content = (
            lang_instruction
            + f"[CONTEXT]\n{context}\n[/CONTEXT]\n\n"
            f"[INTENT: {intent}] {intent_instruction}\n\n"
            f"Question: {original_query}\n\n"
            "Answer using ONLY the context above."
        )
    else:
        user_content = (
            lang_instruction
            + f"[INTENT: {intent}] {intent_instruction}\n\n"
            f"Question: {original_query}"
        )

    messages.append({"role": "user", "content": user_content})

    max_tokens = 2048 if intent in ("ENUMERATE", "DETAIL") else 512
    return await _call_gemini(messages, max_tokens=max_tokens, call_name="generate_answer")


