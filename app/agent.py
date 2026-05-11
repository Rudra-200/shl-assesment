"""
Core agent logic: orchestrates intent classification, retrieval, LLM calls,
and response parsing into a single pipeline per /chat request.
"""

import json
import re
import logging
import asyncio
from typing import Optional

from app.config import (
    GEMINI_API_KEY, GROQ_API_KEY,
    GEMINI_MODEL, GROQ_MODEL,
    LLM_TIMEOUT_SECONDS, MAX_RECOMMENDATIONS, FINAL_CONTEXT_ITEMS,
)
from app.catalog import catalog_store
from app.retriever import retrieve_relevant_items
from app.prompts import build_system_prompt
from app.guardrails import check_injection, check_off_topic, verify_recommendations

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LLM client initialization (lazy)
# ---------------------------------------------------------------------------
_gemini_client = None
_groq_client = None


def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        _gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    return _gemini_client


def _get_groq_client():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        import httpx
        # Newer httpx rejects 'proxies' kwarg that older Groq SDK passes.
        # Provide an explicit httpx client to bypass this.
        http_client = httpx.Client(timeout=httpx.Timeout(60.0))
        _groq_client = Groq(api_key=GROQ_API_KEY, http_client=http_client)
    return _groq_client


# ---------------------------------------------------------------------------
# LLM call functions
# ---------------------------------------------------------------------------

async def _call_gemini(system_prompt: str, messages: list[dict]) -> str:
    """Call Gemini 2.5 Flash via Google GenAI SDK with retry on rate limit."""
    from google.genai import types
    client = _get_gemini_client()

    # Build contents
    contents = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(
            role=role,
            parts=[types.Part(text=msg["content"])]
        ))

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=0.3,
        max_output_tokens=2048,
    )

    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            response = await asyncio.to_thread(
                client.models.generate_content,
                model=GEMINI_MODEL,
                contents=contents,
                config=config,
            )
            return response.text

        except Exception as e:
            error_str = str(e)
            # Check if it's a rate limit error we can retry
            if "429" in error_str and attempt < max_retries:
                # Extract retry delay from error if available
                import re
                delay_match = re.search(r'retry\s+in\s+(\d+)', error_str, re.IGNORECASE)
                wait_secs = int(delay_match.group(1)) + 2 if delay_match else 15
                wait_secs = min(wait_secs, 55)  # Cap at 55 seconds
                logger.warning("Gemini rate-limited (attempt %d/%d). Waiting %ds...",
                             attempt + 1, max_retries + 1, wait_secs)
                await asyncio.sleep(wait_secs)
                continue
            logger.error("Gemini call failed: %s", error_str)
            raise


async def _call_groq(system_prompt: str, messages: list[dict]) -> str:
    """Call Llama 3.1 70B via Groq as fallback."""
    try:
        client = _get_groq_client()

        groq_messages = [{"role": "system", "content": system_prompt}]
        for msg in messages:
            groq_messages.append({"role": msg["role"], "content": msg["content"]})

        response = await asyncio.to_thread(
            client.chat.completions.create,
            model=GROQ_MODEL,
            messages=groq_messages,
            temperature=0.3,
            max_tokens=2048,
        )

        return response.choices[0].message.content

    except Exception as e:
        logger.error("Groq call failed: %s", str(e))
        raise


async def _call_llm(system_prompt: str, messages: list[dict]) -> str:
    """
    Call primary LLM (Gemini), fall back to Groq on failure.
    """
    try:
        return await asyncio.wait_for(
            _call_gemini(system_prompt, messages),
            timeout=LLM_TIMEOUT_SECONDS,
        )
    except Exception as e:
        logger.warning("Primary LLM (Gemini) failed: %s. Trying Groq fallback.", str(e))

    if GROQ_API_KEY:
        try:
            return await asyncio.wait_for(
                _call_groq(system_prompt, messages),
                timeout=LLM_TIMEOUT_SECONDS,
            )
        except Exception as e:
            logger.error("Fallback LLM (Groq) also failed: %s", str(e))

    # Last resort: return a safe clarification response
    return json.dumps({
        "reply": "I'd like to help you find the right SHL assessments. Could you tell me more about the role you're hiring for, including the job level and key skills needed?",
        "recommendations": [],
        "end_of_conversation": False,
    })


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _parse_llm_response(raw: str) -> dict:
    """
    Parse LLM response into structured dict.
    Handles JSON wrapped in markdown code fences, partial JSON, etc.
    """
    # Strip markdown code fences if present
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    cleaned = cleaned.strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "reply" in parsed:
            return parsed
    except json.JSONDecodeError:
        pass

    # Try to find JSON object in the response
    json_match = re.search(r'\{[^{}]*"reply"\s*:\s*"[^"]*"[^{}]*\}', cleaned, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    # More aggressive: find the largest JSON block
    brace_depth = 0
    start = None
    for i, ch in enumerate(cleaned):
        if ch == '{':
            if brace_depth == 0:
                start = i
            brace_depth += 1
        elif ch == '}':
            brace_depth -= 1
            if brace_depth == 0 and start is not None:
                try:
                    candidate = json.loads(cleaned[start:i+1])
                    if isinstance(candidate, dict) and "reply" in candidate:
                        return candidate
                except json.JSONDecodeError:
                    start = None

    # Fallback: treat the entire response as the reply text
    logger.warning("Could not parse LLM response as JSON, using raw text as reply")
    return {
        "reply": raw[:500],  # Truncate to avoid huge responses
        "recommendations": [],
        "end_of_conversation": False,
    }


# ---------------------------------------------------------------------------
# Main agent function
# ---------------------------------------------------------------------------

async def process_chat(messages: list[dict]) -> dict:
    """
    Main agent pipeline: takes conversation history, returns structured response.

    Steps:
    1. Check guardrails (injection, off-topic) on the latest user message
    2. Retrieve relevant catalog items
    3. Build system prompt with catalog context
    4. Call LLM
    5. Parse and validate response
    6. Verify recommendations against catalog

    Args:
        messages: List of {"role": "user"|"assistant", "content": "..."} dicts

    Returns:
        {"reply": str, "recommendations": list, "end_of_conversation": bool}
    """
    # Get the latest user message
    latest_user_msg = ""
    for msg in reversed(messages):
        if msg["role"] == "user":
            latest_user_msg = msg["content"]
            break

    # --- Step 1: Guardrails ---
    if check_injection(latest_user_msg):
        logger.info("Prompt injection detected")
        return {
            "reply": "I'm designed to help you find the right SHL assessments. I can't process that request. Could you tell me about the role you're hiring for?",
            "recommendations": [],
            "end_of_conversation": False,
        }

    if check_off_topic(latest_user_msg):
        logger.info("Off-topic query detected")
        return {
            "reply": "I can only help with SHL assessment recommendations. I'd be happy to assist if you tell me about the role you're hiring for — the job level, key skills, and whether this is for selection or development.",
            "recommendations": [],
            "end_of_conversation": False,
        }

    # --- Step 2: Retrieve relevant items ---
    relevant_items = retrieve_relevant_items(
        [{"role": m["role"], "content": m["content"]} for m in messages]
    )

    # Also extract any assessment names previously mentioned by the agent
    # so they stay in context for refinement/confirmation turns
    from app.retriever import retrieve_for_comparison
    previously_mentioned = []
    for msg in messages:
        if msg["role"] == "assistant":
            for item in catalog_store.items:
                if item.name.lower() in msg["content"].lower():
                    if item not in relevant_items and item not in previously_mentioned:
                        previously_mentioned.append(item)

    # Merge: previously mentioned items get priority
    combined_items = previously_mentioned + relevant_items
    # Deduplicate while preserving order
    seen = set()
    deduped = []
    for item in combined_items:
        if item.entity_id not in seen:
            seen.add(item.entity_id)
            deduped.append(item)
    relevant_items = deduped[:FINAL_CONTEXT_ITEMS + 5]  # Allow a few extra for context

    # Build context string for prompt
    context_items = []
    for i, item in enumerate(relevant_items):
        item_dict = item.to_dict()
        context_items.append(json.dumps(item_dict, indent=2))
    retrieved_context = "\n---\n".join(context_items)

    # --- Step 3: Build prompt ---
    catalog_summary = catalog_store.get_catalog_summary()
    system_prompt = build_system_prompt(catalog_summary, retrieved_context)

    # --- Step 4: Call LLM ---
    raw_response = await _call_llm(system_prompt, messages)

    # --- Step 5: Parse response ---
    parsed = _parse_llm_response(raw_response)

    # --- Step 6: Verify recommendations ---
    if parsed.get("recommendations"):
        parsed["recommendations"] = verify_recommendations(parsed["recommendations"])
        # Enforce max 10
        parsed["recommendations"] = parsed["recommendations"][:MAX_RECOMMENDATIONS]

    # Ensure required fields exist with correct types
    result = {
        "reply": str(parsed.get("reply", "I'd be happy to help you find the right SHL assessments. Could you tell me about the role you're hiring for?")),
        "recommendations": parsed.get("recommendations", []),
        "end_of_conversation": bool(parsed.get("end_of_conversation", False)),
    }

    return result
