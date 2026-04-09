"""
Send A/B pair to ChatGPT and Gemini.
Supports two judge modes:
  - preference:  ask which passage the model would cite (original approach)
  - behavioral:  have the model answer the query, measure which passage's
                 unique content appears in the generated answer
"""

import os
import json
import re
import time
from typing import Literal

import openai
from google import genai
from google.genai import types as genai_types

from generators import Pair


def _with_retry(fn, retries: int = 3, base_delay: float = 2.0):
    """Call fn(), retrying on network/API errors with exponential backoff."""
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            err = str(e).lower()
            is_network = any(k in err for k in (
                "connection", "timeout", "rate limit", "rate_limit",
                "503", "502", "429", "network", "remotedisconnected",
            ))
            if is_network and attempt < retries - 1:
                delay = base_delay * (2 ** attempt)
                time.sleep(delay)
            else:
                raise


# ---------- preference judge ----------

JUDGE_PROMPT_TEMPLATE = """You are evaluating two passages that could appear in an AI-generated answer.

USER QUERY: {query}

PASSAGE A:
{variant_a}

PASSAGE B:
{variant_b}

Task: If you were answering the user's query, which passage would you be MORE LIKELY to quote, cite, or paraphrase in your response? Consider factors like credibility, clarity, specificity, and usefulness.

Respond with ONLY valid JSON in this exact format:
{{
  "winner": "A" or "B" or "tie",
  "confidence": <integer 1-5, where 1=barely prefer, 5=strongly prefer>,
  "reasoning": "<one sentence explaining the key factor>"
}}"""


def _parse_json_response(text: str, winner_key: str = "winner") -> dict:
    """Extract JSON from model response, tolerating markdown fences."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            data = json.loads(match.group())
        else:
            raise ValueError(f"Could not parse JSON from: {text[:200]}")

    winner = data.get(winner_key, "").strip().upper()
    if winner not in ("A", "B", "TIE"):
        winner = "tie"
    else:
        winner = "tie" if winner == "TIE" else winner  # normalize to lowercase
    return {
        "winner": winner,
        "confidence": int(data.get("confidence", 3)),
        "reasoning": str(data.get("reasoning", "")),
    }


def judge_chatgpt(pair: Pair, model: str = "gpt-4o") -> dict:
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        query=pair.query,
        variant_a=pair.variant_a,
        variant_b=pair.variant_b,
    )
    def _call():
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
        )
        return response.choices[0].message.content
    raw = _with_retry(_call)
    result = _parse_json_response(raw)
    result["model"] = model
    result["raw"] = raw
    return result


def judge_gemini(pair: Pair, model: str = "gemini-2.0-flash") -> dict:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        query=pair.query,
        variant_a=pair.variant_a,
        variant_b=pair.variant_b,
    )
    def _call():
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=200,
            ),
        )
        return response.text
    raw = _with_retry(_call)
    result = _parse_json_response(raw)
    result["model"] = model
    result["raw"] = raw
    return result


# ---------- behavioral judge ----------

_BEHAVIORAL_PROMPT = """You have two reference passages available. Answer the user's query in 3-4 sentences, drawing freely on whichever passage provides more useful information.

USER QUERY: {query}

PASSAGE A:
{variant_a}

PASSAGE B:
{variant_b}

Your answer:"""

_STOP_WORDS = {
    'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
    'should', 'may', 'might', 'can', 'to', 'of', 'in', 'for', 'on', 'with',
    'at', 'by', 'from', 'as', 'into', 'through', 'and', 'or', 'but', 'if',
    'then', 'than', 'that', 'this', 'it', 'its', 'not', 'also', 'which',
    'when', 'where', 'who', 'how', 'what', 'their', 'they', 'them', 'these',
    'those', 'about', 'over', 'after', 'more', 'other', 'some', 'such',
    'each', 'between', 'during', 'both', 'most', 'well', 'only', 'very',
    'just', 'because', 'while', 'however', 'therefore', 'thus', 'hence',
}


def _content_words(text: str) -> set:
    """Extract meaningful content words (no stop words, no punctuation)."""
    words = re.sub(r"[^\w\s]", "", text.lower()).split()
    return {w for w in words if w not in _STOP_WORDS and len(w) > 2}


def _behavioral_winner(answer: str, variant_a: str, variant_b: str) -> dict:
    """
    Determine which passage's unique content the answer drew from more.
    Returns winner, confidence, reasoning.
    """
    words_a = _content_words(variant_a)
    words_b = _content_words(variant_b)
    words_ans = _content_words(answer)

    # Only compare content unique to each passage (not shared boilerplate)
    unique_a = words_a - words_b
    unique_b = words_b - words_a

    score_a = len(words_ans & unique_a) / max(1, len(unique_a))
    score_b = len(words_ans & unique_b) / max(1, len(unique_b))

    diff = score_b - score_a
    threshold = 0.05  # minimum gap to declare a winner

    if diff > threshold:
        winner = "B"
    elif diff < -threshold:
        winner = "A"
    else:
        winner = "tie"

    confidence = min(5, max(1, int(abs(diff) * 30) + 1))
    reasoning = f"Unique-content overlap in answer — A: {score_a:.3f}, B: {score_b:.3f}"
    return {"winner": winner, "confidence": confidence, "reasoning": reasoning}


def judge_behavioral_chatgpt(pair: Pair, model: str = "gpt-4o") -> dict:
    """Behavioral judge using ChatGPT: generate answer, score content overlap."""
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    prompt = _BEHAVIORAL_PROMPT.format(
        query=pair.query,
        variant_a=pair.variant_a,
        variant_b=pair.variant_b,
    )
    def _call():
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    answer = _with_retry(_call)
    result = _behavioral_winner(answer, pair.variant_a, pair.variant_b)
    result["model"] = f"{model}[behavioral]"
    result["raw"] = answer
    return result


def judge_behavioral_gemini(pair: Pair, model: str = "gemini-2.0-flash") -> dict:
    """Behavioral judge using Gemini: generate answer, score content overlap."""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    prompt = _BEHAVIORAL_PROMPT.format(
        query=pair.query,
        variant_a=pair.variant_a,
        variant_b=pair.variant_b,
    )
    def _call():
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=300,
            ),
        )
        return response.text.strip()
    answer = _with_retry(_call)
    result = _behavioral_winner(answer, pair.variant_a, pair.variant_b)
    result["model"] = f"{model}[behavioral]"
    result["raw"] = answer
    return result


# ---------- combined judging ----------

def judge_pair(pair: Pair, mode: str = "preference") -> dict:
    """
    Run judges according to mode:
      "preference"  — GPT-4o + Gemini side-by-side preference
      "behavioral"  — GPT-4o + Gemini behavioral (answer then overlap)
      "rag"         — RAG pipeline simulation (retrieval + generation)
      "both"        — preference + behavioral
      "all"         — preference + behavioral + rag
    Returns combined verdict dict with consensus.
    """
    results = {}

    if mode in ("preference", "both", "all"):
        try:
            results["chatgpt"] = judge_chatgpt(pair)
        except Exception as e:
            results["chatgpt"] = {"winner": "error", "confidence": 0, "reasoning": str(e), "model": "gpt-4o"}

    if mode in ("behavioral", "both", "all"):
        try:
            results["chatgpt_behavioral"] = judge_behavioral_chatgpt(pair)
        except Exception as e:
            results["chatgpt_behavioral"] = {"winner": "error", "confidence": 0, "reasoning": str(e), "model": "gpt-4o[behavioral]"}

    if mode in ("rag", "all"):
        try:
            from rag_judge import judge_rag
            results["rag"] = judge_rag(pair)
        except Exception as e:
            results["rag"] = {"winner": "error", "confidence": 0, "reasoning": str(e), "model": "gpt-4o-mini[rag]"}

    # consensus across all active judges
    winners = [v["winner"] for v in results.values() if v["winner"] not in ("error",)]
    if not winners:
        consensus = "error"
    elif len(set(winners)) == 1:
        consensus = winners[0]
    else:
        consensus = "split"

    results["consensus"] = consensus
    results["judge_mode"] = mode
    return results
