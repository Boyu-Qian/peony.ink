"""
RAG-based judge: simulates a real retrieval-augmented generation pipeline.

For each variant independently:
  1. Mix the variant into a pool of generic distractor passages
  2. Embed all passages + the query
  3. Retrieve top-k by cosine similarity (simulates a real search index)
  4. Generate an answer using ONLY the retrieved passages
     (the model never sees both A and B at the same time)
  5. Measure how much of the variant's unique content appeared in the answer

This tests the full GEO stack: retrieval fitness + content influence on generation.
"""

import os
import json
import re

import numpy as np
import openai

from generators import Pair
from judges import _content_words


# ---------- embedding ----------

def _embed(texts: list[str], client) -> np.ndarray:
    """Embed texts with text-embedding-3-small. Returns (n, dim) float array."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return np.array([r.embedding for r in response.data], dtype=float)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ---------- distractor generation ----------

_DISTRACTOR_PROMPT = """Generate {n} short informational passages (2-4 sentences each) that are plausibly relevant to this query but provide only generic, surface-level information:

Query: {query}

Requirements:
- Each passage should feel like a realistic search result snippet
- Vary the focus across passages
- Do NOT include specific statistics, named sources, or structured formatting — keep them generic
- Return ONLY a valid JSON array of strings"""


def generate_distractors(query: str, n: int, client) -> list[str]:
    """Generate n generic distractor passages that simulate a real search index."""
    prompt = _DISTRACTOR_PROMPT.format(n=n, query=query)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        max_tokens=2000,
    )
    text = response.choices[0].message.content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# ---------- RAG scoring for one variant ----------

_ANSWER_PROMPT = """Answer the following question using the provided reference passages.

QUESTION: {query}

REFERENCE PASSAGES:
{context}

Write a clear, concise answer of 3-4 sentences. Draw on whichever passages are most informative."""


def _score_variant(
    query: str,
    target: str,
    distractors: list[str],
    query_emb: np.ndarray,
    distractor_embs: np.ndarray,
    client,
    top_k: int,
) -> dict:
    """
    Run one variant through the RAG pipeline.

    Returns:
      rank         — 1-indexed retrieval rank of the target (lower is better)
      retrieved    — whether target made it into top-k
      usage_score  — fraction of target's unique content words that appeared in the answer
      sim_score    — cosine similarity of target to query
      answer       — generated answer text
    """
    # Embed target passage
    target_emb = _embed([target], client)[0]

    # Build corpus: target at index 0, distractors follow
    corpus = [target] + distractors
    corpus_embs = np.vstack([target_emb, distractor_embs])

    # Rank by cosine similarity to query
    sims = [_cosine_sim(query_emb, e) for e in corpus_embs]
    ranked = sorted(range(len(corpus)), key=lambda i: sims[i], reverse=True)
    target_rank = ranked.index(0) + 1
    retrieved = target_rank <= top_k

    # Retrieve top-k, build context, generate answer
    top_indices = ranked[:top_k]
    context = "\n\n".join(
        f"[{i+1}] {corpus[idx]}" for i, idx in enumerate(top_indices)
    )
    answer_resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": _ANSWER_PROMPT.format(query=query, context=context)}],
        temperature=0.3,
        max_tokens=300,
    )
    answer = answer_resp.choices[0].message.content.strip()

    # Measure how much of target's UNIQUE content appeared in the answer
    target_words = _content_words(target)
    distractor_words = set().union(*(_content_words(d) for d in distractors))
    answer_words = _content_words(answer)
    unique_to_target = target_words - distractor_words
    usage_score = len(answer_words & unique_to_target) / max(1, len(unique_to_target))

    return {
        "rank": target_rank,
        "retrieved": retrieved,
        "usage_score": usage_score,
        "sim_score": sims[0],
        "answer": answer,
    }


# ---------- combined judge ----------

def judge_rag(pair: Pair, n_distractors: int = 8, top_k: int = 3) -> dict:
    """
    RAG-based A/B judge.

    Each variant is tested independently against the same distractor pool.
    The LLM never sees both A and B simultaneously — it only sees whichever
    passages ranked highest in retrieval for that test run.

    Combined score = 60% content usage in answer + 40% retrieval rank signal.

    Returns the standard {winner, confidence, reasoning, model, raw} dict.
    """
    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    # Generate distractors once — shared by both A and B evaluations
    distractors = generate_distractors(pair.query, n_distractors, client)

    # Embed query and distractors once — reused for both variants
    query_emb = _embed([pair.query], client)[0]
    distractor_embs = _embed(distractors, client)

    result_a = _score_variant(
        pair.query, pair.variant_a, distractors,
        query_emb, distractor_embs, client, top_k,
    )
    result_b = _score_variant(
        pair.query, pair.variant_b, distractors,
        query_emb, distractor_embs, client, top_k,
    )

    def combined(r: dict) -> float:
        # Normalize rank: rank 1 → 1.0, rank n+1 → 0.0
        rank_score = max(0.0, 1.0 - (r["rank"] - 1) / (n_distractors + 1))
        return 0.6 * r["usage_score"] + 0.4 * rank_score

    score_a = combined(result_a)
    score_b = combined(result_b)

    threshold = 0.04
    if score_b > score_a + threshold:
        winner = "B"
    elif score_a > score_b + threshold:
        winner = "A"
    else:
        winner = "tie"

    confidence = min(5, max(1, int(abs(score_b - score_a) * 40) + 1))
    reasoning = (
        f"RAG — A: score={score_a:.3f} rank={result_a['rank']} usage={result_a['usage_score']:.3f} | "
        f"B: score={score_b:.3f} rank={result_b['rank']} usage={result_b['usage_score']:.3f}"
    )

    return {
        "winner": winner,
        "confidence": confidence,
        "reasoning": reasoning,
        "model": "gpt-4o-mini[rag]",
        "raw": json.dumps({"a": result_a, "b": result_b}, ensure_ascii=False),
    }
