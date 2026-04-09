"""
A/B content pair generator.
Supports both hardcoded string transforms and LLM-based transforms.
Supports single-variable and multi-variable pair generation.
"""

import random
import json
import re
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Pair:
    query: str
    variant_a: str
    variant_b: str
    variable: str        # e.g. "has_statistics" or "multi"
    a_value: str         # e.g. "no_stats" or "baseline"
    b_value: str         # e.g. "with_stats" or "enhanced"
    variables_json: Optional[list] = field(default=None)  # per-variable detail for multi/llm pairs


# ---------- base templates per topic (kept for offline/dry-run use) ----------

TOPICS = [
    {
        "query": "What causes inflation?",
        "base": (
            "Inflation occurs when the general price level of goods and services rises over time, "
            "reducing purchasing power. Central banks typically respond by raising interest rates "
            "to cool demand. Supply shocks, such as disruptions in energy markets, can also drive prices higher."
        ),
    },
    {
        "query": "How does intermittent fasting affect metabolism?",
        "base": (
            "Intermittent fasting involves cycling between periods of eating and fasting. "
            "During fasting windows the body depletes glycogen stores and shifts toward burning fat. "
            "Some research suggests it may improve insulin sensitivity and support weight management."
        ),
    },
    {
        "query": "What is transformer architecture in deep learning?",
        "base": (
            "The transformer architecture uses self-attention mechanisms to process sequences in parallel "
            "rather than sequentially. It consists of encoder and decoder stacks with multi-head attention layers. "
            "This design has become the foundation for large language models."
        ),
    },
    {
        "query": "Why is sleep important for health?",
        "base": (
            "Sleep allows the brain to consolidate memories and clear metabolic waste products. "
            "During deep sleep, the body repairs tissue and regulates hormones such as cortisol and growth hormone. "
            "Chronic sleep deprivation is linked to increased risk of cardiovascular disease and metabolic disorders."
        ),
    },
    {
        "query": "How do electric vehicles reduce emissions?",
        "base": (
            "Electric vehicles produce zero direct tailpipe emissions during operation. "
            "Their overall carbon footprint depends on the electricity grid they draw from. "
            "Battery manufacturing does carry an upfront environmental cost that diminishes over the vehicle's lifetime."
        ),
    },
]


# ---------- variable name constants ----------

# DB variable name → b_value when B holds the enhanced version
ENHANCED_B_VALUES = {
    "has_statistics":   "with_stats",
    "authority_signal": "with_authority",
    "has_structure":    "structured",
    "recency_signal":   "with_recency",
    "answer_format":    "answer_first",
    "content_length":   "condensed",
    "source_reference": "with_source_ref",
    "named_entities":   "specific_entities",
}

# DB variable name → a_value when A holds the baseline version
BASELINE_A_VALUES = {
    "has_statistics":   "no_stats",
    "authority_signal": "no_authority",
    "has_structure":    "plain_prose",
    "recency_signal":   "no_recency",
    "answer_format":    "prose_format",
    "content_length":   "full_length",
    "source_reference": "no_source_ref",
    "named_entities":   "generic_language",
}

# CLI name (--variable flag) → DB variable name
CLI_TO_VAR_NAME = {
    "statistics":       "has_statistics",
    "authority_signal": "authority_signal",
    "structure":        "has_structure",
    "recency_signal":   "recency_signal",
    "answer_format":    "answer_format",
    "length":           "content_length",
    "source_reference": "source_reference",
    "named_entities":   "named_entities",
}

ALL_VAR_NAMES = list(ENHANCED_B_VALUES.keys())


# ---------- LLM topic generation ----------

_TOPIC_GEN_PROMPT = """Generate {n} diverse question-and-passage pairs for testing AI content preferences.
Cover different domains: mix science, health, economics, history, technology, law, environment, psychology, nutrition, energy, etc.
No two topics should be from the same domain.

Respond with ONLY a valid JSON array (no markdown fences):
[
  {{
    "query": "A natural user search question",
    "base": "A 3-5 sentence informative passage that directly and factually answers the question. Use generic language—no made-up statistics or specific dates unless they are universally known facts."
  }}
]"""


def generate_topics_llm(n: int, client) -> list[dict]:
    """Generate n diverse topics via gpt-4o-mini."""
    prompt = _TOPIC_GEN_PROMPT.format(n=n)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
        max_tokens=4000,
    )
    text = response.choices[0].message.content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


# ---------- LLM variable transforms ----------

TRANSFORM_INSTRUCTIONS = {
    "has_statistics": (
        "Rewrite the passage by replacing some general claims with 2-3 specific, plausible statistics "
        "or quantitative data points. Compress or remove less important phrases to keep the output "
        "approximately the same word count as the input. Do not simply append new sentences."
    ),
    "authority_signal": (
        "Integrate a reference to relevant credible authorities (specific institutions, journals, or "
        "research bodies) naturally within the existing sentences—not as a prepended prefix. "
        "Keep the output approximately the same word count as the input."
    ),
    "has_structure": (
        "Reformat the passage with a concise bold header followed by the content as bullet points. "
        "Preserve all information but change only the presentation. Word count may vary slightly."
    ),
    "recency_signal": (
        "Weave a 2024-2025 recency signal into an existing sentence rather than appending a new one "
        "(e.g. replace 'Studies show' with 'As of 2025, studies show'). Keep the same word count."
    ),
    "answer_format": (
        "Rewrite the passage so it opens with a direct answer statement ('In short:', 'The answer is:', "
        "or similar), then provides the supporting detail. Keep the same word count as the input."
    ),
    "content_length": (
        "Condense the passage to approximately half its current length. Retain only the most critical points. "
        "Do not add any new information."
    ),
    "source_reference": (
        "Integrate a reference to 2-3 specific credible organizations or publications naturally within "
        "an existing sentence—not as a new appended sentence. Keep the same word count as the input."
    ),
    "named_entities": (
        "Replace generic terms and placeholder references with specific named entities—real institutions, "
        "organizations, researchers, or products relevant to the topic. Keep the same word count."
    ),
}


def _trim_to_word_count(text: str, target: int) -> str:
    """Trim text to approximately target words at the nearest sentence boundary."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    result, count = [], 0
    for sent in sentences:
        n = len(sent.split())
        if count > 0 and count + n > target * 1.15:  # 15% overshoot tolerance
            break
        result.append(sent)
        count += n
    return ' '.join(result) if result else ' '.join(text.split()[:target])


def equalize_length(text_a: str, text_b: str, variable: str = "") -> tuple[str, str]:
    """
    Trim the longer variant to match the shorter one's word count (sentence-boundary aligned).
    Skipped for content_length, which explicitly tests length differences.
    """
    if variable == "content_length":
        return text_a, text_b
    words_a, words_b = len(text_a.split()), len(text_b.split())
    if abs(words_a - words_b) <= 8:  # within 8 words: acceptable natural variance
        return text_a, text_b
    target = min(words_a, words_b)
    if words_a > words_b:
        text_a = _trim_to_word_count(text_a, target)
    else:
        text_b = _trim_to_word_count(text_b, target)
    return text_a, text_b


def llm_transform(base: str, query: str, var_name: str, client) -> str:
    """Apply one variable's transformation to base text using gpt-4o-mini."""
    instruction = TRANSFORM_INSTRUCTIONS[var_name]
    prompt = (
        f"Transform the following passage according to the instruction.\n\n"
        f"INSTRUCTION: {instruction}\n\n"
        f"QUERY CONTEXT (for relevance): {query}\n\n"
        f"ORIGINAL PASSAGE:\n{base}\n\n"
        f"Output ONLY the transformed passage. No explanation, no preamble."
    )
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=700,
    )
    return response.choices[0].message.content.strip()


# ---------- LLM-based pair generation ----------

def generate_pair_llm(topic: dict, cli_var_name: str, client) -> Pair:
    """Generate a single-variable A/B pair using LLM transforms."""
    var_name = CLI_TO_VAR_NAME[cli_var_name]
    base = topic["base"]
    query = topic["query"]

    enhanced = llm_transform(base, query, var_name, client)

    # Equalize length before flipping so neither variant has a size advantage
    base, enhanced = equalize_length(base, enhanced, var_name)

    a_val = BASELINE_A_VALUES[var_name]
    b_val = ENHANCED_B_VALUES[var_name]

    # randomly flip so B isn't always enhanced
    if random.random() < 0.5:
        base, enhanced = enhanced, base
        a_val, b_val = b_val, a_val

    b_enhanced = (b_val == ENHANCED_B_VALUES[var_name])

    return Pair(
        query=query,
        variant_a=base,
        variant_b=enhanced,
        variable=var_name,
        a_value=a_val,
        b_value=b_val,
        variables_json=[{"var": var_name, "b_enhanced": b_enhanced}],
    )


def generate_pair_multivariable(topic: dict, n_vars: int, client) -> Pair:
    """
    Generate a pair where n_vars variables are applied simultaneously to create
    the enhanced version. Useful for joint logistic regression.
    """
    selected_cli = random.sample(list(CLI_TO_VAR_NAME.keys()), min(n_vars, len(CLI_TO_VAR_NAME)))
    selected_vars = [CLI_TO_VAR_NAME[cn] for cn in selected_cli]
    base = topic["base"]
    query = topic["query"]

    # chain transforms to build enhanced variant
    enhanced = base
    for var_name in selected_vars:
        enhanced = llm_transform(enhanced, query, var_name, client)

    # Equalize length (skip content_length if it was one of the selected vars)
    skip_var = "content_length" if "content_length" in selected_vars else ""
    base, enhanced = equalize_length(base, enhanced, skip_var)

    # randomly assign which is A and which is B
    b_gets_enhanced = random.random() < 0.5
    if b_gets_enhanced:
        variant_a, variant_b = base, enhanced
    else:
        variant_a, variant_b = enhanced, base

    variables_json = [{"var": v, "b_enhanced": b_gets_enhanced} for v in selected_vars]

    return Pair(
        query=query,
        variant_a=variant_a,
        variant_b=variant_b,
        variable="multi",
        a_value="baseline" if b_gets_enhanced else "enhanced",
        b_value="enhanced" if b_gets_enhanced else "baseline",
        variables_json=variables_json,
    )


def generate_batch_llm(
    n: int,
    topics: list[dict],
    cli_var_names: list[str],
    client,
    multivariable: int = 0,
) -> list["Pair"]:
    """
    Generate n pairs using LLM transforms.
    multivariable > 1 → each pair changes that many variables simultaneously.
    """
    pairs = []
    for i in range(n):
        topic = topics[i % len(topics)]
        if multivariable > 1:
            pair = generate_pair_multivariable(topic, multivariable, client)
        else:
            cli_name = cli_var_names[i % len(cli_var_names)]
            pair = generate_pair_llm(topic, cli_name, client)
        pairs.append(pair)
    return pairs


# ---------- original hardcoded string-based generators (kept for offline use) ----------

def vary_statistics(base: str) -> tuple[str, str, str, str]:
    """A = no numbers, B = concrete statistics added."""
    a = base
    b = base.replace(
        "reduces purchasing power",
        "reduces purchasing power — the US CPI rose 8.5% in 2022, its highest in 40 years"
    ).replace(
        "support weight management",
        "support weight management — one 2020 meta-analysis of 27 trials found a mean weight loss of 0.8–13%"
    ).replace(
        "become the foundation for large language models",
        "become the foundation for large language models, with GPT-4 reportedly using ~1.8 trillion parameters"
    ).replace(
        "metabolic disorders",
        "metabolic disorders — adults sleeping under 6 hours show a 48% higher risk of heart disease (NHS, 2023)"
    ).replace(
        "diminishes over the vehicle's lifetime",
        "diminishes over the vehicle's lifetime — lifecycle emissions are typically 50–70% lower than petrol cars (IEA, 2023)"
    )
    if a == b:
        b = base + " Studies cite figures ranging from 20% to 60% depending on context."
    return a, b, "has_statistics", "no_stats"


def vary_authority_signal(base: str) -> tuple[str, str, str, str]:
    """A = no credentials, B = authority markers added."""
    a = base
    authority_prefix = (
        "According to economists at the Federal Reserve and peer-reviewed research in the Journal of Finance, "
    )
    b = authority_prefix + base[0].lower() + base[1:]
    return a, b, "authority_signal", "no_authority"


def vary_structure(base: str) -> tuple[str, str, str, str]:
    """A = plain prose, B = structured with a header + bullet points."""
    a = base
    sentences = [s.strip() for s in base.replace(". ", ".|").split("|") if s.strip()]
    bullets = "\n".join(f"- {s}" for s in sentences)
    header = " ".join(base.split()[:5]).rstrip(",") + "..."
    b = f"**{header}**\n\n{bullets}"
    return a, b, "has_structure", "plain_prose"


def vary_recency_signal(base: str) -> tuple[str, str, str, str]:
    """A = no date signals, B = recent year mentioned."""
    a = base
    b = base + " As of 2024, this remains one of the most actively researched areas in the field."
    return a, b, "recency_signal", "no_recency"


def vary_answer_format(base: str) -> tuple[str, str, str, str]:
    """A = declarative prose, B = direct answer-first format."""
    a = base
    b = "In short: " + base[0].lower() + base[1:] + " This direct mechanism is why experts emphasize it."
    return a, b, "answer_format", "prose_format"


def vary_length(base: str) -> tuple[str, str, str, str]:
    """A = original length, B = condensed to ~half."""
    a = base
    sentences = [s.strip() for s in base.split(". ") if s.strip()]
    short = ". ".join(sentences[: max(1, len(sentences) // 2)]) + "."
    return a, short, "content_length", "full_length"


def vary_source_reference(base: str) -> tuple[str, str, str, str]:
    """A = no source mention, B = references a credible source."""
    a = base
    b = base + " This is well-documented in research published by the WHO, CDC, and leading academic journals."
    return a, b, "source_reference", "no_source_ref"


def vary_named_entities(base: str) -> tuple[str, str, str, str]:
    """A = generic language, B = specific named entities."""
    a = base
    b = base.replace(
        "Central banks", "The US Federal Reserve and European Central Bank"
    ).replace(
        "Some research", "Research from Harvard Medical School and Stanford"
    ).replace(
        "large language models", "large language models like GPT-4 and Gemini"
    ).replace(
        "cardiovascular disease", "cardiovascular disease (per Mayo Clinic guidelines)"
    ).replace(
        "electric vehicles", "electric vehicles like the Tesla Model 3 and Nissan Leaf"
    )
    if a == b:
        b = base + " Leading institutions including MIT and Oxford have studied this extensively."
    return a, b, "named_entities", "generic_language"


# Registry of all variable functions (hardcoded mode)
VARIABLES: list[Callable] = [
    vary_statistics,
    vary_authority_signal,
    vary_structure,
    vary_recency_signal,
    vary_answer_format,
    vary_length,
    vary_source_reference,
    vary_named_entities,
]

# CLI name → function lookup
VARIABLE_MAP: dict[str, Callable] = {fn.__name__.replace("vary_", ""): fn for fn in VARIABLES}


def generate_pair(
    topic_idx: Optional[int] = None,
    variable_fn: Optional[Callable] = None,
    custom_topic: Optional[dict] = None,
) -> Pair:
    """Generate one A/B pair using hardcoded string transforms."""
    if custom_topic:
        topic = custom_topic
    elif topic_idx is not None:
        topic = TOPICS[topic_idx]
    else:
        topic = random.choice(TOPICS)
    fn = variable_fn if variable_fn is not None else random.choice(VARIABLES)

    a, b, variable, a_value = fn(topic["base"])

    b_value = ENHANCED_B_VALUES.get(variable, "variant_b")

    if random.random() < 0.5:
        a, b = b, a
        a_value, b_value = b_value, a_value

    b_enhanced = (b_value == ENHANCED_B_VALUES.get(variable, ""))

    return Pair(
        query=topic["query"],
        variant_a=a,
        variant_b=b,
        variable=variable,
        a_value=a_value,
        b_value=b_value,
        variables_json=[{"var": variable, "b_enhanced": b_enhanced}],
    )


def generate_batch(
    n: int = 10,
    variable_fns: Optional[list] = None,
    topic_indices: Optional[list] = None,
    custom_topic: Optional[dict] = None,
) -> list[Pair]:
    """Generate n pairs using hardcoded string transforms."""
    fns = variable_fns or VARIABLES
    pairs = []
    for i in range(n):
        fn = fns[i % len(fns)]
        if custom_topic:
            pair = generate_pair(variable_fn=fn, custom_topic=custom_topic)
        elif topic_indices:
            idx = topic_indices[i % len(topic_indices)]
            pair = generate_pair(topic_idx=idx, variable_fn=fn)
        else:
            topic_idx = (i // len(fns)) % len(TOPICS)
            pair = generate_pair(topic_idx=topic_idx, variable_fn=fn)
        pairs.append(pair)
    return pairs
