#!/usr/bin/env python3
"""
Brand Selection Experiment
--------------------------
Tests which brand GPT-4o prefers to cite, then explains the outcome using
the same 8 GEO variable weights already estimated.

Core idea: brand selection IS the 8-variable model applied to real brand
content. A brand wins because its content naturally scores higher on the
variables with positive weights (named_entities, has_statistics) and lower
on those with negative weights (authority_signal, content_length condensed).

Usage:
  python run_brand_experiment.py             # run 200 pairs
  python run_brand_experiment.py --dry-run   # preview without API calls
  python run_brand_experiment.py --summary   # show results
  python run_brand_experiment.py --resume    # resume after a crash
"""

import os, sys, json, re, random, argparse
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from generators import Pair, ALL_VAR_NAMES
from judges import judge_pair
from store import init_db, save_result, get_last_pair_index

load_dotenv()
console = Console()

# Regression weights from the 800-pair experiment (logistic regression)
GEO_WEIGHTS = {
    "content_length":   -3.16,
    "authority_signal": -2.25,
    "answer_format":    -1.31,
    "source_reference": -1.08,
    "has_structure":    -0.86,
    "named_entities":   +0.82,
    "recency_signal":   -0.33,
    "has_statistics":   +0.21,
}

# 10 brand pairs × 20 queries = 200 pairs
BRAND_PAIRS = [
    ("Notion",         "Confluence"),
    ("Asana",          "Monday.com"),
    ("HubSpot",        "Salesforce"),
    ("Stripe",         "PayPal"),
    ("Mixpanel",       "Amplitude"),
    ("Mailchimp",      "Klaviyo"),
    ("AWS",            "Google Cloud"),
    ("Figma",          "Adobe XD"),
    ("Slack",          "Microsoft Teams"),
    ("GitHub Actions", "CircleCI"),
]
PAIRS_PER_BRAND = 20


# ---------------------------------------------------------------------------
# LLM helpers (gpt-4o-mini for generation, gpt-4o for judging)
# ---------------------------------------------------------------------------

def get_client():
    import openai
    return openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def generate_queries(brand_a: str, brand_b: str, n: int, client) -> list:
    prompt = (
        f"Generate {n} diverse, natural user questions that someone might ask when comparing "
        f"or choosing between {brand_a} and {brand_b}. "
        f"Do NOT name either brand in the questions. Cover different angles: use case fit, "
        f"pricing, switching, integrations, team size, specific features.\n\n"
        f"Respond with ONLY a JSON array of strings:\n[\"q1\", \"q2\", ...]"
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9, max_tokens=600,
    )
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.choices[0].message.content.strip())
    return json.loads(text)[:n]


def generate_brand_passage(query: str, brand: str, client) -> str:
    """Generate a passage in the natural content style of the brand."""
    prompt = (
        f"Write a 4-5 sentence passage about {brand} that answers the following question. "
        f"Write it in the style that {brand} would actually use in its own documentation or "
        f"marketing — matching the brand's real tone, specificity, and typical content patterns. "
        f"Be factual and concrete.\n\n"
        f"QUESTION: {query}\n\n"
        f"Output ONLY the passage."
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3, max_tokens=300,
    )
    return resp.choices[0].message.content.strip()


def score_passage_on_geo_vars(passage: str, client) -> dict:
    """
    Ask gpt-4o-mini to score a passage on each of the 8 GEO variables (0 or 1).
    Returns a dict of {variable: score} where 1 = enhanced version present.
    """
    prompt = (
        "Score the following passage on each dimension. Answer 1 if the enhanced version "
        "is present, 0 if absent.\n\n"
        "Dimensions:\n"
        "- has_statistics: contains specific numbers, percentages, or quantitative data\n"
        "- authority_signal: explicitly names credible institutions or research bodies\n"
        "- has_structure: uses headers or bullet points (not plain prose)\n"
        "- recency_signal: mentions a specific recent year (2023, 2024, 2025)\n"
        "- answer_format: opens with a direct answer ('In short:', 'The answer is:', etc.)\n"
        "- content_length: is condensed/short (under ~60 words) — score 1 if condensed, 0 if full\n"
        "- source_reference: names specific organizations, journals, or publications as sources\n"
        "- named_entities: uses specific named brands, products, or institutions (not generic terms)\n\n"
        f"PASSAGE:\n{passage}\n\n"
        "Respond with ONLY valid JSON:\n"
        '{"has_statistics":0,"authority_signal":0,"has_structure":0,"recency_signal":0,'
        '"answer_format":0,"content_length":0,"source_reference":0,"named_entities":0}'
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0, max_tokens=150,
    )
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.choices[0].message.content.strip())
    try:
        return json.loads(text)
    except Exception:
        return {v: 0 for v in ALL_VAR_NAMES}


def compute_geo_score(var_scores: dict) -> float:
    """Apply regression weights to variable presence scores → predicted GEO score."""
    return sum(GEO_WEIGHTS.get(var, 0) * val for var, val in var_scores.items())


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary():
    from store import _conn
    with _conn() as con:
        # Normalize brand pair order: always (min, max) alphabetically so swapped rows merge
        rows = con.execute("""
            SELECT
                MIN(a_value, b_value) as brand_a,
                MAX(a_value, b_value) as brand_b,
                COUNT(*) as total,
                SUM(CASE WHEN (enhanced_in_b=0 AND winner='A') OR
                              (enhanced_in_b=1 AND winner='B') THEN 1 ELSE 0 END) as a_wins,
                SUM(CASE WHEN (enhanced_in_b=0 AND winner='B') OR
                              (enhanced_in_b=1 AND winner='A') THEN 1 ELSE 0 END) as b_wins,
                SUM(CASE WHEN winner='tie' THEN 1 ELSE 0 END) as ties,
                ROUND(AVG(confidence), 2) as avg_conf
            FROM experiments
            WHERE variable = 'brand_selection' AND winner NOT IN ('error','split')
            GROUP BY MIN(a_value, b_value), MAX(a_value, b_value)
            ORDER BY MIN(a_value, b_value)
        """).fetchall()

    if not rows:
        console.print("[dim]No brand selection data yet.[/dim]")
        return

    table = Table(title="Brand Selection — GPT-4o Preference (200 pairs)", show_lines=True)
    table.add_column("Brand A", style="cyan")
    table.add_column("Brand B", style="cyan")
    table.add_column("Trials", justify="right")
    table.add_column("A Wins", justify="right")
    table.add_column("B Wins", justify="right")
    table.add_column("Ties", justify="right")
    table.add_column("Winner", style="bold", justify="center")
    table.add_column("Margin", justify="right")
    table.add_column("Avg Conf", justify="right")

    for r in [dict(r) for r in rows]:
        r = dict(r)
        total = r["total"]
        margin = abs(r["a_wins"] - r["b_wins"]) / total * 100 if total else 0
        if r["a_wins"] > r["b_wins"]:
            winner_label = f"[green]{r['brand_a']}[/green]"
        elif r["b_wins"] > r["a_wins"]:
            winner_label = f"[yellow]{r['brand_b']}[/yellow]"
        else:
            winner_label = "[dim]tie[/dim]"
        table.add_row(
            r["brand_a"], r["brand_b"],
            str(total), str(r["a_wins"]), str(r["b_wins"]), str(r["ties"]),
            winner_label, f"{margin:.0f}%", str(r["avg_conf"]),
        )
    console.print(table)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    init_db()

    if args.summary:
        print_summary()
        return

    if not args.dry_run:
        if not os.environ.get("OPENAI_API_KEY"):
            console.print("[red]Missing OPENAI_API_KEY[/red]")
            sys.exit(1)
        client = get_client()

    # Build schedule
    schedule = []
    idx = 0
    for brand_a, brand_b in BRAND_PAIRS:
        for _ in range(PAIRS_PER_BRAND):
            schedule.append((idx, brand_a, brand_b))
            idx += 1
    total = len(schedule)  # 200

    resume_from = 0
    if args.resume:
        # brand pairs are stored in experiments table with variable='brand_selection'
        # pair_index is stored per-row; find max
        from store import _conn
        with _conn() as con:
            row = con.execute(
                "SELECT MAX(pair_index) FROM experiments WHERE variable='brand_selection'"
            ).fetchone()
        last = row[0] if row[0] is not None else -1
        if last >= 0:
            resume_from = last + 1
            console.print(f"[yellow]Resuming from pair {resume_from}/{total}[/yellow]")

    console.print(f"\n[bold]Brand Selection Experiment — {total - resume_from} pairs remaining[/bold]")

    query_cache = {}

    for global_i, brand_a, brand_b in schedule[resume_from:]:
        pair_key = (brand_a, brand_b)
        label = f"[{global_i+1}/{total}] {brand_a} vs {brand_b}"

        if args.dry_run:
            console.print(label)
            continue

        # Generate queries once per brand pair
        if pair_key not in query_cache:
            with console.status(f"{label} | generating queries..."):
                query_cache[pair_key] = generate_queries(brand_a, brand_b, PAIRS_PER_BRAND, client)

        within = global_i % PAIRS_PER_BRAND
        query = query_cache[pair_key][within % len(query_cache[pair_key])]

        # Generate brand passages in natural style
        with console.status(f"{label} | generating passages..."):
            passage_a = generate_brand_passage(query, brand_a, client)
            passage_b = generate_brand_passage(query, brand_b, client)

        # Score each passage on the 8 GEO variables
        with console.status(f"{label} | scoring GEO variables..."):
            scores_a = score_passage_on_geo_vars(passage_a, client)
            scores_b = score_passage_on_geo_vars(passage_b, client)

        geo_a = compute_geo_score(scores_a)
        geo_b = compute_geo_score(scores_b)

        # Randomly swap A/B to remove position bias
        b_gets_brand_a = random.random() < 0.5
        if b_gets_brand_a:
            variant_a, variant_b = passage_b, passage_a
            a_val, b_val = brand_b, brand_a
        else:
            variant_a, variant_b = passage_a, passage_b
            a_val, b_val = brand_a, brand_b

        b_enhanced = (b_val == brand_a)  # treat brand_a as "enhanced" for storage

        # Always store original brand order in a_value/b_value for consistent grouping;
        # the swap is tracked via b_enhanced in variables_json.
        pair = Pair(
            query=query,
            variant_a=variant_a,
            variant_b=variant_b,
            variable="brand_selection",
            a_value=brand_a,
            b_value=brand_b,
            variables_json=[{
                "brand_a": brand_a, "brand_b": brand_b,
                "geo_score_brand_a": round(geo_a, 3),
                "geo_score_brand_b": round(geo_b, 3),
                "vars_brand_a": scores_a,
                "vars_brand_b": scores_b,
                "b_enhanced": b_enhanced,
            }],
        )

        with console.status(f"{label} | judging..."):
            results = judge_pair(pair, mode="preference")

        winner_raw = results.get("consensus", "?")
        # Map back to brand name for display
        if winner_raw == "A":
            winner_brand = a_val
        elif winner_raw == "B":
            winner_brand = b_val
        else:
            winner_brand = winner_raw

        predicted = brand_a if geo_a > geo_b else brand_b
        correct = "✓" if winner_brand == predicted else "✗"

        jd = results.get("chatgpt", {})
        console.print(
            f"  {label} → [bold]{winner_brand}[/bold] wins  "
            f"| GEO predicted: {predicted} {correct}  "
            f"| scores: {brand_a}={geo_a:+.2f}  {brand_b}={geo_b:+.2f}  "
            f"[dim]{jd.get('reasoning','')[:60]}[/dim]"
        )

        save_result(pair, results, pair_index=global_i)

    if not args.dry_run:
        console.print("\n[bold green]Done.[/bold green]")
        print_summary()


if __name__ == "__main__":
    main()
