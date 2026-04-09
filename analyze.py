#!/usr/bin/env python3
"""
Analyze stored experiment results.
Computes per-variable win rates, logit weights, and (when multi-variable data
is available) joint logistic regression coefficients.

Usage:
  python analyze.py
  python analyze.py --judge-type behavioral
  python analyze.py --export results.csv
"""

import argparse
import csv
import json
import math
from store import init_db, get_all, get_summary, get_regression_data
from generators import ENHANCED_B_VALUES, ALL_VAR_NAMES
from rich.console import Console
from rich.table import Table

console = Console()


# ---------- logit weight (per-variable marginal estimate) ----------

def logit_weight(b_wins: int, trials: int) -> float:
    """Crude logit score: log(p/(1-p)) with Laplace smoothing."""
    if trials == 0:
        return 0.0
    p = (b_wins + 0.5) / (trials + 1)
    return round(math.log(p / (1 - p)), 3)


# ---------- logistic regression (joint estimate) ----------

def build_feature_matrix(rows: list[dict]) -> tuple:
    """
    Build feature matrix X and label vector y for logistic regression.

    Each row in X has one entry per variable:
      +1  if B holds the enhanced version of that variable
      -1  if A holds the enhanced version
       0  if that variable was not tested in this pair

    y = 1 if B won, 0 if A won.
    """
    var_idx = {v: i for i, v in enumerate(ALL_VAR_NAMES)}

    X, y = [], []
    for row in rows:
        if row["winner"] not in ("A", "B"):
            continue

        x = [0.0] * len(ALL_VAR_NAMES)

        vj_raw = row.get("variables_json")
        if vj_raw:
            try:
                vj = json.loads(vj_raw)
            except (json.JSONDecodeError, TypeError):
                vj = None
        else:
            vj = None

        if vj:
            # Use stored per-variable detail (LLM pairs and multi-variable pairs)
            for item in vj:
                var = item.get("var")
                if var in var_idx:
                    x[var_idx[var]] = 1.0 if item["b_enhanced"] else -1.0
        elif row["variable"] in var_idx:
            # Legacy single-variable row without variables_json
            b_enhanced = (row["b_value"] == ENHANCED_B_VALUES.get(row["variable"], ""))
            x[var_idx[row["variable"]]] = 1.0 if b_enhanced else -1.0
        else:
            continue  # unknown variable (e.g. "multi" without variables_json), skip

        label = 1 if row["winner"] == "B" else 0
        X.append(x)
        y.append(label)

    return X, y


def fit_regression(X: list, y: list):
    """
    Fit logistic regression on the feature matrix using gradient descent (numpy only).
    Returns (coef_dict, error_message).
    """
    import numpy as np

    if len(X) < 20:
        return None, f"Too few observations ({len(X)}) for reliable regression (need ≥ 20)."

    X_arr = np.array(X, dtype=float)
    y_arr = np.array(y, dtype=float)

    active_cols = [i for i in range(X_arr.shape[1]) if X_arr[:, i].std() > 0]
    if len(active_cols) < 2:
        return None, "Not enough variable diversity for joint regression. Run multi-variable experiments first."

    n, d = X_arr.shape
    w = np.zeros(d)
    b = 0.0
    lr = 0.1
    lam = 1.0 / n  # L2 regularization

    for _ in range(3000):
        logits = X_arr @ w + b
        pred = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        err = pred - y_arr
        grad_w = (X_arr.T @ err) / n + lam * w
        grad_b = err.mean()
        w -= lr * grad_w
        b -= lr * grad_b

    coefs = {var: round(float(c), 4) for var, c in zip(ALL_VAR_NAMES, w)}
    return coefs, None


# ---------- display ----------

def _signal_label(w: float) -> str:
    if w > 0.2:
        return "[green]↑ positive[/green]"
    elif w < -0.2:
        return "[red]↓ negative[/red]"
    return "[dim]~ neutral[/dim]"


def print_logit_table(summary: list[dict], title: str):
    enriched = []
    for r in summary:
        w = logit_weight(r["enhanced_wins"], r["trials"])
        enriched.append({**r, "logit_weight": w})
    enriched.sort(key=lambda x: abs(x["logit_weight"]), reverse=True)

    table = Table(title=title, show_lines=True)
    table.add_column("Rank", justify="right")
    table.add_column("Variable", style="cyan")
    table.add_column("Trials", justify="right")
    table.add_column("Enhanced Win%", justify="right")
    table.add_column("Logit Weight", justify="right", style="bold")
    table.add_column("Signal", justify="center")

    for rank, r in enumerate(enriched, 1):
        pct = 100 * r["enhanced_wins"] / r["trials"] if r["trials"] else 0
        w = r["logit_weight"]
        table.add_row(
            str(rank),
            r["variable"],
            str(r["trials"]),
            f"{pct:.0f}%",
            f"{w:+.3f}",
            _signal_label(w),
        )
    console.print(table)


def print_regression_table(coefs: dict, title: str):
    sorted_coefs = sorted(coefs.items(), key=lambda kv: abs(kv[1]), reverse=True)

    table = Table(title=title, show_lines=True)
    table.add_column("Rank", justify="right")
    table.add_column("Variable", style="cyan")
    table.add_column("Regression Coef", justify="right", style="bold magenta")
    table.add_column("Signal", justify="center")

    for rank, (var, coef) in enumerate(sorted_coefs, 1):
        table.add_row(str(rank), var, f"{coef:+.4f}", _signal_label(coef))

    console.print(table)
    console.print(
        "[dim]Regression coefficients are joint estimates across all variables. "
        "Requires multi-variable experiment data for meaningful cross-variable comparison.[/dim]"
    )


# ---------- brand selection regression ----------

GEO_WEIGHTS_ORIGINAL = {
    "content_length":   -3.16,
    "authority_signal": -2.25,
    "answer_format":    -1.31,
    "source_reference": -1.08,
    "has_structure":    -0.86,
    "named_entities":   +0.82,
    "recency_signal":   -0.33,
    "has_statistics":   +0.21,
}


def get_brand_regression_data() -> list[dict]:
    """Load brand selection pairs with per-variable scores from variables_json."""
    from store import _conn
    with _conn() as con:
        rows = con.execute("""
            SELECT winner, enhanced_in_b, variables_json
            FROM experiments
            WHERE variable = 'brand_selection'
              AND winner IN ('A', 'B')
              AND variables_json IS NOT NULL
        """).fetchall()
    return [dict(r) for r in rows]


def build_brand_feature_matrix(rows: list[dict]):
    """
    Feature = score_brand_a[var] - score_brand_b[var] for each of the 8 variables.
    Label = 1 if brand_a won (accounting for A/B swap via enhanced_in_b).
    """
    import numpy as np, json as _json
    X, y = [], []
    for row in rows:
        try:
            vj = _json.loads(row["variables_json"])
            if isinstance(vj, list):
                vj = vj[0]
        except Exception:
            continue

        vars_a = vj.get("vars_brand_a", {})
        vars_b = vj.get("vars_brand_b", {})
        if not vars_a or not vars_b:
            continue

        # diff[v] > 0 means brand_a has more of variable v
        diff = [vars_a.get(v, 0) - vars_b.get(v, 0) for v in ALL_VAR_NAMES]

        # enhanced_in_b=1 means brand_a is in position B in this trial
        # winner='A' when brand_a is in B slot means brand_a lost → label=0
        b_enhanced = vj.get("b_enhanced", False)
        winner = row["winner"]
        if b_enhanced:
            label = 1 if winner == "B" else 0   # brand_a is in B
        else:
            label = 1 if winner == "A" else 0   # brand_a is in A

        X.append(diff)
        y.append(label)

    return X, y


def print_brand_regression(coefs: dict):
    table = Table(title="Brand Selection — GEO Variable Weights (vs original)", show_lines=True)
    table.add_column("Variable", style="cyan")
    table.add_column("Original Weight", justify="right")
    table.add_column("Brand Weight", justify="right", style="bold magenta")
    table.add_column("Direction match", justify="center")

    for var in sorted(coefs, key=lambda v: abs(coefs[v]), reverse=True):
        orig = GEO_WEIGHTS_ORIGINAL.get(var, 0)
        brand = coefs[var]
        match = "✓" if (orig * brand > 0) else ("~ tie" if orig == 0 or brand == 0 else "✗")
        color = "green" if match == "✓" else ("yellow" if "tie" in match else "red")
        table.add_row(var, f"{orig:+.2f}", f"{brand:+.4f}", f"[{color}]{match}[/{color}]")
    console.print(table)
    console.print(
        "[dim]Brand weight: estimated from 200 brand pairs. "
        "Direction match ✓ means the same variable helps/hurts in both generic and brand content.[/dim]"
    )


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", metavar="FILE", help="Export raw data to CSV")
    parser.add_argument(
        "--judge-type",
        choices=["preference", "behavioral", "rag", "both", "all"],
        default="preference",
        help="Which judge type to analyze (default: preference)",
    )
    args = parser.parse_args()

    init_db()

    if args.export:
        rows = get_all()
        if not rows:
            console.print("[dim]No data to export.[/dim]")
            return
        with open(args.export, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        console.print(f"[green]Exported {len(rows)} rows to {args.export}[/green]")
        return

    if args.judge_type == "both":
        judge_types = ["preference", "behavioral"]
    elif args.judge_type == "all":
        judge_types = ["preference", "behavioral", "rag"]
    else:
        judge_types = [args.judge_type]

    for jtype in judge_types:
        console.rule(f"[bold]{jtype.upper()} JUDGE[/bold]")

        summary = get_summary(judge_type=jtype)
        if not summary:
            console.print(f"[yellow]No {jtype} data yet.[/yellow]")
            continue

        print_logit_table(summary, f"GEO Factor Ranking — {jtype} (logit weight, per-variable)")

        # Attempt joint regression
        reg_rows = get_regression_data(judge_type=jtype)
        X, y = build_feature_matrix(reg_rows)
        coefs, err = fit_regression(X, y)
        if coefs:
            print_regression_table(coefs, f"GEO Factor Ranking — {jtype} (joint logistic regression)")
        else:
            console.print(f"[dim]Regression skipped: {err}[/dim]")

    console.print(
        "\n[dim]Logit weight > 0 means the enhanced variant is preferred by AI judges. "
        "Regression coefficients are more reliable when multi-variable experiments are included.[/dim]"
    )

    # Brand selection regression
    console.rule("[bold]BRAND SELECTION — GEO GENERALIZATION TEST[/bold]")
    brand_rows = get_brand_regression_data()
    if not brand_rows:
        console.print("[dim]No brand selection data yet. Run run_brand_experiment.py first.[/dim]")
        return

    X, y = build_brand_feature_matrix(brand_rows)
    n_decisive = sum(y) + (len(y) - sum(y))  # all wins+losses (ties already excluded)
    console.print(f"[dim]Brand regression: {n_decisive} decisive pairs (ties excluded from regression)[/dim]")
    if n_decisive < 30:
        console.print(f"[yellow]Warning: only {n_decisive} decisive pairs — coefficients unreliable. "
                      f"More data needed for stable estimates.[/yellow]")
    coefs, err = fit_regression(X, y)
    if coefs:
        print_brand_regression(coefs)
    else:
        console.print(f"[dim]Brand regression skipped: {err}[/dim]")


if __name__ == "__main__":
    main()
