#!/usr/bin/env python3
import warnings
import os

warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["PYTHONWARNINGS"] = "ignore"

"""
Main entry point for the pairwise GEO blackbox experiment.

Usage:
  python run_experiment.py                          # 8 pairs, hardcoded topics, preference judge
  python run_experiment.py --n 800                  # 800 pairs (100 per variable)
  python run_experiment.py --llm-topics 40          # generate 40 diverse topics via LLM
  python run_experiment.py --behavioral             # behavioral judge instead of preference
  python run_experiment.py --judge-mode both        # run both judge types per pair
  python run_experiment.py --multivariable 3        # each pair changes 3 variables (for regression)
  python run_experiment.py --dry-run                # preview pairs without calling APIs
  python run_experiment.py --summary                # show results summary
"""

import argparse
import sys
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from generators import (
    generate_batch, generate_batch_llm, generate_topics_llm,
    generate_pair_llm, generate_pair_multivariable,
    VARIABLES, VARIABLE_MAP, CLI_TO_VAR_NAME, TOPICS,
)
from judges import judge_pair
from store import init_db, save_result, get_summary, get_last_pair_index

load_dotenv()
console = Console()


def check_env():
    if not os.environ.get("OPENAI_API_KEY"):
        console.print("[red]Missing env var: OPENAI_API_KEY[/red]")
        console.print("Copy .env.example → .env and fill in your key.")
        sys.exit(1)


def get_openai_client():
    import openai
    return openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])


def print_pair(i: int, pair, results=None):
    console.print(f"\n[bold cyan]── Pair {i+1} │ variable: {pair.variable}[/bold cyan]")
    console.print(f"[dim]Query:[/dim] {pair.query}")
    console.print(Panel(pair.variant_a, title=f"[green]A ({pair.a_value})[/green]", expand=False))
    console.print(Panel(pair.variant_b, title=f"[yellow]B ({pair.b_value})[/yellow]", expand=False))

    if results:
        judge_keys = [k for k in ("chatgpt", "gemini", "chatgpt_behavioral", "gemini_behavioral") if k in results]
        for judge in judge_keys:
            jd = results.get(judge, {})
            color = "green" if jd.get("winner") in ("A", "B") else "dim"
            label = judge.replace("_", " ")
            console.print(
                f"  [{color}]{label:25s}[/{color}] → "
                f"[bold]{jd.get('winner','?')}[/bold] "
                f"(conf {jd.get('confidence','?')}/5) "
                f"[dim]{jd.get('reasoning','')[:80]}[/dim]"
            )
        consensus = results.get("consensus", "?")
        color = "bold green" if consensus in ("A", "B") else "bold yellow"
        console.print(f"  [bold]Consensus:[/bold] [{color}]{consensus}[/{color}]")


def print_summary(judge_type: str = "preference"):
    rows = get_summary(judge_type=judge_type)
    if not rows:
        console.print(f"[dim]No {judge_type} data yet.[/dim]")
        return

    table = Table(title=f"GEO Variable Win-Rate Summary ({judge_type})", show_lines=True)
    table.add_column("Variable", style="cyan")
    table.add_column("Trials", justify="right")
    table.add_column("Enhanced Wins", justify="right")
    table.add_column("Baseline Wins", justify="right")
    table.add_column("Ties", justify="right")
    table.add_column("Enhanced Win%", justify="right", style="bold green")
    table.add_column("Avg Conf", justify="right")

    for r in rows:
        pct = 100 * r["enhanced_wins"] / r["trials"] if r["trials"] else 0
        table.add_row(
            r["variable"],
            str(r["trials"]),
            str(r["enhanced_wins"]),
            str(r["baseline_wins"]),
            str(r["ties"]),
            f"{pct:.0f}%",
            str(r["avg_confidence"]),
        )
    console.print(table)


def list_options():
    console.print("\n[bold cyan]Available variables (--variable):[/bold cyan]")
    for name in VARIABLE_MAP:
        fn = VARIABLE_MAP[name]
        console.print(f"  [green]{name:25s}[/green] {fn.__doc__.strip()}")

    console.print("\n[bold cyan]Available topics (--topic, hardcoded mode):[/bold cyan]")
    for i, t in enumerate(TOPICS):
        console.print(f"  [yellow]{i}[/yellow]  {t['query']}")

    console.print("\n[dim]LLM topic example: --llm-topics 40[/dim]")
    console.print("[dim]Multi-variable example: --llm-topics 40 --multivariable 3 --n 200[/dim]")


def main():
    parser = argparse.ArgumentParser(
        description="GEO Pairwise Blackbox Experimenter",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic (hardcoded topics, preference judge)
  python run_experiment.py --n 800

  # LLM-generated topics + LLM transforms (fixes diversity & generalization)
  python run_experiment.py --llm-topics 40 --n 800

  # Behavioral judge (fixes self-evaluation bias)
  python run_experiment.py --llm-topics 40 --n 800 --judge-mode behavioral

  # Multi-variable pairs (enables joint logistic regression)
  python run_experiment.py --llm-topics 40 --n 200 --multivariable 3

  # Run all modes together for maximum accuracy
  python run_experiment.py --llm-topics 40 --n 800 --judge-mode both --multivariable 3

  # Single variable focus
  python run_experiment.py --llm-topics 20 --variable statistics authority_signal --n 200

  # Preview without calling APIs
  python run_experiment.py --llm-topics 5 --n 8 --dry-run

  # View summary
  python run_experiment.py --summary
  python run_experiment.py --summary --judge-type behavioral
        """,
    )
    parser.add_argument("--n", type=int, default=None,
                        help="Number of pairs to run (default: one per selected variable)")
    parser.add_argument("--variable", nargs="+", metavar="VAR",
                        help="Which variable(s) to test. Use --list to see options.")
    parser.add_argument("--topic", nargs="+", type=int, metavar="IDX",
                        help="Which hardcoded topic index(es) to use (0-based). Use --list to see options.")
    parser.add_argument("--llm-topics", type=int, metavar="N", default=0,
                        help="Generate N diverse topics via LLM (replaces hardcoded topics). Recommended: 20-50.")
    parser.add_argument("--multivariable", type=int, metavar="K", default=0,
                        help="Each pair changes K variables simultaneously (for joint regression). Requires --llm-topics.")
    parser.add_argument("--judge-mode", choices=["preference", "behavioral", "rag", "both", "all"], default="preference",
                        help="Judge mode: preference (default), behavioral, rag, both, or all.")
    parser.add_argument("--query", metavar="TEXT",
                        help="Custom query for a one-off test (requires --base)")
    parser.add_argument("--base", metavar="TEXT",
                        help="Custom base passage to mutate (requires --query)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate and print pairs without calling judge APIs")
    parser.add_argument("--summary", action="store_true",
                        help="Print current results summary and exit")
    parser.add_argument("--judge-type", choices=["preference", "behavioral"], default="preference",
                        help="Which judge type to show in --summary (default: preference)")
    parser.add_argument("--list", action="store_true",
                        help="Show all available variables and topics, then exit")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from last saved pair_index instead of starting over")
    parser.add_argument("--skip", type=int, default=0, metavar="N",
                        help="Skip the first N pairs (use when --resume can't auto-detect, e.g. after a crash on old data)")
    args = parser.parse_args()

    init_db()

    if args.list:
        list_options()
        return

    if args.summary:
        print_summary(judge_type=args.judge_type)
        return

    if not args.dry_run:
        check_env()

    # Validate --multivariable requires LLM transforms (--llm-topics or --query/--base)
    if args.multivariable > 1 and not args.llm_topics and not (args.query and args.base):
        console.print("[red]--multivariable requires --llm-topics or --query/--base (LLM transforms needed).[/red]")
        sys.exit(1)

    # Resolve which variables to test
    if args.variable:
        # Support both CLI names (statistics) and DB names (has_statistics)
        unknown = [v for v in args.variable if v not in VARIABLE_MAP and v not in CLI_TO_VAR_NAME]
        if unknown:
            console.print(f"[red]Unknown variable(s): {unknown}. Run --list to see options.[/red]")
            sys.exit(1)
        # Normalize to CLI names
        selected_cli = []
        for v in args.variable:
            if v in CLI_TO_VAR_NAME:
                selected_cli.append(v)
            else:
                # it's a VARIABLE_MAP key (same as CLI name)
                selected_cli.append(v)
        selected_fns = [VARIABLE_MAP[v] for v in args.variable if v in VARIABLE_MAP]
    else:
        selected_cli = list(CLI_TO_VAR_NAME.keys())
        selected_fns = VARIABLES

    # Resolve custom topic
    custom_topic = None
    if args.query or args.base:
        if not (args.query and args.base):
            console.print("[red]--query and --base must be used together.[/red]")
            sys.exit(1)
        custom_topic = {"query": args.query, "base": args.base}

    n = args.n if args.n is not None else len(selected_cli)

    # --- Resume: figure out where we left off ---
    resume_from = 0
    if args.resume:
        last_idx = get_last_pair_index()
        if last_idx >= 0:
            resume_from = last_idx + 1
            console.print(f"[yellow]Resuming from pair {resume_from} (skipping {resume_from} already-completed pairs).[/yellow]")
        else:
            console.print("[yellow]--resume specified but no prior pair_index found in DB. Use --skip N to manually set the offset.[/yellow]")
    if args.skip > 0:
        resume_from = max(resume_from, args.skip)
        console.print(f"[yellow]Skipping first {resume_from} pairs.[/yellow]")

    # --- Generate pairs ---
    # Custom topic always uses LLM transforms to introduce variation across 100 trials.
    # (With hardcoded transforms on a fixed topic, all pairs for a variable are identical.)
    use_llm = bool(args.llm_topics) or bool(custom_topic)

    mode_label = "custom topic (LLM transforms)" if custom_topic and not args.llm_topics else \
                 "LLM-generated" if args.llm_topics else "hardcoded"
    var_label = f"multivariable({args.multivariable})" if args.multivariable > 1 else str(selected_cli)
    console.print(
        f"\n[bold]Running {n} pairs │ topics: {mode_label} │ variables: {var_label} │ judge: {args.judge_mode}[/bold]"
    )

    if use_llm:
        client = get_openai_client()
        topics = []
        if args.llm_topics:
            with console.status(f"Generating {args.llm_topics} diverse topics via LLM..."):
                topics = generate_topics_llm(args.llm_topics, client)
            console.print(f"[green]Generated {len(topics)} topics.[/green]")
        if custom_topic:
            topics = [custom_topic] + topics

        # Generate and judge one pair at a time so progress is visible throughout
        for i in range(n):
            global_i = resume_from + i
            topic = topics[global_i % len(topics)]
            mv = args.multivariable if args.multivariable > 1 else 0

            with console.status(f"[{global_i+1}/{resume_from+n}] Generating pair [{topic['query'][:40]}]..."):
                if mv > 1:
                    pair = generate_pair_multivariable(topic, mv, client)
                else:
                    cli_name = selected_cli[global_i % len(selected_cli)]
                    pair = generate_pair_llm(topic, cli_name, client)

            if args.dry_run:
                print_pair(i, pair)
                continue

            with console.status(f"[{global_i+1}/{resume_from+n}] Judging [{pair.variable}]..."):
                results = judge_pair(pair, mode=args.judge_mode)

            print_pair(i, pair, results)
            save_result(pair, results, pair_index=global_i)
    else:
        # Hardcoded string-based generation (offline / dry-run friendly)
        pairs = generate_batch(
            n=resume_from + n,
            variable_fns=selected_fns,
            topic_indices=args.topic,
        )
        for i, pair in enumerate(pairs[resume_from:], start=resume_from):
            if args.dry_run:
                print_pair(i, pair)
                continue

            with console.status(f"[{i+1}/{resume_from+n}] Judging [{pair.variable}]..."):
                results = judge_pair(pair, mode=args.judge_mode)

            print_pair(i, pair, results)
            save_result(pair, results, pair_index=i)

    if not args.dry_run:
        console.print("\n[bold green]Done. Results saved.[/bold green]")
        print_summary(judge_type="preference" if args.judge_mode != "behavioral" else "behavioral")


if __name__ == "__main__":
    main()
