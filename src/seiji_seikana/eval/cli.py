"""CLI for evaluating converters and auditing benchmark round-trip invariants."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from seiji_seikana.eval.metrics import evaluate_predictions, load_benchmark
from seiji_seikana.orthography.profile import PRESETS
from seiji_seikana.orthography.reverse import seiji_to_modern
from seiji_seikana.orthography.symbolic import build_lattice, convert_symbolic

app = typer.Typer(help="Evaluation & benchmark audit CLI for seiji-seikana.")
console = Console()

DEFAULT_BENCHMARK = Path(__file__).resolve().parents[3] / "data" / "benchmark" / "gold_v1.jsonl"


@app.command("audit-roundtrip")
def audit_roundtrip(
    benchmark: Annotated[Path, typer.Option("--benchmark", "-b")] = DEFAULT_BENCHMARK,
) -> None:
    """Verify the Reverse Modernizer invariant: seiji_to_modern(gold.seiji) == gold.modern."""
    examples = load_benchmark(benchmark)
    passed = 0
    mismatches: list[tuple[str, str, str, str]] = []

    for ex in examples:
        back = seiji_to_modern(ex.seiji)
        if back == ex.modern:
            passed += 1
        else:
            mismatches.append((ex.id, ex.category, ex.modern, back))

    console.print(f"[bold]Round-trip audit:[/bold] {passed}/{len(examples)} passed ({passed/len(examples)*100:.1f}%)")
    if mismatches:
        table = Table(title="Round-trip mismatches")
        table.add_column("ID")
        table.add_column("Category")
        table.add_column("Expected Modern")
        table.add_column("Reverse Output")
        for mid, cat, exp, got in mismatches:
            table.add_row(mid, cat, exp, got)
        console.print(table)
        raise typer.Exit(code=1)


@app.command("eval-identity")
def eval_identity(
    benchmark: Annotated[Path, typer.Option("--benchmark", "-b")] = DEFAULT_BENCHMARK,
) -> None:
    """Score the trivial identity baseline (no-op) to establish the lower bound."""
    examples = load_benchmark(benchmark)
    report = evaluate_predictions(examples, [ex.modern for ex in examples])

    table = Table(title=f"Identity Baseline on {benchmark.name}")
    table.add_column("Category")
    table.add_column("N", justify="right")
    table.add_column("Exact%", justify="right")
    table.add_column("CharAcc%", justify="right")
    table.add_column("CER%", justify="right")
    for cat, m in sorted(report.by_category.items()):
        table.add_row(
            cat,
            str(m.total),
            f"{m.exact_acc*100:.1f}%",
            f"{m.char_acc*100:.1f}%",
            f"{m.cer*100:.2f}%",
        )
    om = report.overall
    table.add_row(
        "[bold]OVERALL[/bold]",
        f"[bold]{om.total}[/bold]",
        f"[bold]{om.exact_acc*100:.1f}%[/bold]",
        f"[bold]{om.char_acc*100:.1f}%[/bold]",
        f"[bold]{om.cer*100:.2f}%[/bold]",
    )
    console.print(table)


@app.command("eval-symbolic")
def eval_symbolic(
    benchmark: Annotated[Path, typer.Option("--benchmark", "-b")] = DEFAULT_BENCHMARK,
    preset: Annotated[str, typer.Option("--preset", "-p")] = "standard",
    show_failures: Annotated[bool, typer.Option("--failures/--no-failures")] = True,
) -> None:
    """Evaluate the SudachiPy + Master Lexicon symbolic baseline & lattice recall on benchmark."""
    examples = load_benchmark(benchmark)
    profile = PRESETS[preset]
    preds = [convert_symbolic(ex.modern, profile) for ex in examples]
    report = evaluate_predictions(examples, preds)

    # Also measure oracle Lattice Recall (is gold answer reachable inside the candidate lattice?)
    lattice_oracle_hits = 0
    for ex in examples:
        spans = build_lattice(ex.modern, profile)
        # Check exact DP reachability of ex.seiji through span candidates
        gold = ex.seiji
        dp = {0}
        for sp in spans:
            nxt: set[int] = set()
            for pos in dp:
                for cand in sp.candidates:
                    if gold.startswith(cand, pos):
                        nxt.add(pos + len(cand))
            dp = nxt
            if not dp:
                break
        if len(gold) in dp:
            lattice_oracle_hits += 1

    table = Table(title=f"Symbolic Baseline ({preset}) on {benchmark.name}")
    table.add_column("Category")
    table.add_column("N", justify="right")
    table.add_column("Exact%", justify="right")
    table.add_column("CharAcc%", justify="right")
    table.add_column("CER%", justify="right")
    table.add_column("RT%", justify="right")
    for cat, m in sorted(report.by_category.items()):
        table.add_row(
            cat,
            str(m.total),
            f"{m.exact_acc*100:.1f}%",
            f"{m.char_acc*100:.1f}%",
            f"{m.cer*100:.2f}%",
            f"{m.roundtrip_rate*100:.1f}%",
        )
    om = report.overall
    table.add_row(
        "[bold]OVERALL[/bold]",
        f"[bold]{om.total}[/bold]",
        f"[bold]{om.exact_acc*100:.1f}%[/bold]",
        f"[bold]{om.char_acc*100:.1f}%[/bold]",
        f"[bold]{om.cer*100:.2f}%[/bold]",
        f"[bold]{om.roundtrip_rate*100:.1f}%[/bold]",
    )
    console.print(table)
    console.print(
        f"[bold]Lattice Oracle Recall:[/bold] {lattice_oracle_hits}/{len(examples)} "
        f"({lattice_oracle_hits/len(examples)*100:.1f}%)"
    )

    if show_failures and report.failures:
        ft = Table(title=f"Symbolic Baseline Failures ({len(report.failures)})")
        ft.add_column("ID")
        ft.add_column("Cat")
        ft.add_column("Gold")
        ft.add_column("Pred")
        for f in report.failures[:25]:
            ft.add_row(f["id"], f["category"], f["gold"], f["pred"])
        console.print(ft)


if __name__ == "__main__":
    app()
