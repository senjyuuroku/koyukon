"""CLI utilities for the Reverse Modernizer."""

from __future__ import annotations

import sys

import typer

from seiji_seikana.orthography.reverse import seiji_to_modern

app = typer.Typer(help="Deterministic Reverse Modernizer (正字・正仮名 -> 新字体・現代仮名遣い).")


@app.command()
def convert(
    text: str | None = typer.Argument(None, help="Text to modernize (reads stdin if omitted)."),
    keep_kakikae: bool = typer.Option(False, "--keep-kakikae", help="Do not reverse 書きかえ."),
    large_sokuon: bool = typer.Option(
        False, "--large-sokuon", help="Also normalize pre-war large sokuon (言つて -> 言って)."
    ),
) -> None:
    """Convert 正字・正仮名 input into modern 新字体・現代仮名遣い."""
    src = text if text is not None else sys.stdin.read()
    out = seiji_to_modern(
        src,
        reverse_kakikae=not keep_kakikae,
        normalize_large_sokuon=large_sokuon,
    )
    typer.echo(out, nl=text is not None)


if __name__ == "__main__":
    app()
