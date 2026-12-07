"""Table I/O and linearization shared by all modules."""
from pathlib import Path


def read_tabfact_csv(path: str | Path) -> tuple[list[str], list[list[str]]]:
    """TabFact/LogicNLG tables are '#'-separated with a header line."""
    lines = Path(path).read_text(encoding="utf-8").strip().split("\n")
    header = lines[0].split("#")
    rows = [ln.split("#") for ln in lines[1:]]
    rows = [r + [""] * (len(header) - len(r)) if len(r) < len(header) else r[: len(header)] for r in rows]
    return header, rows


def linearize(header: list[str], rows: list[list[str]], caption: str = "",
              max_rows: int | None = None, highlight: set[tuple[int, int]] | None = None) -> str:
    """Markdown-style linearization used in LLM prompts.

    Highlighted cells (row, col) are wrapped as [[value]] so M2 can see M1's plan.
    """
    out = [f"caption: {caption}"] if caption else []
    out.append("| row | " + " | ".join(header) + " |")
    for r, row in enumerate(rows[:max_rows] if max_rows else rows):
        cells = [f"[[{v}]]" if highlight and (r, c) in highlight else v for c, v in enumerate(row)]
        out.append(f"| {r} | " + " | ".join(cells) + " |")
    return "\n".join(out)
