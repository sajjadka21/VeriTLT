"""The three QLoRA adapters of VeriTlT on ONE base model (Qwen2.5-Coder-7B-Instruct, 4-bit).

  m2         plan -> LF      table with [[marked cells]] + logic type      -> value-free LF ('?' filled by execution)
  m3         LF -> text      table with [[marked cells]] + filled LF       -> sentence
  m2auto     type -> LF      table WITHOUT marks + logic type               -> value-free LF   (automatic content selection:
                                                                               the table alone; see scripts/auto_cs.py)
  backparse  text -> LF      table (no marks) + sentence                    -> value-free LF   (first version)
  backparse_v text -> LF     table (no marks) + sentence                    -> LF WITH the values the sentence states
                                                                               (M4's round trip; see below)

Why backparse_v: a value-free parse has '?' where the sentence states a value, and '?' is filled by EXECUTION, so
"there were ELEVEN occasions" (wrong) is parsed as eq{count{...};?} -> filled with the true 12 -> the round trip
passes. Measured on injected corruptions: entity / number swaps were caught only 45% / 36% of the time. A verifier
must read the values from the text, not compute them; value-free LFs are right for GENERATION (M2), not here.

M4's round trip: the sentence M3 wrote is parsed back to an LF; it is kept only if that LF, filled and executed,
says the same thing on the table as the planned LF. One base in memory, adapters swapped per stage.
Training data for all three: Logic2Text train examples whose gold LF passes check() (true, not degenerate).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from veritlt.data.tables import linearize
from veritlt.parser import m2

SYSTEM_M3 = ("You write one English sentence that states exactly what the logical form (LF) says about the table. "
             "Cells marked [[...]] are the ones the LF uses. Do not add any other fact. Answer with the sentence only.")
SYSTEM_BPV = ("You translate a statement about a table into a logical form (LF) that expresses it. "
              "Copy every value exactly as the statement gives it, even if the table says otherwise. "
              "Answer with the LF only.")
SYSTEM_BP = ("You translate a statement about a table into a logical form (LF) that expresses it. "
             "Write '?' for a value that must be computed (it is filled by executing the LF). Answer with the LF only.")


def build_user_m3(ex, max_rows: int | None = None) -> str:
    """ex.lf = the filled LF to verbalize (gold in training, M2's FCR pick at inference)."""
    return "\n".join([f"logical form: {m2.normalize(ex.lf)}",
                      linearize(ex.header, ex.rows, caption=ex.caption, max_rows=max_rows,
                                highlight=ex.gold_cells("traced"))])


def build_user_m2auto(ex, max_rows: int | None = None) -> str:
    """No marked cells: the model chooses the content itself; the logic type is the only control."""
    return "\n".join([f"logic type: {ex.logic_type}",
                      linearize(ex.header, ex.rows, caption=ex.caption, max_rows=max_rows)])


SYSTEM_M2AUTO = ("You read a table and write a logical form (LF) for an interesting statement of the given logic type "
                 "that is TRUE on the table. Write '?' for a value that must be computed (it is filled by executing the "
                 "LF). Answer with the LF only.")


def build_user_bp(ex, max_rows: int | None = None) -> str:
    """ex.sent = the statement to parse. No marked cells: the parser must find them from the text."""
    return "\n".join([f"statement: {ex.sent.strip()}",
                      linearize(ex.header, ex.rows, caption=ex.caption, max_rows=max_rows)])


SYSTEM_DIRECT = ("You read a table and write the requested number of different statements about it, one per line. "
                 "Each statement must be true on the table and should involve logical reasoning over the table "
                 "(counting, comparison, superlatives, aggregation, uniqueness, majority or ordinal facts). "
                 "Answer with the statements only.")


def build_user_direct(ex, max_rows: int | None = None) -> str:
    """Same-backbone baseline (no LFs): ex.logic_type carries the number of statements, ex.sent the references
    joined by newlines (LogicNLG train)."""
    return "\n".join([f"number of statements: {ex.logic_type}",
                      linearize(ex.header, ex.rows, caption=ex.caption, max_rows=max_rows)])


@dataclass(frozen=True)
class Task:
    name: str
    system: str
    build: Callable
    target: Callable          # ex -> training target string
    out_tag: str
    max_new: int              # generation budget


TASKS = {
    "m2": Task("m2", m2.SYSTEM, m2.build_user, lambda e: m2.normalize(e.lf_valuefree), "LF", 192),
    "m3": Task("m3", SYSTEM_M3, build_user_m3, lambda e: " ".join(e.sent.split()), "Sentence", 64),
    "m2auto": Task("m2auto", SYSTEM_M2AUTO, build_user_m2auto, lambda e: m2.normalize(e.lf_valuefree), "LF", 192),
    "backparse": Task("backparse", SYSTEM_BP, build_user_bp, lambda e: m2.normalize(e.lf_valuefree), "LF", 192),
    "backparse_v": Task("backparse_v", SYSTEM_BPV, build_user_bp, lambda e: m2.normalize(e.lf), "LF", 192),
    # same-backbone, no-LF baseline: table -> all statements at once (LogicNLG train references, one per line)
    "direct": Task("direct", SYSTEM_DIRECT, build_user_direct, lambda e: e.sent.strip(), "Statements", 448),
}


def prompt_for(tok, task: Task, ex, max_tokens: int) -> str:
    user = m2.fit_rows(tok, ex, max_tokens, build=task.build, system=task.system)
    return m2.render(tok, user, system=task.system, out_tag=task.out_tag)[0]


def full_for(tok, task: Task, ex, max_tokens: int) -> tuple[str, str]:
    user = m2.fit_rows(tok, ex, max_tokens, build=task.build, system=task.system)
    return m2.render(tok, user, task.target(ex), system=task.system, out_tag=task.out_tag)


def with_lf(ex, lf: str):
    """Copy of ex whose LF is replaced (M3 at inference verbalizes M2's filled LF)."""
    return replace(ex, lf=lf)


def with_lf_traced(ex, lf: str):
    """Copy of ex whose LF is replaced AND whose marked cells are the cells that LF reads (executor trace, the same
    procedure that produced the training marks). Used by automatic CS: there are no human marks, and M3 was
    trained to see the plan's cells marked [[...]]."""
    from veritlt.lf.executor import run
    _, cells = run(m2.normalize(lf), ex.header, ex.rows)
    return replace(ex, lf=lf, cs_cells=sorted([r, c] for r, c in cells))


def with_sent(ex, sent: str):
    """Copy of ex whose sentence is replaced (the back-parser reads M3's sentence)."""
    return replace(ex, sent=sent)
