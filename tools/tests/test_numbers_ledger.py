"""Tests of tools/numbers_ledger.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numbers_ledger as N  # noqa: E402


def test_canonical_forms_and_roundings():
    assert N.canon("84,626") == "84626" and N.canon("0.750") == "0.75" and N.canon("12.0") == "12"
    assert N.forms("0.879") == [("0.879", False), ("0.88", True), ("0.9", True)]
    assert N.forms("13,730") == [("13730", False)]
    assert [N.significant_digits(x) for x in ("0.747", "81.1", "4.4", "13,730", "0.05")] == [3, 3, 2, 5, 1]


def test_result_numbers_skip_years_small_integers_and_commands():
    line = r"In 2026 the F1 is 0.747 on 1,397 images (\cref{tab:x}, Section 3, \cite{a2024}) and 81.1\% precise."
    assert [t for t, _ in N.numbers_in(line)] == ["0.747", "1,397", "81.1"]
    assert N.numbers_in(r"\label{fig:12} \vspace{2mm} 7 groups") == []


def test_ledger_traces_rounded_values_and_marks_citations(tmp_path):
    source = tmp_path / "results.md"
    source.write_text("# Boxes\nF1 0.879 on 13,730 matches\n", encoding="utf-8")
    paper = tmp_path / "main.tex"
    paper.write_text("\\begin{document}\nIoU 0.88 and 13,730 pairs; 0.879 here; 0.42 elsewhere\n"
                     "X has 3,847 h~\\cite{x}\n", encoding="utf-8")
    rows = N.ledger([paper], [source])
    got = {(r["number"], r["status"], r["section"]) for r in rows}
    assert got == {("0.88", "candidate_weak", "Boxes"), ("13,730", "candidate", "Boxes"),
                   ("0.879", "candidate", "Boxes"), ("0.42", "no_source", ""), ("3,847", "cited", "")}
