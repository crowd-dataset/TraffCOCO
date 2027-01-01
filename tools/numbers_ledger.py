"""Numbers ledger: where does each number of the paper and the README come from?

  python tools/numbers_ledger.py OUT.csv [--paper paper/main.tex] [--readme README.md]
                                 [--sources docs/results.md evaluation/README.md ...]

Every result number (a decimal such as 0.747 or 81.1, a percentage, or a count of four or more digits) of the
paper's body and of the README is looked up in the source documents, which name the script and the data of
each result. A number found there is only a *candidate* source: the same value occurs there, which
does not prove it is the same quantity (with thousands of numbers in the sources, 81.1 or 4.4 match by chance).
Statuses: ``no_source`` (the value occurs in no source: add it to one or correct it), ``cited`` (on a line that
cites a paper: check it against that paper), ``candidate`` (an exact match with three or more significant
digits) and ``candidate_weak`` (found only as a rounding, 0.879 for 0.88, or fewer than three digits). The proof
that a number is right is an independent recomputation.
Section and table numbers, years, citations, labels and the numbers inside LaTeX commands are skipped.

Writes OUT.csv (document, line, number, status, source, section, context) and prints a summary per document.
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

NUMBER = re.compile(r"(?<![\w.\\{-])(\d{1,3}(?:,\d{3})+|\d+\.\d+|\d+)(\\?%)?(?![\w])")
SKIP_COMMANDS = re.compile(r"\\(?:cite[tp]?|ref|label|eqref|includegraphics|url|href|hspace|vspace|setlength|"
                           r"begin|end|usepackage|documentclass|resizebox|scalebox|definecolor|textcolor|"
                           r"tabcolsep|arraystretch)\s*(?:\[[^\]]*\])?\{[^}]*\}(?:\{[^}]*\})?")


def canon(text: str) -> str:
    """One form per number: no thousands commas, no trailing zeros after a point."""
    text = text.replace(",", "")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def forms(text: str) -> list[tuple[str, bool]]:
    """The number and its roundings to fewer decimals (0.879 is also 0.88 and 0.9), as a paper rounds; each form
    with whether it is a rounding (a weaker match than the exact value)."""
    plain = text.replace(",", "")
    out = [(canon(plain), False)]
    if "." in plain:
        digits = len(plain.split(".")[1])
        for d in range(digits - 1, 0, -1):
            out.append((canon(f"{float(plain):.{d}f}"), True))
    return out


def significant_digits(text: str) -> int:
    """Significant digits of a number as written (0.747 has 3, 81.1 has 3, 4.4 has 2, 13,730 has 5)."""
    digits = text.replace(",", "").replace(".", "").lstrip("0")
    return len(digits)


def is_result(text: str, percent: bool) -> bool:
    """A result number: a decimal, a percentage, or a count of at least four digits that is not a year."""
    plain = text.replace(",", "")
    if "." in plain or percent:
        return True
    if len(plain) >= 4:
        value = int(plain)
        return not (1900 <= value <= 2100)
    return False


def numbers_in(line: str) -> list[tuple[str, bool]]:
    """Result numbers of one line, after removing LaTeX commands that hold numbers that are not results."""
    line = SKIP_COMMANDS.sub(" ", line)
    line = re.sub(r"(?<!\\)%.*$", "", line) if "\\%" not in line else line
    out = []
    for match in NUMBER.finditer(line):
        text, percent = match.group(1), bool(match.group(2))
        if is_result(text, percent):
            out.append((text, percent))
    return out


def index_sources(paths: list[Path]) -> dict[str, list[tuple[str, str, bool]]]:
    """{canonical number: [(file, section heading, found only as a rounding), ...]} over the source documents."""
    found: dict[str, list[tuple[str, str, bool]]] = {}
    for path in paths:
        heading = "(top)"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("#"):
                heading = line.lstrip("#").strip()
            for match in NUMBER.finditer(line):
                for key, rounded in forms(match.group(1)):
                    place = (str(path), heading, rounded)
                    if place not in found.setdefault(key, []):
                        found[key].append(place)
    return found


def body_lines(path: Path) -> list[tuple[int, str]]:
    """Lines of the paper's body (after \\begin{document}); the whole file for other documents."""
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, line in enumerate(lines) if "\\begin{document}" in line), -1) + 1
    return [(i + 1, line) for i, line in enumerate(lines) if i >= start]


def ledger(docs: list[Path], sources: list[Path]) -> list[dict]:
    found = index_sources(sources)
    rows = []
    for doc in docs:
        for number, line in body_lines(doc):
            if doc.suffix == ".tex" and line.lstrip().startswith("%"):
                continue
            for text, percent in numbers_in(line):
                places = found.get(canon(text), [])
                cited = "\\cite" in line
                exact = [p for p in places if not p[2]]
                weak = not exact or significant_digits(text) < 3
                if places:
                    status = "candidate_weak" if weak else "candidate"
                else:
                    status = "cited" if cited else "no_source"
                at = line.find(text)
                rows.append({
                    "document": str(doc), "line": number, "number": text + ("%" if percent else ""),
                    "status": status, "candidate_places": len(places),
                    "source": (exact or places)[0][0] if places else "",
                    "section": (exact or places)[0][1] if places else "",
                    "context": line[max(0, at - 50):at + 40].strip(),
                })
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    parser.add_argument("--paper", default="paper/main.tex")
    parser.add_argument("--readme", default="README.md")
    parser.add_argument("--sources", nargs="+", default=["docs/results.md", "evaluation/README.md",
                                                         "evaluation/student/README.md"])
    args = parser.parse_args(argv)
    docs = [Path(p) for p in (args.paper, args.readme) if Path(p).exists()]
    rows = ledger(docs, [Path(p) for p in args.sources if Path(p).exists()])
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["document"])
        writer.writeheader()
        writer.writerows(rows)
    for doc, counts in sorted({r["document"]: None for r in rows}.items()):
        c = Counter(r["status"] for r in rows if r["document"] == doc)
        print(f"{doc}: {sum(c.values())} numbers: {c['no_source']} with no possible source, {c['cited']} on a line "
              f"with a citation, {c['candidate']} with an exact candidate of 3 or more digits, {c['candidate_weak']} "
              f"with only a weak candidate (a rounding, or fewer than 3 digits)")


if __name__ == "__main__":
    main()
