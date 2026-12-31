"""
Count a pilot frame list again, independently of the picker: frames per continent, night frames, low-resolution
frames, countries, and the constraints (one frame per video and per channel, all from one pool, flags as allowed).

  python tools/gold/check_pilot.py dataset/gold/pilot60_v2.csv --manifest gold_v2/manifest.csv
"""

import argparse
import csv
from collections import Counter, defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("pilot")
    ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.pilot, newline="")))
    good = {}
    for r in csv.DictReader(open(a.manifest, newline="")):
        if r["ok"] == "1":
            good[r["frame"]] = r
    flags = Counter(good[r["frame"]]["flags"] or "none" if r["frame"] in good else "not read" for r in rows)
    sizes = Counter(f"{good[r['frame']]['width']}x{good[r['frame']]['height']}" for r in rows if r["frame"] in good)
    print(f"rows {len(rows)}; videos {len({r['video'] for r in rows})}; channels {len({r['channel'] for r in rows})}; "
          f"countries {len({r['country'] for r in rows})}; pools {dict(Counter(r['gold_pool'] for r in rows))}")
    print(f"manifest flags {dict(flags)}; sizes {dict(sizes)}")
    by = defaultdict(list)
    for r in rows:
        by[r["continent"]].append(r)
    print("| Continent | Frames | Night | Low resolution | Countries |")
    print("|---|---|---|---|---|")
    for c in sorted(by):
        rs = by[c]
        lowres = sum("low_res" in (good.get(r["frame"], {}).get("flags") or "") for r in rs)
        countries = ", ".join(f"{k} {n}" for k, n in sorted(Counter(r["country"] for r in rs).items()))
        print(f"| {c} | {len(rs)} | {sum(r['night'] == '1' for r in rs)} | {lowres} | {countries} |")


if __name__ == "__main__":
    main()
