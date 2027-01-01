"""
Build the README result figures from figures/results.json.

  uv run --with plotly==5.24.1 --with kaleido==0.2.1 python tools/make_result_figures.py

Writes, in figures/, each figure twice: a PNG for the README and an HTML
version with Plotly embedded (so it renders through htmlpreview), where
hovering a mark shows its exact numbers:

  baselines_f1       F1 of the pipeline and of six baseline detectors, Vistas and IDD
  precision_recall   precision against recall of every baseline at each score threshold,
                     and the pipeline's two exports
  fine_labels        fine-class accuracy with the scene VLM alone and with the specialist steps
  per_group          per-group F1 on Vistas, pipeline against the merged supervised detectors
  idd_compare, vistas_compare
                     zoomable versions of the qualitative comparison images

and, from the generated table of boxes against human labels in docs/results.md
(evaluation/score_table.py), the figures of both configurations of the pipeline:

  boxes_f1           F1 for objects of at least 24 px of every method in that table, Vistas and IDD
  boxes_operating_points
                     precision against recall of every method in that table; the trained
                     detector alone with all its boxes and at its two raised score thresholds

With --table-only only these two are made. The numbers in results.json come from
the scripts named in its "_about" field and in evaluation/README.md.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

# Reference palette (dataviz skill): ours = orange, strongest baseline = blue, others grey.
OURS, MERGED, OTHER, PALE = "#eb6834", "#2a78d6", "#8a8984", "#c9c8c3"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FONT = dict(family="Helvetica, Arial, sans-serif", size=13, color=INK)


def style(fig: go.Figure, title: str, height: int, width: int = 1000) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0.01, xanchor="left", font=dict(size=16)),
        font=FONT, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height, width=width,
        margin=dict(l=20, r=20, t=70, b=50), hoverlabel=dict(font=dict(size=12)),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


def save(fig: go.Figure, name: str) -> None:
    fig.write_html(FIG / f"{name}.html", include_plotlyjs=True, full_html=True)
    fig.write_image(FIG / f"{name}.png", scale=2)
    print(f"figures/{name}.png, .html")


def colour(method: str) -> str:
    if method.startswith("TraffCOCO"):
        return OURS
    if method.startswith("YOLO11x + "):
        return MERGED
    return OTHER


def baselines_f1(d: dict) -> None:
    rows = d["f1"]["rows"]
    names = list(rows)[::-1]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Mapillary Vistas (1,397 held-out images)",
                                        "IDD, India (500 frames; no part of the pipeline trained on it)"))
    for col, k in ((1, 1), (2, 3)):
        vals = [rows[n][k] for n in names]
        fig.add_bar(
            y=names, x=vals, orientation="h", marker=dict(color=[colour(n) for n in names], line=dict(width=0)),
            text=[f"{v:.3f}" for v in vals], textposition="outside", textfont=dict(color=INK, size=12),
            hovertemplate="%{y}<br>F1 %{x:.3f}<extra></extra>", showlegend=False, row=1, col=col,
        )
        fig.update_xaxes(range=[0, 0.85], title_text="F1, objects of at least 24 px", row=1, col=col)
    style(fig, "Box F1 against human labels (coarse groups, IoU 0.5); baselines at their best threshold", 470)
    fig.update_layout(bargap=0.35)
    save(fig, "baselines_f1")


DASH = {
    "Grounding DINO": "dot", "OWLv2": "dash", "YOLO-World": "dashdot", "YOLO11x": "longdash", "Mask2Former": "solid",
}


def precision_recall(d: dict) -> None:
    pr = d["pr_min_side_24"]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("Mapillary Vistas (held-out)", "IDD (out of domain)"))
    for col, key in ((1, "vistas"), (2, "idd")):
        for method, pts in pr[key]["baselines"].items():
            pts = sorted(pts, key=lambda p: p[2])
            merged = method.startswith("YOLO11x + ")
            supervised = method in ("Mask2Former", "YOLO11x")
            c = MERGED if merged else (OTHER if supervised else PALE)
            fig.add_scatter(
                x=[p[2] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name=method,
                line=dict(color=c, width=2.5 if merged else 2, dash="solid" if merged else DASH[method]),
                marker=dict(size=6 if merged else 4, color=c),
                customdata=[p[0] for p in pts], legendgroup=method, showlegend=col == 1,
                hovertemplate=f"{method}<br>threshold %{{customdata:.2f}}<br>recall %{{x:.1f}}%<br>"
                              "precision %{y:.1f}%<extra></extra>",
                row=1, col=col,
            )
            if merged:
                top = max(pts, key=lambda p: p[1])
                fig.add_annotation(x=top[2], y=top[1], text="YOLO11x + Mask2Former", showarrow=False,
                                   xanchor="right", yanchor="bottom", xshift=-4, yshift=4,
                                   font=dict(size=12, color=MERGED), row=1, col=col)
        for label, (p, r) in pr[key]["ours"].items():
            fig.add_scatter(
                x=[r], y=[p], mode="markers", name=f"TraffCOCO, {label}", legendgroup=label,
                marker=dict(size=15, color=OURS, symbol="diamond" if label == "full" else "star",
                            line=dict(color=SURFACE, width=2)),
                showlegend=col == 1, hovertemplate=f"TraffCOCO, {label}<br>recall %{{x:.1f}}%<br>"
                                                   "precision %{y:.1f}%<extra></extra>",
                row=1, col=col,
            )
            fig.add_annotation(x=r, y=p, text=f"TraffCOCO, {label} export", showarrow=False, xanchor="left",
                               xshift=11, font=dict(size=12, color=INK), row=1, col=col)
        fig.update_xaxes(range=[25, 90], title_text="Recall (%)", row=1, col=col)
        fig.update_yaxes(range=[35, 95], title_text="Precision (%)", row=1, col=col)
    style(fig, "Precision and recall, objects of at least 24 px: each baseline at every score threshold", 560, 1150)
    fig.update_layout(legend=dict(orientation="h", y=-0.18, x=0))
    save(fig, "precision_recall")


def fine_labels(d: dict) -> None:
    rows = d["fine_labels"]["rows"]
    names = list(rows)[::-1]
    fig = go.Figure()
    for i, (label, c) in enumerate((("Scene VLM alone", PALE), ("With the specialist step", MERGED))):
        vals = [rows[n][i] for n in names]
        fig.add_bar(y=names, x=vals, orientation="h", name=label, marker=dict(color=c, line=dict(width=0)),
                    text=[f"{v:.1f}%" for v in vals], textposition="outside", textfont=dict(color=INK, size=12),
                    hovertemplate=f"%{{y}}<br>{label}: %{{x:.1f}}%<extra></extra>")
    fig.update_xaxes(range=[0, 110], title_text="Fine class right, share of matched boxes (%)")
    style(fig, "Fine labels against human labels", 430)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, legend=dict(orientation="h", y=-0.22, x=0))
    save(fig, "fine_labels")


def per_group(d: dict) -> None:
    rows = {k: v for k, v in d["per_group_vistas_24"]["rows"].items()}
    names = sorted(rows, key=lambda n: rows[n][3])
    fig = go.Figure()
    for n in names:
        o, m = rows[n][3], rows[n][6]
        if m is not None:
            fig.add_scatter(x=[o, m], y=[n, n], mode="lines", line=dict(color=GRID, width=3),
                            showlegend=False, hoverinfo="skip")
    for label, idx, c, sym in (("TraffCOCO, full export", 3, OURS, "diamond"),
                               ("YOLO11x + Mask2Former", 6, MERGED, "circle")):
        ns = [n for n in names if rows[n][idx] is not None]
        p_i, r_i = idx - 2, idx - 1
        fig.add_scatter(
            x=[rows[n][idx] for n in ns], y=ns, mode="markers", name=label,
            marker=dict(size=12, color=c, symbol=sym, line=dict(color=SURFACE, width=2)),
            customdata=[[rows[n][p_i], rows[n][r_i], rows[n][0]] for n in ns],
            hovertemplate=f"%{{y}} ({label})<br>F1 %{{x:.3f}}<br>"
                          "precision %{customdata[0]:.1f}%, "
                          "recall %{customdata[1]:.1f}%<br>%{customdata[2]} labelled objects<extra></extra>",
        )
    fig.update_xaxes(range=[0, 1], title_text="F1, objects of at least 24 px")
    fig.update_yaxes(categoryorder="array", categoryarray=names)
    style(fig, "Per group on Mapillary Vistas (held-out): pipeline against the merged supervised detectors", 560)
    fig.update_layout(legend=dict(orientation="h", y=-0.14, x=0))
    save(fig, "per_group")


def image_viewer(name: str, title: str) -> None:
    path = FIG / f"{name}.jpg"
    uri = "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()
    from PIL import Image

    w, h = Image.open(path).size
    fig = go.Figure(go.Image(source=uri, hoverinfo="skip"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    style(fig, title, round(1000 * h / w) + 80)
    fig.write_html(FIG / f"{name}.html", include_plotlyjs=True, full_html=True)
    print(f"figures/{name}.html")


TABLE = "boxes against human labels, two configurations"


def table_rows(path: Path = ROOT / "docs" / "results.md") -> list[dict]:
    """The rows with numbers of the generated table between its markers: method, trained on, and per set the F1 at
    all sizes and (P, R, F1) for objects of at least 24 px."""
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {TABLE}: start -->", f"<!-- {TABLE}: end -->"
    if start not in text:
        raise SystemExit(f"{path}: no generated table '{TABLE}' (write it with evaluation/score_table.py --docs)")
    block = text[text.index(start):text.index(end)]
    rows = []
    for line in block.splitlines():
        cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
        if len(cells) != 6 or cells[0] in ("Method", "---"):
            continue
        try:
            row = {"method": cells[0], "trained": cells[1]}
            for key, a, b in (("vistas", 2, 3), ("idd", 4, 5)):
                row[key] = {"all": float(cells[a]), "24": tuple(float(x) for x in cells[b].split("/"))}
        except ValueError:
            print(f"  {cells[0]}: no numbers, not drawn")
            continue
        rows.append(row)
    return rows


def kind(row: dict) -> str:
    if row["method"].startswith("TraffCOCO"):
        return "ours"
    if row["method"].startswith("Trained detector alone"):
        return "detector"
    return "baseline"


KIND_COLOUR = {"ours": OURS, "detector": MERGED, "baseline": OTHER}


def boxes_f1(rows: list[dict]) -> None:
    rows = rows[::-1]
    names = [r["method"] for r in rows]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=("Mapillary Vistas (held-out images)", "IDD, India (no part trained on it)"))
    for col, key in ((1, "vistas"), (2, "idd")):
        vals = [r[key]["24"][2] for r in rows]
        fig.add_bar(
            y=names, x=vals, orientation="h", marker=dict(color=[KIND_COLOUR[kind(r)] for r in rows],
                                                          line=dict(width=0)),
            text=[f"{v:.3f}" for v in vals], textposition="outside", textfont=dict(color=INK, size=12),
            customdata=[[r[key]["24"][0], r[key]["24"][1], r["trained"]] for r in rows],
            hovertemplate="%{y}<br>trained on: %{customdata[2]}<br>precision %{customdata[0]:.1f}%<br>"
                          "recall %{customdata[1]:.1f}%<br>F1 %{x:.3f}<extra></extra>",
            showlegend=False, row=1, col=col,
        )
        fig.update_xaxes(range=[0, 0.95], title_text="F1, objects of at least 24 px", row=1, col=col)
        for r, v in zip(rows, vals):
            print(f"boxes_f1, {key}: {r['method']}: F1 {v:.3f}")
    style(fig, "Box F1 against human labels (coarse groups, IoU 0.5); baselines at their best threshold",
          60 + 30 * len(rows), 1150)
    fig.update_layout(bargap=0.3)
    save(fig, "boxes_f1")


def boxes_operating_points(rows: list[dict]) -> None:
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                        subplot_titles=("Mapillary Vistas (held-out images)", "IDD, India (no part trained on it)"))
    for col, key in ((1, "vistas"), (2, "idd")):
        for f1 in (0.5, 0.6, 0.7, 0.8):
            r = [x / 2 for x in range(int(100 * f1 / (2 - f1)) * 2 + 2, 200)]
            fig.add_scatter(x=r, y=[f1 * x / (2 * x / 100 - f1) for x in r], mode="lines", hoverinfo="skip",
                            line=dict(color=GRID, width=1), showlegend=False, row=1, col=col)
            fig.add_annotation(x=91, y=f1 * 91 / (1.82 - f1), text=f"F1 {f1}", showarrow=False, xanchor="left",
                               xshift=-28, font=dict(size=10, color=MUTED), row=1, col=col)
        det = [r for r in rows if kind(r) == "detector"]
        fig.add_scatter(x=[r[key]["24"][1] for r in det], y=[r[key]["24"][0] for r in det], mode="lines",
                        line=dict(color=MERGED, width=1.5, dash="dot"), hoverinfo="skip", showlegend=False,
                        row=1, col=col)
        for r in rows:
            p, rec, f1 = r[key]["24"]
            k = kind(r)
            symbol = {"ours": "star" if "high precision" in r["method"] else "diamond", "detector": "square",
                      "baseline": "circle"}[k]
            fig.add_scatter(
                x=[rec], y=[p], mode="markers", name=r["method"], legendgroup=r["method"],
                showlegend=col == 1 and k != "baseline",
                marker=dict(size={"ours": 15, "detector": 11, "baseline": 8}[k], symbol=symbol,
                            color=(MERGED if k == "detector" else OURS if "trained detector" in r["method"]
                                   else "#f2a27f" if k == "ours" else OTHER),
                            line=dict(color=SURFACE, width=1.5)),
                hovertemplate=f"{r['method']}<br>trained on: {r['trained']}<br>recall %{{x:.1f}}%<br>"
                              f"precision %{{y:.1f}}%<br>F1 {f1:.3f}<extra></extra>",
                row=1, col=col,
            )
            print(f"boxes_operating_points, {key}: {r['method']}: P {p:.1f} R {rec:.1f} F1 {f1:.3f}")
        fig.update_xaxes(range=[30, 92], title_text="Recall (%)", row=1, col=col)
        fig.update_yaxes(range=[15, 95], title_text="Precision (%)", row=1, col=col)
    style(fig, "Precision and recall, objects of at least 24 px (grey: baselines; hover for names)", 640, 1300)
    fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
    save(fig, "boxes_operating_points")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table-only", action="store_true",
                    help="make only the figures of the generated table in docs/results.md")
    a = ap.parse_args()
    rows = table_rows()
    print(f"read the generated table '{TABLE}' of docs/results.md ({len(rows)} rows with numbers)")
    boxes_f1(rows)
    boxes_operating_points(rows)
    if a.table_only:
        return
    d = json.loads((FIG / "results.json").read_text())
    baselines_f1(d)
    precision_recall(d)
    fine_labels(d)
    per_group(d)
    image_viewer("idd_compare", "IDD: TraffCOCO (left) and YOLO11x + Mask2Former (right). "
                                "Green matched, red false, yellow missed. Zoom with the mouse.")
    image_viewer("vistas_compare", "Mapillary Vistas (held-out): TraffCOCO (left) and YOLO11x + Mask2Former "
                                   "(right). Green matched, red false, yellow missed.")


if __name__ == "__main__":
    main()
