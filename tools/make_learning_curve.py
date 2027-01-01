"""
Draw the learning curve of the student detector from figures/learning_curve_pilot.json.

  uv run --with plotly==5.24.1 --with kaleido==0.2.1 python tools/make_learning_curve.py

YOLO26m trained on 250, 500, 1,000 and 1,799 Vistas training images, once with the teacher's labels and once with
the human labels of the same images, scored on Vistas held-out (1,397 images) and IDD (500 frames, out of domain),
objects of at least 24 px, each model at its best-F1 threshold. Error bars are 95% bootstrap intervals. Writes
figures/learning_curve_pilot.png and .html (Plotly embedded, so it renders through htmlpreview); hovering a point
shows its F1, interval and threshold. The numbers and how they were made are in the JSON file and in
docs/results.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"

# Same palette and fonts as tools/make_result_figures.py: teacher labels orange, human labels blue.
TEACHER, HUMAN = "#eb6834", "#2a78d6"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FONT = dict(family="Helvetica, Arial, sans-serif", size=13, color=INK)
TITLES = {"vistas": "Vistas held-out (1,397 images)", "idd": "IDD (500 frames, out of domain)"}


def main() -> None:
    data = json.loads((FIG / "learning_curve_pilot.json").read_text(encoding="utf-8"))
    sizes = data["sizes"]
    sets = ("vistas", "idd")
    fig = make_subplots(rows=1, cols=2, subplot_titles=[TITLES[s] for s in sets], horizontal_spacing=0.09)
    for col, name in enumerate(sets, start=1):
        models = data["sets"][name]["models"]
        for kind, colour, label in (("teacher", TEACHER, "teacher labels"), ("human", HUMAN, "human labels")):
            rows = [models[f"{kind}_{n}"] for n in sizes]
            f1 = [r["f1"] for r in rows]
            fig.add_scatter(
                x=sizes, y=f1, mode="lines+markers", name=label, legendgroup=kind, showlegend=col == 1,
                line=dict(color=colour, width=2.5),
                marker=dict(size=9, color=colour, line=dict(color=SURFACE, width=2)),
                error_y=dict(type="data", symmetric=False, array=[r["ci"][1] - r["f1"] for r in rows],
                             arrayminus=[r["f1"] - r["ci"][0] for r in rows], color=colour, thickness=1.2, width=4),
                customdata=[[r["ci"][0], r["ci"][1], r["threshold"]] for r in rows],
                hovertemplate=(f"{label}<br>%{{x}} training images<br>F1 %{{y:.3f}} "
                               "[%{customdata[0]:.3f}, %{customdata[1]:.3f}]<br>threshold %{customdata[2]:.2f}"
                               "<extra></extra>"),
                row=1, col=col,
            )
        fig.update_xaxes(type="log", tickvals=sizes, ticktext=[f"{n:,}" for n in sizes], title_text="training images",
                         showgrid=True, gridcolor=GRID, zeroline=False, row=1, col=col)
        fig.update_yaxes(title_text="F1 (objects of at least 24 px)" if col == 1 else None, tickformat=".2f",
                         showgrid=True, gridcolor=GRID, zeroline=False, row=1, col=col)
    fig.update_layout(
        title=dict(text="Student detector: F1 against the number of training images", x=0.01, xanchor="left",
                   font=dict(size=17, color=INK)),
        font=FONT, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=520, width=1000,
        margin=dict(l=70, r=30, t=80, b=110),
        legend=dict(orientation="h", x=0.5, y=-0.2, xanchor="center", font=dict(color=MUTED)),
    )
    fig.write_html(FIG / "learning_curve_pilot.html", include_plotlyjs=True, full_html=True)
    fig.write_image(FIG / "learning_curve_pilot.png", scale=2)


if __name__ == "__main__":
    main()
