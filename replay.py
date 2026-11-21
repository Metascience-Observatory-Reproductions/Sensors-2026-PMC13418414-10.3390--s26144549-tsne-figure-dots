"""Regenerate the 1600 dots of Figure 2 (both t-SNE panels) with NumPy's default_rng(7).

Paper: "Hyperbolic Hypergraph Neural Networks for Hierarchical Fault Diagnosis in Rotating Machinery",
Sensors 26(14), 4549, 2026. https://doi.org/10.3390/s26144549

Figure 2 plots 20 groups of 80 points: 10 classes (Normal; inner race IR, outer race OR and ball fault BA,
each at severities 007, 014, 021) in panel (a) "HGNN (Euclidean)" and again in panel (b) "H2GNN
(Hyperbolic, Ours)". The points are read from the vector graphics of the article PDF by
extract_figure_points.py. This script draws them from one stream:

    rng = np.random.default_rng(7)
    for panel in (a, b):
        for group in the 10 classes in the order of the legend:
            x = rng.normal(centre_x, sd_x, 80)       # stream positions 160k   ... 160k+79
            y = rng.normal(centre_y, sd_y, 80)       # stream positions 160k+80 ... 160k+159

and converts plot units to PDF points the way a plotting library with default 5% axis margins does:
the axes rectangle (axes_frames.csv, read from the PDF) spans 1.1 x the range of the plotted values.
Nothing is fitted to the dots: the 80 centres and spreads below are round numbers (multiples of 0.05)
and the axes rectangle is taken from the PDF.

A dot position in a PDF has no printed digits (coordinates are stored to about 0.0001 pt for these
values), so the comparison uses TOL = 0.001 pt (a dot is about 3.9 pt wide) instead of a printed
rounding step.

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2026-PMC13418414-10.3390--s26144549-tsne-figure-dots.csv"
FRAMES = HERE / "axes_frames.csv"
TOL = 0.001            # pt
SEED = 7
N = 80                 # points per group

# class, severity, centre x, centre y, sd x, sd y (plot units); legend order, panel (a) then (b)
SPEC = {
    "a": [("Normal", "", 0, 0, .5, .5),
          ("IR", "007", -7, -4, .6, .6), ("IR", "014", -8.5, -6, .6, .6), ("IR", "021", -10, -8, .6, .6),
          ("OR", "007", 6, -4.5, .6, .6), ("OR", "014", 7.5, -6.5, .6, .6), ("OR", "021", 9, -8.5, .6, .6),
          ("BA", "007", -1.5, -13, 2.2, 2.0), ("BA", "014", .5, -13.5, 2.2, 2.0), ("BA", "021", 2, -12.5, 2.2, 2.0)],
    "b": [("Normal", "", 0, 0, .35, .35),
          ("IR", "007", -6.5, -3.5, .4, .4), ("IR", "014", -8.5, -5.5, .4, .4), ("IR", "021", -10.5, -7.5, .4, .4),
          ("OR", "007", 6.5, -4, .4, .4), ("OR", "014", 8.5, -6, .4, .4), ("OR", "021", 10, -8, .4, .4),
          ("BA", "007", -3, -14, .45, .45), ("BA", "014", 0, -16, .45, .45), ("BA", "021", 3, -14, .45, .45)],
}


def generate():
    """{panel: (u, v)} plot-unit values, arrays of shape (10, 80), drawn in stream order."""
    rng = np.random.default_rng(SEED)
    out = {}
    for panel, spec in SPEC.items():
        u, v = np.empty((len(spec), N)), np.empty((len(spec), N))
        for k, (_, _, cx, cy, sx, sy) in enumerate(spec):
            u[k] = rng.normal(cx, sx, N)
            v[k] = rng.normal(cy, sy, N)
        out[panel] = (u, v)
    return out


def to_pdf(u, v, frame):
    """Plot units -> PDF points for an axes rectangle with 5% margins around the plotted values."""
    x0, x1, top, bottom = frame
    r = u.max() - u.min()
    x = x0 + (u - u.min() + 0.05 * r) / (1.1 * r) * (x1 - x0)
    r = v.max() - v.min()
    y = bottom - (v - v.min() + 0.05 * r) / (1.1 * r) * (bottom - top)
    return x, y


def main():
    frames = {r["panel"]: tuple(float(r[k]) for k in ("x0_pt", "x1_pt", "top_pt", "bottom_pt"))
              for r in csv.DictReader(open(FRAMES))}
    pub = {}
    for r in csv.DictReader(open(DATA)):
        pub[(r["panel"], r["class"], r["severity"], int(r["dot"]))] = (float(r["x_pt"]), float(r["y_pt"]))
    gen = generate()
    rows, worst, n_ok, n_all = [], 0.0, 0, 0
    for p, (u, v) in gen.items():
        gx, gy = to_pdf(u, v, frames[p])
        for k, (cls, sev, *_ ) in enumerate(SPEC[p]):
            for i in range(N):
                px, py = pub[(p, cls, sev, i + 1)]
                dx, dy = px - gx[k, i], py - gy[k, i]
                for d in (dx, dy):
                    n_all += 1
                    n_ok += abs(d) <= TOL
                    worst = max(worst, abs(d))
                rows.append({"panel": p, "class": cls, "severity": sev, "dot": i + 1,
                             "stream_position_x": 160 * (k + 10 * (p == "b")) + i,
                             "stream_position_y": 160 * (k + 10 * (p == "b")) + N + i,
                             "x_published": repr(px), "x_generated": repr(float(gx[k, i])), "x_diff": f"{dx:.2e}",
                             "y_published": repr(py), "y_generated": repr(float(gy[k, i])), "y_diff": f"{dy:.2e}"})
    with open(HERE / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"largest |published - generated| = {worst:.2e} pt")
    print(f"{n_ok} of {n_all} plotted coordinates ({len(rows)} dots) reproduced within {TOL} pt by "
          f"numpy default_rng({SEED}).normal()")
    sys.exit(0 if n_ok == n_all else 1)


if __name__ == "__main__":
    main()
