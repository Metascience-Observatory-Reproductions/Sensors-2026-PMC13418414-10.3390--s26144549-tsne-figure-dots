"""Read the plotted dots of Figure 2 (and the curves of Figure 3) out of the article PDF.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3390--s26144549.pdf (open access, not redistributed with this repository).
Writes three CSV files that the other scripts read:

  <name>.csv          one row per plotted dot of Figure 2 (page 11): panel, class, severity, marker
                      shape, dot number, draw order, and the PDF coordinates (pt) of the dot centre
  axes_frames.csv     the rectangle of each panel's axes (white background), PDF coordinates in pt
  figure3_curves.csv  the two learned-curvature curves of Figure 3 (page 12): epoch and curvature

How it works: every dot of Figure 2 is a filled marker with 82% opacity: a circle (8 path items), a
square (1 item) or a triangle (3 items). Its centre is the centre of its bounding box, which is the
marker position of the plotting library. Colour gives the class (the legend of the figure: Normal,
IR, OR, BA) and the shape the severity (circle 007, square 014, triangle 021; the Normal class has only
circles). Dots are kept in the order in which the PDF draws them. The panel of a dot is the axes
rectangle that contains it. Figure 3 is calibrated from its tick marks and tick labels.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26144549.pdf"
NAME = "Sensors-2026-PMC13418414-10.3390--s26144549-tsne-figure-dots"
CLASS_OF_FILL = {(0.149, 0.275, 0.325): "Normal", (0.165, 0.616, 0.561): "IR",
                 (0.914, 0.769, 0.416): "OR", (0.906, 0.435, 0.318): "BA"}
SHAPE_OF_ITEMS = {8: "circle", 1: "square", 3: "triangle"}
SEVERITY_OF_SHAPE = {"circle": "007", "square": "014", "triangle": "021"}
PANELS = ["a", "b"]          # left to right: (a) HGNN (Euclidean), (b) H2GNN (Hyperbolic)


def figure2(doc):
    page = doc[10]
    drawings = page.get_drawings()
    frames = sorted((d["rect"] for d in drawings if d["type"] == "f" and d["fill"] == (1.0, 1.0, 1.0)
                     and d["fill_opacity"] == 1.0 and 199 < d["rect"].width < 201), key=lambda r: r.x0)
    assert len(frames) == 2, frames
    dots = []
    for d in drawings:
        if d["type"] == "f" and d["fill_opacity"] is not None and abs(d["fill_opacity"] - 0.82) < 0.01:
            r = d["rect"]
            fill = tuple(round(c, 3) for c in d["fill"])
            shape = SHAPE_OF_ITEMS[len(d["items"])]
            cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            panel = next(i for i, f in enumerate(frames) if f.x0 <= cx <= f.x1 and f.y0 <= cy <= f.y1)
            dots.append((d["seqno"], panel, CLASS_OF_FILL[fill], shape, cx, cy))
    dots.sort()
    rows, count = [], {}
    for seq, panel, cls, shape, cx, cy in dots:
        key = (panel, cls, shape)
        count[key] = count.get(key, 0) + 1
        rows.append({"figure": "Figure 2", "panel": PANELS[panel], "class": cls,
                     "severity": "" if cls == "Normal" else SEVERITY_OF_SHAPE[shape], "shape": shape,
                     "dot": count[key], "draw_order": seq, "x_pt": repr(cx), "y_pt": repr(cy)})
    return rows, frames, count


def figure3(doc):
    page = doc[11]
    words = page.get_text("words")
    xt, yt = [], []                                    # (pt, label) of the tick marks
    for d in page.get_drawings():
        if d["type"] == "fs" and len(d["items"]) == 1 and d["width"] and d["rect"].width > 2.5 and d["rect"].height == 0:
            # tick mark left of the y axis: label to its left
            lab = [w for w in words if abs((w[1] + w[3]) / 2 - d["rect"].y0) < 3 and w[2] < d["rect"].x0 - 1
                   and w[4].replace(".", "").isdigit()]
            if lab:
                yt.append((d["rect"].y0, float(lab[0][4])))
        elif d["type"] == "fs" and len(d["items"]) == 1 and d["rect"].width == 0 and d["rect"].height > 2.5 \
                and d["rect"].height < 3.2:
            lab = [w for w in words if abs((w[0] + w[2]) / 2 - d["rect"].x0) < 3 and w[1] > d["rect"].y1
                   and w[4].isdigit()]
            if lab:
                xt.append((d["rect"].x0, float(lab[0][4])))
    bx, ax_ = np.polyfit([t[0] for t in xt], [t[1] for t in xt], 1)   # epoch = ax_ + bx * x_pt
    by, ay = np.polyfit([t[0] for t in yt], [t[1] for t in yt], 1)    # c = ay + by * y_pt
    curves = {}
    for d in page.get_drawings():
        if d["type"] == "s" and d["width"] and abs(d["width"] - 1.566) < 0.01 and len(d["items"]) > 50:
            pts = [(it[1].x, it[1].y) for it in d["items"]] + [(d["items"][-1][2].x, d["items"][-1][2].y)]
            curves["CWRU" if d["color"][2] > 0.6 else "MFPT"] = pts
    rows = []
    for name, pts in curves.items():
        for x, y in pts:
            rows.append({"series": name, "epoch": f"{ax_ + bx * x:.3f}", "curvature": f"{ay + by * y:.5f}",
                         "x_pt": repr(x), "y_pt": repr(y)})
    return rows, len(xt), len(yt)


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    doc = fitz.open(str(PDF))
    rows, frames, count = figure2(doc)
    write(HERE / f"{NAME}.csv", rows)
    write(HERE / "axes_frames.csv", [{"panel": PANELS[i], "x0_pt": repr(f.x0), "x1_pt": repr(f.x1),
                                      "top_pt": repr(f.y0), "bottom_pt": repr(f.y1)}
                                     for i, f in enumerate(frames)])
    print(f"Figure 2: {len(rows)} dots in {len(count)} groups (dots per group: {sorted(set(count.values()))}); "
          f"wrote {NAME}.csv and axes_frames.csv")
    rows3, nx, ny = figure3(doc)
    write(HERE / "figure3_curves.csv", rows3)
    print(f"Figure 3: {len(rows3)} curve vertices ({nx} x ticks, {ny} y ticks); wrote figure3_curves.csv")


if __name__ == "__main__":
    main()
