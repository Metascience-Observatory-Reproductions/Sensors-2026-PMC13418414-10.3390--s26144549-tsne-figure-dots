"""Overlay the generated values on Figure 2 of the article PDF.

Left: Figure 2 as published (both t-SNE panels). Right: the same crop with
  - a red ring around every dot that replay.py reproduces,
  - a black + at the generated position (x and y both come from compare.csv and are drawn at the
    positions the generator gives, in PDF points),
  - a grey ring around every extracted dot that is not reproduced (none for Figure 2),
  - a label on each reproduced group: its stream positions and constants.
Also writes a close-up of one dense group. Needs PyMuPDF, NumPy and matplotlib. Run replay.py first:
it writes compare.csv. Run:  python make_overlays.py   (writes overlays/*.png)
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import replay  # constants only (centres, spreads); no generator package is imported  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s26144549.pdf"
OUT = HERE / "overlays"
ZOOM = 6  # render scale (pixels per pt)
PAGE = 10  # index of page 11
CLIP = fitz.Rect(80, 478, 512, 713)
RED = "#d62728"


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def main():
    OUT.mkdir(exist_ok=True)
    key = lambda r: (r["panel"], r["class"], r["severity"], int(r["dot"]))
    comp = {key(r): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    pts = []
    for r in csv.DictReader(open(replay.DATA)):
        c = comp.get(key(r))
        ok = c is not None and abs(float(c["x_diff"])) <= replay.TOL and abs(float(c["y_diff"])) <= replay.TOL
        pts.append({"panel": r["panel"], "class": r["class"], "severity": r["severity"], "x": float(r["x_pt"]),
                    "y": float(r["y_pt"]), "ok": ok,
                    "gx": float(c["x_generated"]) if c else None, "gy": float(c["y_generated"]) if c else None,
                    "sx": int(c["stream_position_x"]) if c else None,
                    "dmax": max(abs(float(c["x_diff"])), abs(float(c["y_diff"]))) if c else None})
    page = fitz.open(PDF)[PAGE]
    n_ok, n_all = sum(p["ok"] for p in pts), len(pts)

    def draw(ax, rows, ring_size, cross_size, lw, labels=True):
        ok = [p for p in rows if p["ok"]]
        no = [p for p in rows if not p["ok"]]
        if no:
            ax.scatter([p["x"] for p in no], [p["y"] for p in no], s=ring_size, facecolors="none",
                       edgecolors="0.55", linewidths=lw)
        ax.scatter([p["x"] for p in ok], [p["y"] for p in ok], s=ring_size, facecolors="none",
                   edgecolors=RED, linewidths=lw)
        ax.scatter([p["gx"] for p in ok], [p["gy"] for p in ok], s=cross_size, marker="+", color="black",
                   linewidths=lw * 0.9)
        if not labels:
            return
        for panel in "ab":
            for k, spec in enumerate(replay.SPEC[panel]):
                grp = [p for p in ok if (p["panel"], p["class"], p["severity"]) == (panel, spec[0], spec[1])]
                if not grp:
                    continue
                s0 = grp[0]["sx"]
                name = spec[0] + (" " + spec[1] if spec[1] else "")
                txt = f"{name}: draws {s0}-{s0 + 159}\nx {spec[2]:g}+{spec[4]:g}z, y {spec[3]:g}+{spec[5]:g}z"
                xs = [p["x"] for p in grp]
                ys = [p["y"] for p in grp]
                mx, my = np.mean(xs), np.mean(ys)
                sev = spec[1]
                if spec[0] == "Normal":
                    xy, ha, va = (mx, min(ys) - 3), "center", "bottom"
                elif spec[0] == "IR":
                    xy, ha, va = (max(xs) + 3, my), "left", "center"
                elif spec[0] == "OR":
                    xy, ha, va = (min(xs) - 3, my), "right", "center"
                elif panel == "a":                      # BA of panel (a): overlapping groups, labels in the empty corner
                    xy, ha, va = (95, {"007": 632, "014": 650, "021": 668}[sev]), "left", "center"
                else:
                    xy, ha, va = {"007": ((min(xs) - 3, my), "right", "center"),
                                  "014": ((mx, min(ys) - 3), "center", "bottom"),
                                  "021": ((max(xs) + 3, my), "left", "center")}[sev]
                ax.annotate(txt, xy, ha=ha, va=va, fontsize=3.6, color=RED,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=RED, lw=0.3, alpha=0.85))

    img = render(page, CLIP)
    ext = [CLIP.x0, CLIP.x1, CLIP.y1, CLIP.y0]
    w_in = 9.0
    h_in = w_in * CLIP.height / CLIP.width
    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in + 1.0), dpi=150)
    for ax in axes:
        ax.imshow(img, extent=ext, interpolation="lanczos")
        ax.set_xlim(CLIP.x0, CLIP.x1)
        ax.set_ylim(CLIP.y1, CLIP.y0)
        ax.axis("off")
    axes[0].set_title("Figure 2 as published", fontsize=12)
    axes[1].set_title(f"Figure 2: {n_ok} of {n_all} dots reproduced by numpy default_rng(7).normal()", fontsize=12)
    draw(axes[1], pts, 22, 10, 0.55)
    handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
               Line2D([], [], ls="", marker="+", color="black", label="generated value"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published dot, not reproduced")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, frameon=False)
    dmax = max(p["dmax"] for p in pts if p["ok"])
    fig.text(0.5, 0.075, f"largest |published - generated| in this figure: {dmax:.1e} pt (dot diameter about 3.9 pt)",
             ha="center", fontsize=9, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.12, wspace=0.02)
    fig.savefig(OUT / "figure_2_overlay.png")
    plt.close(fig)

    # close-up: the three BA groups of panel (a), where the dots overlap most
    grp = [p for p in pts if p["panel"] == "a" and p["class"] == "BA"]
    zc = fitz.Rect(min(p["x"] for p in grp) - 8, min(p["y"] for p in grp) - 8,
                   max(p["x"] for p in grp) + 8, max(p["y"] for p in grp) + 8)
    zimg = render(page, zc)
    fz, axz = plt.subplots(figsize=(7, 7 * zc.height / zc.width + 0.6), dpi=150)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    draw(axz, grp, 60, 40, 0.8, labels=False)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title("Figure 2(a), BA groups (close-up): red ring = published dot, black + = generated value\n"
                  "draws 1120-1439: x -1.5/0.5/2 + 2.2z, y -13/-13.5/-12.5 + 2.0z (plot units)", fontsize=7.5)
    fz.tight_layout()
    fz.savefig(OUT / "figure_2_zoom_BA-panel-a.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
