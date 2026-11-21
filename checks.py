"""Consistency checks for the Figure 2 reproduction. Needs numpy and scipy; reads the CSV files that
extract_figure_points.py wrote and replay.py's generator. Run:  python checks.py"""

import csv
from pathlib import Path

import numpy as np
from scipy import stats

import replay

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(replay.DATA)))
frames = {r["panel"]: tuple(float(r[k]) for k in ("x0_pt", "x1_pt", "top_pt", "bottom_pt"))
          for r in csv.DictReader(open(replay.FRAMES))}
N = replay.N


def published():
    """{panel: (x, y)} arrays (10, 80) of the published PDF coordinates, in drawing order."""
    out = {}
    for p in "ab":
        sel = [r for r in rows if r["panel"] == p]
        out[p] = (np.array([float(r["x_pt"]) for r in sel]).reshape(10, N),
                  np.array([float(r["y_pt"]) for r in sel]).reshape(10, N))
    return out


pub = published()
gen = replay.generate()

print("1. Structure of the plotted data")
groups = {}
for r in rows:
    groups.setdefault((r["panel"], r["class"], r["severity"], r["shape"]), []).append(r)
print(f"   {len(rows)} dots in {len(groups)} groups of {sorted({len(g) for g in groups.values()})} dots: "
      f"10 classes per panel (Normal: circles only; IR, OR, BA: circle 007, square 014, triangle 021)")
print(f"   stream used by replay.py: positions 0 to {2 * N * 20 - 1}, no gaps (x block then y block of each group), "
      f"{2 * N * 20} draws for {2 * len(rows)} coordinates")

print("2. Axes rectangle: no scale or offset is fitted to the dots")
print("   replay.py maps plot units to points with the axes rectangle read from the PDF and the default 5% margins "
      "(rectangle = 1.1 x extent of the plotted values). Axes rectangle / extent of the published dots:")
for p in "ab":
    x0, x1, top, bottom = frames[p]
    print(f"   panel ({p}): x {(x1 - x0) / np.ptp(pub[p][0]):.6f}, y {(bottom - top) / np.ptp(pub[p][1]):.6f} (1.1 = 5% margins)")

print("3. Free fit of each of the 40 blocks: published = a + b * z (z = the stream's standard normals)")
Z = np.random.default_rng(replay.SEED).standard_normal(3200)
rs, res = [], []
pos = 0
for p in "ab":
    for g in range(10):
        for ax in (0, 1):
            z = Z[pos:pos + N]
            y = pub[p][ax][g]
            b, a = np.polyfit(z, y, 1)
            rs.append(abs(np.corrcoef(z, y)[0, 1]))
            res.append(np.abs(y - a - b * z).max())
            pos += N
print(f"   smallest |r| of the 40 blocks = {min(rs):.8f}; largest residual of any dot = {max(res):.1e} pt")

print("4. Specificity: the same program with other seeds")
best = (0, None)
for seed in range(1000):
    if seed == 7:
        continue
    replay.SEED = seed
    g = replay.generate()
    n_ok = 0
    for p in "ab":
        gx, gy = replay.to_pdf(*g[p], frames[p])
        n_ok += int((np.abs(gx - pub[p][0]) <= replay.TOL).sum() + (np.abs(gy - pub[p][1]) <= replay.TOL).sum())
    if n_ok > best[0]:
        best = (n_ok, seed)
replay.SEED = 7
print(f"   seeds 0-999 except 7: the most coordinates reproduced by any seed = {best[0]} of 3200 (seed {best[1]})")

print("5. Round-number parameters")
worst_units = 0.0
for p in "ab":
    gx, gy = replay.to_pdf(*gen[p], frames[p])
    x0, x1, top, bottom = frames[p]
    px_per_u = (x1 - x0) / (1.1 * np.ptp(gen[p][0]))
    py_per_u = (bottom - top) / (1.1 * np.ptp(gen[p][1]))
    worst_units = max(worst_units, np.abs(gx - pub[p][0]).max() / px_per_u, np.abs(gy - pub[p][1]).max() / py_per_u)
    print(f"   panel ({p}): {px_per_u:.4f} pt per plot unit in x, {py_per_u:.4f} in y")
print(f"   the 80 centres and spreads in replay.py are multiples of 0.05; the largest difference between a "
      f"published and a generated dot is {worst_units:.1e} plot units")

print("6. Do the dots of one group look like independent normals?")
rr = []
for p in "ab":
    for g in range(10):
        rr.append(stats.pearsonr(pub[p][0][g], pub[p][1][g])[0])
print(f"   within-group correlation of x and y across the 20 groups: {min(rr):+.3f} to {max(rr):+.3f} "
      f"(median {np.median(rr):+.3f}); the sample sd of r for 80 independent pairs is {1 / np.sqrt(N - 1):.3f}")

print("7. What the two panels differ in (plot units, from replay.py's constants)")
for p in "ab":
    ba = [s for s in replay.SPEC[p] if s[0] == "BA"]
    cen = np.array([[s[2], s[3]] for s in ba])
    d = [np.hypot(*(cen[i] - cen[j])) for i in range(3) for j in range(i + 1, 3)]
    print(f"   panel ({p}) BA: sd {ba[0][4]} / {ba[0][5]}; distances between the three severity centres "
          f"{min(d):.2f}-{max(d):.2f}, i.e. {min(d) / ba[0][4]:.1f}-{max(d) / ba[0][4]:.1f} sd")

print("8. Number of points per class")
print(f"   Methods (CWRU): 'resulting in 3200 samples per class. The training:validation:test split is 7:1:2' "
      f"-> {3200 * 2 // 10} test samples per class; Figure 2 shows {N} dots per class and panel")

print("9. Figure 3 (learned curvature): does the epoch-to-epoch noise match a seeded stream?")
curves = {}
for r in csv.DictReader(open(HERE / "figure3_curves.csv")):
    curves.setdefault(r["series"], {})[int(round(float(r["epoch"])))] = float(r["curvature"])


def scan(series, seeds=range(200), offsets=3000):
    """Best |correlation| between the 2nd difference of the first 59 epochs and that of a stream."""
    E = np.array([e for e in range(2, 60) if e - 1 in series and e in series and e + 1 in series])
    d2 = np.array([series[e + 1] - 2 * series[e] + series[e - 1] for e in E])
    d2 = (d2 - d2.mean()) / d2.std()
    best = (0, None)
    for seed in seeds:
        for kind in ("PCG64", "MT19937"):
            zs = (np.random.default_rng(seed) if kind == "PCG64" else np.random.RandomState(seed)).standard_normal(offsets + 70)
            dz = zs[2:] - 2 * zs[1:-1] + zs[:-2]
            W = np.stack([dz[off + E - 1] for off in range(offsets)])
            W = (W - W.mean(1, keepdims=True)) / W.std(1, keepdims=True)
            r = np.abs(W @ d2 / len(d2))
            if r.max() > best[0]:
                best = (float(r.max()), (seed, kind, int(r.argmax())))
    return len(E), best


fake = {e: 1 + 0.03 * v for e, v in enumerate(np.random.default_rng(12345).standard_normal(60), 1)}
for name, s in list(curves.items()) + [("unrelated noise (control)", fake)]:
    n, (r, where) = scan(s)
    print(f"   {name}: {n} usable epochs; best |r| over seeds 0-199 (PCG64 and MT19937), 3000 offsets = {r:.2f} "
          f"(seed, generator, offset) = {where}")
print("   no match stands out from the control; this high-pass test has limited power, so Figure 3 is not claimed")
