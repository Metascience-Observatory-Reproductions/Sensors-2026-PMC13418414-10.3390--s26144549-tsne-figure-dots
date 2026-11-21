# Reproducing data in "Hyperbolic Hypergraph Neural Networks for Hierarchical Fault Diagnosis in Rotating Machinery" with a random number generator

**Summary**

- All 1,600 plotted dots of Figure 2 (the t-SNE panels (a) "HGNN (Euclidean)" and (b) "H2GNN (Hyperbolic, Ours)", page 11 of the article PDF) have both coordinates equal, to within 0.0005 pt, to the output of NumPy `default_rng(7).normal()`: 3,200 coordinates in one stream, draws 0-3199, in drawing order.
- Each class and severity group is 80 dots: an x block of 80 draws, then a y block of 80 draws, with its own round centre and spread (for example `0 + 0.5 z`, `-7 + 0.6 z`, `-1.5 + 2.2 z`). The scale and offset of the plot are not fitted: the axes rectangle in the PDF equals 1.1 times the extent of the generated values (default 5% margins).
- The Figure 2 caption calls the dots "t-SNE visualization of learned embeddings on the CWRU test set". The article never says they were generated, simulated or illustrative.
- The "BA-severity overlap" in panel (a) and the "BA-severity separated" in panel (b), which the text reads as results, are set by the constants of the generator: spread 2.2/2.0 against 0.45.

## Paper

Lingzheng Pan, Kyaw Hlaing Bwar, Rifai Chai, Yuqi Wang, Boon Xian Chai. "Hyperbolic Hypergraph Neural Networks for Hierarchical Fault Diagnosis in Rotating Machinery". *Sensors* 26(14), 4549 (2026). DOI: [10.3390/s26144549](https://doi.org/10.3390/s26144549). Europe PMC: [PMC13418414](https://europepmc.org/article/PMC/PMC13418414).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 2 is the only item flagged. Caption: "t-SNE visualization of learned embeddings on the CWRU test set. Embeddings were generated with a perplexity of 30, and the spatial distribution reflects patterns consistent across 5 independent random seeds. (a) HGNN (Euclidean) embeddings show overlapping clusters for ball-fault severity levels. (b) H2GNN embeddings show more compact and separated clusters across the 10 fault categories. Colors correspond to fault types, and marker shapes indicate severity."

Section 4.7 (Visualization Analysis): "This visualization should be read as qualitative evidence rather than a standalone performance metric." Section 4.1 (Datasets) describes CWRU: "Each sample is a 1024-point window with 50% overlap, resulting in 3200 samples per class. The training:validation:test split is 7:1:2." That is 640 test samples per class; Figure 2 shows 80 dots per class and panel, and the article does not say how they were chosen. The only randomness the Methods mention is model initialisation and data shuffling: "Results are reported as mean ± standard deviation over five independent random seeds" (Section 4.3). Data Availability Statement: "No new proprietary dataset was generated in this study." No simulation, synthetic or illustrative use of random numbers is mentioned anywhere in the article text.

The figure is vector graphics, so each dot's position can be read from the PDF. `extract_figure_points.py` does this (centre of each marker's bounding box; colour = class, shape = severity as in the figure's legend) and writes `Sensors-2026-PMC13418414-10.3390--s26144549-tsne-figure-dots.csv`.

## Finding

The complete generating program (the plot-unit values; `replay.py` converts them to PDF points):

```python
import numpy as np

rng = np.random.default_rng(7)
N = 80  # dots per class and severity

# class, severity, centre x, centre y, sd x, sd y (plot units), in the order of the legend
panel_a = [("Normal", "", 0, 0, .5, .5),
           ("IR", "007", -7, -4, .6, .6), ("IR", "014", -8.5, -6, .6, .6), ("IR", "021", -10, -8, .6, .6),
           ("OR", "007", 6, -4.5, .6, .6), ("OR", "014", 7.5, -6.5, .6, .6), ("OR", "021", 9, -8.5, .6, .6),
           ("BA", "007", -1.5, -13, 2.2, 2.0), ("BA", "014", .5, -13.5, 2.2, 2.0), ("BA", "021", 2, -12.5, 2.2, 2.0)]
panel_b = [("Normal", "", 0, 0, .35, .35),
           ("IR", "007", -6.5, -3.5, .4, .4), ("IR", "014", -8.5, -5.5, .4, .4), ("IR", "021", -10.5, -7.5, .4, .4),
           ("OR", "007", 6.5, -4, .4, .4), ("OR", "014", 8.5, -6, .4, .4), ("OR", "021", 10, -8, .4, .4),
           ("BA", "007", -3, -14, .45, .45), ("BA", "014", 0, -16, .45, .45), ("BA", "021", 3, -14, .45, .45)]

points = {}
for panel, spec in (("a", panel_a), ("b", panel_b)):
    xs, ys = [], []
    for cls, sev, cx, cy, sx, sy in spec:
        xs.append(rng.normal(cx, sx, N))   # 80 draws
        ys.append(rng.normal(cy, sy, N))   # the next 80 draws
    points[panel] = (np.array(xs), np.array(ys))

print({p: (x.shape, y.shape) for p, (x, y) in points.items()})
```

- **Ranges and distributions.** Normal draws with round centres (multiples of 0.5) and spreads (0.35 to 2.2 plot units); x and y spreads are equal except for the BA groups of panel (a). The IR and OR severity groups sit on a regular grid of centres (steps of 1.5 or 2 units).
- **Stream positions.** Panel (a) uses draws 0-1599, panel (b) draws 1600-3199, with no gap. Group *k* of a panel starts at draw 160k (x), then 160k+80 (y).
- **Conversion to the page.** A plotting library with default 5% margins puts the plotted values in an axes rectangle 1.1 times their extent. `replay.py` takes the rectangles from the PDF (`axes_frames.csv`) and maps the generated values into them; no scale or offset is fitted to the dots.
- **Tolerance.** A PDF position has no printed digits, so the comparison tolerance is 0.001 pt (a dot is about 3.9 pt wide); the largest difference is 4.3e-04 pt.
- **Disclosure.** The paper does not say the dots were generated.

Run `python replay.py`; it prints `3200 of 3200 plotted coordinates (1600 dots) reproduced within 0.001 pt by numpy default_rng(7).normal()` and exits 0.

## Published vs generated values

Published = coordinate read from the PDF; generated = the program's value mapped into the same axes rectangle (PDF points, 4 decimals). The first two and the last dot of four groups per panel; all 1,600 dots are in `compare.csv`.

<table>
<tr><th rowspan="2">panel</th><th rowspan="2">group</th><th rowspan="2">dot</th><th colspan="3">x (pt)</th><th colspan="3">y (pt)</th></tr>
<tr><th>draw</th><th>published</th><th>generated</th><th>draw</th><th>published</th><th>generated</th></tr>
<tr><td>a</td><td>Normal</td><td>1</td><td>0</td><td>197.3498</td><td>197.3498</td><td>80</td><td>517.5253</td><td>517.5253</td></tr>
<tr><td>a</td><td>Normal</td><td>2</td><td>1</td><td>198.5852</td><td>198.5852</td><td>81</td><td>516.9822</td><td>516.9822</td></tr>
<tr><td>a</td><td>Normal</td><td>80</td><td>79</td><td>203.6710</td><td>203.6710</td><td>159</td><td>518.5874</td><td>518.5876</td></tr>
<tr><td>a</td><td>IR 007</td><td>1</td><td>160</td><td>133.9584</td><td>133.9584</td><td>240</td><td>553.0095</td><td>553.0095</td></tr>
<tr><td>a</td><td>IR 007</td><td>2</td><td>161</td><td>140.8917</td><td>140.8917</td><td>241</td><td>546.7022</td><td>546.7022</td></tr>
<tr><td>a</td><td>IR 007</td><td>80</td><td>239</td><td>131.9864</td><td>131.9864</td><td>319</td><td>545.9611</td><td>545.9612</td></tr>
<tr><td>a</td><td>BA 007</td><td>1</td><td>1120</td><td>182.5611</td><td>182.5611</td><td>1200</td><td>653.0905</td><td>653.0905</td></tr>
<tr><td>a</td><td>BA 007</td><td>2</td><td>1121</td><td>179.2636</td><td>179.2636</td><td>1201</td><td>625.5573</td><td>625.5573</td></tr>
<tr><td>a</td><td>BA 007</td><td>80</td><td>1199</td><td>199.9616</td><td>199.9616</td><td>1279</td><td>623.4744</td><td>623.4744</td></tr>
<tr><td>a</td><td>BA 021</td><td>1</td><td>1440</td><td>211.3109</td><td>211.3109</td><td>1520</td><td>627.4039</td><td>627.4039</td></tr>
<tr><td>a</td><td>BA 021</td><td>2</td><td>1441</td><td>196.4578</td><td>196.4578</td><td>1521</td><td>622.2318</td><td>622.2318</td></tr>
<tr><td>a</td><td>BA 021</td><td>80</td><td>1519</td><td>202.4153</td><td>202.4153</td><td>1599</td><td>632.7220</td><td>632.7216</td></tr>
<tr><td>b</td><td>Normal</td><td>1</td><td>1600</td><td>401.3897</td><td>401.3897</td><td>1680</td><td>520.4023</td><td>520.4024</td></tr>
<tr><td>b</td><td>Normal</td><td>2</td><td>1601</td><td>405.1150</td><td>405.1150</td><td>1681</td><td>521.2825</td><td>521.2825</td></tr>
<tr><td>b</td><td>Normal</td><td>80</td><td>1679</td><td>408.3384</td><td>408.3384</td><td>1759</td><td>515.3004</td><td>515.3005</td></tr>
<tr><td>b</td><td>IR 007</td><td>1</td><td>1760</td><td>351.9260</td><td>351.9260</td><td>1840</td><td>553.1528</td><td>553.1528</td></tr>
<tr><td>b</td><td>IR 007</td><td>2</td><td>1761</td><td>356.5425</td><td>356.5425</td><td>1841</td><td>547.3094</td><td>547.3094</td></tr>
<tr><td>b</td><td>IR 007</td><td>80</td><td>1839</td><td>349.5945</td><td>349.5944</td><td>1919</td><td>547.5151</td><td>547.5153</td></tr>
<tr><td>b</td><td>BA 007</td><td>1</td><td>2720</td><td>384.5130</td><td>384.5130</td><td>2800</td><td>643.8436</td><td>643.8437</td></tr>
<tr><td>b</td><td>BA 007</td><td>2</td><td>2721</td><td>377.4651</td><td>377.4652</td><td>2801</td><td>643.8525</td><td>643.8526</td></tr>
<tr><td>b</td><td>BA 007</td><td>80</td><td>2799</td><td>385.2017</td><td>385.2016</td><td>2879</td><td>645.0159</td><td>645.0156</td></tr>
<tr><td>b</td><td>BA 021</td><td>1</td><td>3040</td><td>427.8132</td><td>427.8132</td><td>3120</td><td>638.8372</td><td>638.8372</td></tr>
<tr><td>b</td><td>BA 021</td><td>2</td><td>3041</td><td>429.7008</td><td>429.7008</td><td>3121</td><td>647.0820</td><td>647.0820</td></tr>
<tr><td>b</td><td>BA 021</td><td>80</td><td>3119</td><td>427.6877</td><td>427.6878</td><td>3199</td><td>642.9916</td><td>642.9918</td></tr>
</table>

## Figure overlays

Red ring: published dot that the generator reproduces; black `+`: the generated value; grey ring: extracted dot that is not reproduced (none).

![Figure 2: 1600 of 1600 dots reproduced](overlays/figure_2_overlay.png)

Figure 2 of Pan et al. 2026 (CC BY 4.0), with markers added.

![Figure 2(a), BA groups: close-up](overlays/figure_2_zoom_BA-panel-a.png)

Close-up of the three BA groups of panel (a), where dots overlap most. Figure 2 of Pan et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations

`python checks.py` prints:

1. 20 groups of exactly 80 dots (10 classes per panel); stream draws 0-3199, no gaps.
2. The axes rectangle divided by the extent of the published dots is 1.100000 in all four directions (default 5% margins); it is the only calibration used.
3. A free fit `a + b z` of each of the 40 blocks gives |r| = 1.00000000 and a largest residual of 2.5e-04 pt.
4. The same program with seeds 0-999 except 7 reproduces at most 3 of 3,200 coordinates (seed 26).
5. The 80 centres and spreads in `replay.py` are multiples of 0.05; the largest published-minus-generated difference is 4.9e-05 plot units.
6. Within a group, the correlation of x and y runs from -0.306 to +0.278 (median -0.008); for independent normals its sd would be 0.113.
7. The BA severity centres are 0.8-1.6 sd apart in panel (a) and 8.0-13.3 sd apart in panel (b).
8. The Methods give 640 test samples per class; the figure shows 80 per class.

## Not explained

- How these values entered the figure. The match shows the dots equal a seeded generator's output; it does not show whether they were drawn directly, produced by a script that illustrates the expected layout, or derived some other way. No embedding file or code is available to compare.
- The round centres and spreads are read off the fitted blocks, not given by the article. Their units are the plot's own (no axis is shown in Figure 2).
- Figure 3 (learned curvature, page 12) has smooth curves with noise. A high-pass correlation test against streams of seeds 0-199 (PCG64 and MT19937, 3,000 offsets) found no match above an unrelated-noise control (best |r| 0.79, 0.73 and 0.69). The test has limited power; Figure 3 is not claimed.
- The Europe PMC screen's kit listed 31 of the 40 blocks (2,480 of 3,200 values) and "4 reproduced": it tests dot positions at 1e-8, finer than a PDF stores them. This repository reproduces all 3,200 at 0.001 pt. The "Generator details" table below is that kit as written (its "values reproduced" column counts hits at 1e-8 pt).

## Open checks

- Whether the authors' code or data for Figure 2 exist; the article names none.
- An earlier version of the figure (preprint, thesis or conference paper by the first author) was not searched for.
- The screen's run record lists the article's 7 tables as tested with no hit; they were not re-tested here.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents as data or results exactly from a standard random-number generator with a well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used that language), so you do not need to trust any detection tool: run them and compare the output with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every cell it reports as reproduced equals the published value, and any published cell that does not reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's output. It does not show how they got there. There can be innocent explanations, such as a placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed anonymisation. The sections above state what the paper says about the values and what is still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam0' | `rng = np.random.default_rng(7)`, then `rng.normal(197.3446651143233, 4.152412054856651, 80)` | — | 0–79 | 0 of 79 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam0' | `rng = np.random.default_rng(7)`, then `rng.normal(139.2108878632109, 4.982896510792835, 240)` | — | 160–239 | 0 of 79 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam0' | `rng = np.random.default_rng(7)`, then `rng.normal(247.17366731598534, 4.982893757605208, 720)` | — | 640–719 | 0 of 79 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam0' | `rng = np.random.default_rng(7)`, then `rng.normal(184.88742827603463, 18.27062572205316, 1200)` | — | 1120–1199 | 0 of 79 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam0' | `rng = np.random.default_rng(7)`, then `515.6557359898994 + -4.367704362210918 * rng.standard_normal(160)` | — | 80–159 | 0 of 79 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam0' | `rng = np.random.default_rng(7)`, then `550.597511077424 + -5.2412549276724105 * rng.standard_normal(320)` | — | 240–319 | 1 of 79 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam0' | `rng = np.random.default_rng(7)`, then `554.9652063746778 + -5.241242412853619 * rng.standard_normal(800)` | — | 720–799 | 0 of 78 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam0' | `rng = np.random.default_rng(7)`, then `629.2162525842045 + -17.47083871182537 * rng.standard_normal(1280)` | — | 1200–1279 | 0 of 80 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam1' | `rng = np.random.default_rng(7)`, then `rng.normal(126.75362863080393, 4.982902606867286, 400)` | — | 320–399 | 0 of 78 |
| F1B10 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam1' | `rng = np.random.default_rng(7)`, then `rng.normal(259.6309530531783, 4.982895119574482, 880)` | — | 800–879 | 0 of 79 |
| F1B11 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam1' | `rng = np.random.default_rng(7)`, then `rng.normal(201.49706386306437, 18.270618817184243, 1360)` | — | 1280–1359 | 0 of 78 |
| F1B12 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam1' | `rng = np.random.default_rng(7)`, then `568.0682616086601 + -5.241241949159678 * rng.standard_normal(480)` | — | 400–479 | 0 of 79 |
| F1B13 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam1' | `rng = np.random.default_rng(7)`, then `572.4359966782293 + -5.241228930113659 * rng.standard_normal(960)` | — | 880–959 | 0 of 79 |
| F1B14 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam1' | `rng = np.random.default_rng(7)`, then `633.5840025744164 + -17.470836691732686 * rng.standard_normal(1440)` | — | 1360–1439 | 0 of 79 |
| F1B15 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam2' | `rng = np.random.default_rng(7)`, then `rng.normal(114.296389630054, 4.982900544903278, 560)` | — | 480–559 | 0 of 78 |
| F1B16 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam2' | `rng = np.random.default_rng(7)`, then `rng.normal(213.95437051015784, 18.270627363769215, 1520)` | — | 1440–1519 | 1 of 79 |
| F1B17 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam2' | `rng = np.random.default_rng(7)`, then `rng.normal(272.08814422064137, 4.982892299740156, 1040)` | — | 960–1039 | 0 of 78 |
| F1B18 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam2' | `rng = np.random.default_rng(7)`, then `585.539111108021 + -5.241240236154694 * rng.standard_normal(640)` | — | 560–639 | 0 of 80 |
| F1B19 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam2' | `rng = np.random.default_rng(7)`, then `589.9068305647331 + -5.241264514528503 * rng.standard_normal(1120)` | — | 1040–1119 | 1 of 78 |
| F1B20 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam2' | `rng = np.random.default_rng(7)`, then `624.8487168078636 + -17.47088367107422 * rng.standard_normal(1600)` | — | 1520–1599 | 0 of 78 |
| F1B21 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam3' | `rng = np.random.default_rng(7)`, then `rng.normal(406.1391359859349, 2.808486665827595, 1680)` | — | 1600–1679 | 0 of 80 |
| F1B22 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam3' | `rng = np.random.default_rng(7)`, then `rng.normal(353.9815946705686, 3.2096999887602258, 1840)` | — | 1760–1839 | 0 of 79 |
| F1B23 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam3' | `rng = np.random.default_rng(7)`, then `rng.normal(458.296697232694, 3.2097019569560463, 2320)` | — | 2240–2319 | 0 of 79 |
| F1B24 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam3' | `rng = np.random.default_rng(7)`, then `rng.normal(382.0664098692665, 3.610908993254588, 2800)` | — | 2720–2799 | 0 of 78 |
| F1B25 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam3' | `rng = np.random.default_rng(7)`, then `515.5461629912587 + -3.3127392895860712 * rng.standard_normal(1760)` | — | 1680–1759 | 0 of 78 |
| F1B26 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam3' | `rng = np.random.default_rng(7)`, then `548.6735098350084 + -3.785993425633746 * rng.standard_normal(1920)` | — | 1840–1919 | 0 of 79 |
| F1B27 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam3' | `rng = np.random.default_rng(7)`, then `553.40612498395 + -3.785986911703343 * rng.standard_normal(2400)` | — | 2320–2399 | 0 of 78 |
| F1B28 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], y 'p11-fam3' | `rng = np.random.default_rng(7)`, then `648.0556150345433 + -4.259222517082069 * rng.standard_normal(2880)` | — | 2800–2879 | 0 of 79 |
| F1B29 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam5' | `rng = np.random.default_rng(7)`, then `rng.normal(321.88459307408056, 3.209701226945706, 2160)` | — | 2080–2159 | 0 of 78 |
| F1B30 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam5' | `rng = np.random.default_rng(7)`, then `rng.normal(486.3816036954333, 3.209702233945412, 2640)` | — | 2560–2639 | 0 of 79 |
| F1B31 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13418414.1/PMC13418414.1.pdf [page 11], x 'p11-fam5' | `rng = np.random.default_rng(7)`, then `rng.normal(430.21184257542683, 3.6109149858170517, 3120)` | — | 3040–3119 | 1 of 78 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13418414-10.3390--s26144549-tsne-figure-dots.csv` | the 1,600 dots of Figure 2 as read from the PDF (panel, class, severity, shape, PDF x and y in pt) |
| `axes_frames.csv`, `figure3_curves.csv` | axes rectangles of Figure 2; curves of Figure 3 |
| `extract_figure_points.py` | reads the three CSV files from `sources/10.3390--s26144549.pdf` |
| `replay.py` | regenerates the dots with NumPy, writes `compare.csv`, exits non-zero on any mismatch |
| `compare.csv` | published, generated and difference for every coordinate |
| `checks.py` | the supporting observations above |
| `make_overlays.py`, `overlays/` | overlay images on Figure 2 |
| `requirements.txt` | numpy, scipy, pymupdf, matplotlib |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding statement). "This research received no external funding."
