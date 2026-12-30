"""Draw the research pipeline as an SVG (converted to PNG/PDF with rsvg-convert)."""
import sys
from xml.sax.saxutils import escape

W, H = 1840, 900
COL_W, GAP, X0, TOP = 318, 40, 30, 150
INK, MUTED, LINE = "#1f2933", "#52606d", "#cbd2d9"
STAGES = [
    ("1", "Data & curation", "#2b6cb0", "#ebf4ff"),
    ("2", "Validation design", "#6b46c1", "#f3efff"),
    ("3", "Per fold: train → predict", "#2c7a7b", "#e6fffa"),
    ("4", "Inference & analysis", "#c05621", "#fff4eb"),
    ("5", "Outputs", "#2f855a", "#ebfbee"),
]
out = []


def text(x, y, s, size=15, weight="normal", fill=INK, anchor="start", family="Helvetica, Arial, sans-serif", style="normal"):
    out.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
               f'font-style="{style}" fill="{fill}" text-anchor="{anchor}">{escape(s).replace("  ", "  ")}</text>')


def box(col, y, h, title, lines, script=None):
    _, _, accent, tint = STAGES[col]
    x = X0 + col * (COL_W + GAP)
    out.append(f'<rect x="{x}" y="{y}" width="{COL_W}" height="{h}" rx="10" fill="{tint}" stroke="{accent}" stroke-width="1.5"/>')
    out.append(f'<rect x="{x}" y="{y}" width="6" height="{h}" rx="3" fill="{accent}"/>')
    ty = y + 28
    text(x + 18, ty, title, 16, "bold")
    if script:
        ty += 21
        text(x + 18, ty, script, 13, fill=accent, family="Menlo, Consolas, monospace")
    ty += 8
    for line in lines:
        ty += 21
        indent = 12 if line.startswith("  ") else 0
        text(x + 18 + indent, ty, line.strip(), 14, fill=MUTED)
    return x, y, h


def down_arrow(col, y1, y2):
    x = X0 + col * (COL_W + GAP) + COL_W / 2
    out.append(f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2 - 8}" stroke="{MUTED}" stroke-width="2"/>')
    out.append(f'<path d="M{x - 6},{y2 - 10} L{x + 6},{y2 - 10} L{x},{y2} Z" fill="{MUTED}"/>')


def right_arrow(col, y):
    x1 = X0 + col * (COL_W + GAP) + COL_W + 4
    x2 = x1 + GAP - 8
    out.append(f'<line x1="{x1}" y1="{y}" x2="{x2 - 8}" y2="{y}" stroke="{MUTED}" stroke-width="2.5"/>')
    out.append(f'<path d="M{x2 - 10},{y - 7} L{x2 - 10},{y + 7} L{x2},{y} Z" fill="{MUTED}"/>')


out.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
out.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
text(X0, 52, "Research pipeline: pathogen fate in traditional cheeses (E. coli, S. aureus)", 26, "bold")
text(X0, 82, "Code in cheeses/ · scripts/ run in order, logic in src/cheese_fate/ · every step writes to reports/", 16, fill=MUTED)

for i, (num, name, accent, _) in enumerate(STAGES):
    x = X0 + i * (COL_W + GAP)
    out.append(f'<rect x="{x}" y="{TOP - 44}" width="{COL_W}" height="34" rx="17" fill="{accent}"/>')
    text(x + COL_W / 2, TOP - 21, f"{num}  ·  {name}", 16, "bold", "#ffffff", "middle")

# 1 Data & curation
box(0, TOP, 120, "ComBase, category Cheese", ["4561 records in 229 exports", "downloaded 2026-10-04"], "download_combase.py")
down_arrow(0, TOP + 120, TOP + 150)
box(0, TOP + 150, 250, "Curation", [
    "• E. coli, S. aureus; ≥ 5 count times",
    "• conditions aligned within record",
    "• same-batch LAB via batch_id",
    "• non-detects left-censored at a",
    "  per-source detection limit",
    "• exclude: no temperature, no",
    "  detected count, nothing after it"], "build_dataset.py · curation.py")
down_arrow(0, TOP + 400, TOP + 430)
box(0, TOP + 430, 150, "373 analysed curves", [
    "222 E. coli (45 sources)",
    "151 S. aureus (30 sources)",
    "record_manifest.csv traces all 520"], None)

# 2 Validation design
box(1, TOP, 125, "Primary split", ["5-fold CV grouped by source_id", "(record prefix ≈ source study);", "no source in train and test"])
box(1, TOP + 145, 125, "Generalisation split (RQ6)", ["5-fold CV grouped by cheese type,", "one label per batch", "(no batch split across folds)"])
box(1, TOP + 290, 105, "Robustness", ["split seeds 1 and 2", "leave-one-source-out (LOSO)"])
box(1, TOP + 415, 165, "Sensitivity analyses", [
    "• verified pathogen–LAB links",
    "• Ec/Sa or VT source excluded",
    "• detection limits −0.5 log or",
    "  standard plating limits"], "make_lod_variants.py")
text(X0 + 1 * (COL_W + GAP), TOP + 610, "all run by run_experiments.py --group / --name", 13, fill=MUTED, family="Menlo, Consolas, monospace")

# 3 Per fold
box(2, TOP, 330, "Fit on training sources", [
    "Persistence (reference)",
    "Mechanistic: dynamic Baranyi–Roberts,",
    "  cardinal T/pH, censored least squares",
    "GBT: Tobit-EM, nested grouped tuning",
    "GRU / LSTM: censored squared error",
    "Residual hybrid: GBT on mech. residual",
    "Neural-ODE hybrid: bounded correction",
    "Coupled forecaster: LAB → pH → aw",
    "± LAB features (RQ3 ablations)"], "run_experiments.py · run_baseline.py")
down_arrow(2, TOP + 330, TOP + 360)
box(2, TOP + 360, 175, "Predict held-out sources", [
    "3 input modes (RQ2):",
    "  measured · naive · coupled",
    "origins: day 0, 7 and 30",
    "anchor count given, not scored"])
text(X0 + 2 * (COL_W + GAP), TOP + 565, "→ predictions, dense curves, SHAP", 13, fill=MUTED, family="Menlo, Consolas, monospace")

# 4 Inference & analysis
box(3, TOP, 175, "Accuracy & tests (RQ1–RQ3, RQ6)", [
    "cluster bootstrap over sources (2000)",
    "RMSE, skill vs persistence, Bf, Af,",
    "ASZ, APZ, censored agreement",
    "paired tests, Holm per family"], "run_inference.py")
box(3, TOP + 195, 175, "Explain & bound (RQ4, RQ5)", [
    "out-of-fold SHAP deacidification test",
    "record- and source-level",
    "cross-conformal bands, time-to-safe",
    "vs the 60-day rule"], "analyze_experiments.py")
box(3, TOP + 390, 190, "Diagnostics", [
    "per-source error gaps (RQ2)",
    "seeds / LOSO summary",
    "cardinal-value sensitivity"],
    "probe_forecast_mode.py")
text(X0 + 3 * (COL_W + GAP) + 18, TOP + 545, "summarize_robustness.py", 13, fill=STAGES[3][2], family="Menlo, Consolas, monospace")
text(X0 + 3 * (COL_W + GAP) + 18, TOP + 566, "run_cardinal_sensitivity.py", 13, fill=STAGES[3][2], family="Menlo, Consolas, monospace")

# 5 Outputs
box(4, TOP, 125, "Figures", ["Fig. 1–5 (manuscript)", "Fig. S1 (supplement)"], "make_publication_figures.py")
box(4, TOP + 145, 150, "Supplementary tables", ["Tables S2–S13", "(S9–S13 added for review 1)"], "make_supplementary_tables.py")
down_arrow(4, TOP + 295, TOP + 325)
box(4, TOP + 325, 150, "Submission package", ["IJFM_manuscript.docx", "IJFM_supplementary_material.docx", "highlights · cover letter"], None)

for col, y in ((0, TOP + 290), (1, TOP + 290), (2, TOP + 290), (3, TOP + 290)):
    right_arrow(col, y)

# footer
fy = H - 80
out.append(f'<line x1="{X0}" y1="{fy}" x2="{W - X0}" y2="{fy}" stroke="{LINE}" stroke-width="1"/>')
text(X0, fy + 32, "Quality checks: 47 unit tests (tests/) for leakage, censoring, grouped folds, bootstrap and conformal code · "
     "each run records folds, seeds and configuration (*_run.json)", 14, fill=MUTED)
text(X0, fy + 56, "Archive: github.com/dhareva1/cheese-pathogen-fate · Zenodo 10.5281/zenodo.23334895 (v0.2.1-alpha; "
     "review-1 changes not yet released)", 14, fill=MUTED)
out.append("</svg>")
open(sys.argv[1], "w", encoding="utf-8").write("\n".join(out))
