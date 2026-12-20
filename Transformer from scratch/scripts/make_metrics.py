"""One-page PDF: the 6 evaluation metrics on the test set for the main models.

    ../.venv/bin/python scripts/make_metrics.py <metrics6.json> <latency.json>
"""
import json
import subprocess
import sys

import make_report as M

A, L = (json.load(open(f)) for f in sys.argv[1:3])
f1 = lambda x: f"{x:.1f}"
f2 = lambda x: f"{x:.2f}"
NAMES = [("SGP4", "SGP4 (baseline)"), ("MLP", "MLP (n° 16)"), ("LSTM", "LSTM (n° 15)"),
         ("Transformer n7", "Transformer (n° 7)"), ("Transformer n12", "<b>Best Transformer (n° 12)</b>")]
s = A["SGP4"]
rows = []
for k, lab in NAMES:
    a = A[k]
    g = "–" if k == "SGP4" else f"−{100 * (1 - a['3D'] / s['3D']):.1f} %"
    rows.append([lab, f1(a["R"]), f1(a["T"]), f2(a["N"]), f1(a["3D"]), g, f1(a["3D_noat"]), f"{a['max']:,.0f}".replace(",", " "), f1(a["p99"])])
LAT = {"MLP": "MLP", "LSTM": "LSTM", "Transformer n7": "Transformer", "Transformer n12": "Transformer"}
rows2 = []
for k, lab in NAMES[1:]:
    a, l = A[k], L[LAT[k]]
    rows2.append([lab, f"{a['params'] / 1000:.0f} k", str(a["nmod"]), f1(a["s_per_epoch"]), f"{a['sec'] / 60:.0f} min",
                  f"{l['ms_one'] * a['nmod']:.1f} ms", f"{l['us_per_query_batch'] * a['nmod'] / 1000:.2f} ms"])

page = f"""<h1>Evaluation metrics on the test set</h1>
<p class="sub">Test: 15 Feb – 31 Mar 2025, 270 objects, 64 019 predictions at horizons of 1 to 7 days. Same pairs for every model. Errors in km, lower is better.
Chronological split 70 % train / 15 % validation / 15 % test.</p>
<h3>Accuracy (metrics 1 to 5)</h3>
{M.table(["Model", "Radial RMSE", "Along-track RMSE", "Cross-track RMSE", "3D RMSE", "3D gain vs SGP4", "3D RMSE without ATLAS", "Max error", "99th percentile"], rows, 4)}
<ul><li><b>Along-track dominates:</b> it is more than 99 % of the 3D error, for SGP4 and for every model. All the gain comes from it (56.0 → 45.7 km).</li>
<li><b>Radial:</b> almost no gain (4.9 → 4.8 km). <b>Cross-track:</b> tiny, but divided by 3 (0.32 → 0.11 km).</li>
<li><b>Max error:</b> one single prediction, on an object falling back to Earth (ELECTRON kick stage, 2 572 km for SGP4). No model fixes it, and the max is noisy.
The 99th percentile is a more stable worst-case measure: 174 → 136 km (−22 %) for the best model.</li>
<li><b>ATLAS H R/B</b> (also re-entering) is removed in one column: the gain of the best model rises to −22.4 %.</li></ul>
<h3>Computational cost (metric 6)</h3>
{M.table(["Model", "Parameters per model", "Models averaged", "Training time per epoch (s, T4 GPU)", "Total training (T4 GPU)", "Inference, 1 query (CPU)", "Inference per query, batched (CPU)"], rows2, 3)}
<ul><li>Training on Kaggle, NVIDIA T4. Inference measured on a laptop CPU (4 threads), for the whole ensemble (one model's time × number of models).</li>
<li>The Transformer is 4 to 6 times slower to train than the LSTM and the MLP, but every model answers <b>in a few milliseconds</b>: fast enough for real-time tracking.</li>
<li>The n° 12 epoch is slightly longer because it also trains on the validation weeks.</li></ul>
<div class="key"><b>Summary.</b> The best Transformer reduces the 3D error by 18 % (45.9 vs 56.2 km), almost entirely along the track, and the 99th-percentile error by 22 %.
Simpler models (LSTM, MLP) are faster but gain only 4–5 %. Caveat: the test set was looked at after each trial; a new period (from April 2025) is needed to confirm.</div>"""

html = (f"<!doctype html><html lang=en><meta charset=utf-8><title>Evaluation metrics</title><style>{M.CSS}"
        "td,th{font-size:8.8pt}</style>"
        f"<section class=tight>{page}<footer>1 / 1</footer></section>")
out = M.ROOT / "rapport"
src = out / "metriques_test.html"
src.write_text(html)
subprocess.run([M.CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={out / 'metriques_test.pdf'}", src.as_uri()], check=True, capture_output=True, timeout=120)
