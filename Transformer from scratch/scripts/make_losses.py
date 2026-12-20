"""One-page PDF: which training loss? (results/losses.json from compare_losses.py)

    ../.venv/bin/python scripts/make_losses.py   ->  rapport/losses.pdf
"""
import json
import subprocess

import make_report as M

D = json.loads((M.ROOT / "results/losses.json").read_text())
H = D["Huber"]
f = lambda x: f"{x:.1f}"
FORM = {"Huber": "like MSE when the error is small, like MAE when it is big (threshold β = 1)",
        "MSE": "error squared: a 10× bigger error counts 100×",
        "MAE (L1)": "absolute error: a 10× bigger error counts 10×",
        "Log-cosh": "log(cosh(error)): a smooth Huber, no threshold to set",
        "Gaussian NLL": "the model also predicts its uncertainty σ; loss = ½ (log σ² + error² / σ²)"}
rows = [["SGP4 alone (no model)", "–", f(H["val_sgp4"]), f(H["test_sgp4"]), f(H["noatlas_sgp4"]), f(H["orig20_sgp4"]), "–", "–"]]
for n, v in D.items():
    ci = "reference" if n == "Huber" else f"{v['vs_huber_ci'][1]:+.1f} % [{v['vs_huber_ci'][0]:+.1f}, {v['vs_huber_ci'][2]:+.1f}]"
    lab = f"<b>{n} (n° 12)</b>" if n == "Huber" else n
    rows.append([lab, FORM[n], f(v["val"]), f(v["test"]), f(v["noatlas"]), f(v["orig20"]), f"{v['improved']} / {v['n_obj']}", ci.replace("-", "−")])
hz = [["SGP4"] + [f(x) for x in H["by_dt_sgp4"]]] + [[n] + [f(x) for x in v["by_dt"]] for n, v in D.items()]

page = f"""<h1>Which training loss works best?</h1>
<p class="sub">Best Transformer (n° 12 recipe), only the loss changes. Same data, settings, seeds and calibration for all.
RMSE 3D in km, lower is better. Validation: 3 models, 27 Dec 2024 – 8 Feb 2025. Test: 10 models trained on train + validation, 15 Feb – 31 Mar 2025, 270 objects.</p>
<div class="key"><b>Answer.</b> Huber, MAE and log-cosh give <b>the same result</b> (45.8–45.9 km on the test, −18 % vs SGP4): the differences are inside the noise.
MSE is equal on the full test but worse on validation and on the 20 original objects. The Gaussian loss <b>fails</b>: the model stays at SGP4's level.
We keep Huber: best (or tied best) on validation, which is where the choice is made.</div>
<h3>Results</h3>
{M.table(["Loss", "What it does", "Validation", "Test, 270 objects", "Test without ATLAS", "Test, 20 original objects", "Objects improved", "Test gain vs Huber, 95 % interval"], rows, 1)}
<p class="cap">Gain vs Huber: + means better than Huber, − worse (week-block bootstrap of the test). If the interval contains 0, the difference is not proven. Calibration per horizon fitted on each loss's own validation run.</p>
<h3>Error by horizon (test, without ATLAS, km)</h3>
{M.table(["Loss", "1 day", "2 days", "3 days", "4 days", "5 days", "6 days", "7 days"], hz, 1)}
<h3>What we learn</h3>
<ul><li><b>The loss is not what limits the model.</b> Three robust losses (Huber, MAE, log-cosh) land within 0.1 km of each other. The limit is the information in the data (one year).</li>
<li><b>MSE</b> is pulled by the rare huge errors (on the 20 original objects, 1 % of the examples carry 94 % of the squared error after normalisation): worse validation (27.3 vs 26.5 km) and worse on the 20 original objects (48.0 vs 43.9 km).</li>
<li><b>Gaussian NLL</b> lets the model say "I am not sure" (large σ) instead of correcting the error. Here it barely corrects anything (55.3 vs 56.2 km): most likely it explained the
big errors with a large σ instead of learning them, within the 3 training epochs. Not checked further. Its interest would be the uncertainty σ itself, not the accuracy.</li>
<li><b>Why Huber was a good default:</b> the errors are very unequal, even after dividing by the satellite scale S. A robust loss stops a few extreme cases from steering training.</li></ul>"""

html = (f"<!doctype html><html lang=en><meta charset=utf-8><title>Training loss comparison</title><style>{M.CSS}"
        "td,th{font-size:8.6pt}</style>"
        f"<section class=tight>{page}<footer>1 / 1</footer></section>")
src = M.ROOT / "rapport/losses.html"
src.write_text(html)
subprocess.run([M.CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={M.ROOT / 'rapport/losses.pdf'}", src.as_uri()], check=True, capture_output=True, timeout=120)
