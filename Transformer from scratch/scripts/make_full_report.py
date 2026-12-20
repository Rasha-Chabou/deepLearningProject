"""Full English report: everything tried, inputs/outputs, architecture drawings, results.

    ../.venv/bin/python scripts/make_full_report.py   ->  rapport/full_report.pdf
"""
import subprocess

import make_report as M

BLUE, INK, MUTED, LINE, FILL, ORANGE = "#2a66c8", "#1c2430", "#5b6472", "#8d949e", "#eef3fc", "#d9822b"


# ---------- tiny SVG helpers ----------
def box(x, y, w, h, title, sub="", fill="#fff", stroke=LINE, bold=True, size=13):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
    lines = [title] + ([sub] if isinstance(sub, str) and sub else list(sub) if sub else [])
    n = len(lines)
    for i, t in enumerate(lines):
        yy = y + h / 2 + (i - (n - 1) / 2) * (size + 3) + size * 0.35
        fw = "700" if (i == 0 and bold) else "400"
        col = INK if i == 0 else MUTED
        fs = size if i == 0 else size - 2
        s += f'<text x="{x + w / 2}" y="{yy}" text-anchor="middle" font-size="{fs}" font-weight="{fw}" fill="{col}">{t}</text>'
    return s


def arrow(x1, y1, x2, y2, col=LINE):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="1.6" marker-end="url(#ah)"/>'


def text(x, y, t, size=12, col=MUTED, anchor="start", weight="400"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" text-anchor="{anchor}" font-weight="{weight}">{t}</text>'


DEFS = f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>'


def svgwrap(w, h, body):
    return f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" font-family="Arial">{DEFS}{body}</svg>'


# ---------- Figure 1: the whole idea ----------
def fig_idea():
    b = box(10, 30, 150, 60, "Last TLEs", "of one satellite")
    b += arrow(160, 60, 200, 60)
    b += box(200, 10, 170, 50, "SGP4", "physics formula", fill="#f4f5f7")
    b += box(200, 70, 170, 50, "Our network", "predicts SGP4's error", fill=FILL, stroke=BLUE)
    b += arrow(160, 60, 200, 35) + arrow(160, 60, 200, 95)
    b += arrow(370, 35, 430, 55) + arrow(370, 95, 430, 65)
    b += f'<circle cx="445" cy="60" r="15" fill="#fff" stroke="{LINE}" stroke-width="1.4"/>' + text(445, 66, "−", 20, INK, "middle", "700")
    b += arrow(460, 60, 500, 60)
    b += box(500, 30, 200, 60, "Corrected position", "in 1 to 7 days", fill=FILL, stroke=BLUE)
    return svgwrap(710, 125, b)


# ---------- Figure 2: RTN axes ----------
def fig_rtn():
    b = f'<ellipse cx="150" cy="95" rx="135" ry="70" fill="none" stroke="{LINE}" stroke-dasharray="4 4"/>'
    b += f'<circle cx="150" cy="95" r="22" fill="{FILL}" stroke="{BLUE}"/>' + text(150, 100, "Earth", 11, INK, "middle")
    b += f'<circle cx="250" cy="45" r="7" fill="{INK}"/>'
    b += f'<line x1="250" y1="45" x2="300" y2="5" stroke="{BLUE}" stroke-width="2.2" marker-end="url(#ah)"/>' + text(304, 14, "R radial (up)", 11, INK)
    b += f'<line x1="250" y1="45" x2="320" y2="70" stroke="{ORANGE}" stroke-width="2.6" marker-end="url(#ah)"/>' + text(325, 76, "T along-track", 11, INK, weight="700")
    b += f'<circle cx="250" cy="45" r="14" fill="none" stroke="{MUTED}"/>' + text(205, 28, "N", 11, INK, weight="700")
    b += text(150, 182, "N = cross-track (out of the page)", 10.5, MUTED, "middle")
    return svgwrap(430, 190, b)


# ---------- Figure 3: the best Transformer, inputs to outputs ----------
def fig_transformer():
    W = 820
    b = ""
    # history tokens
    b += text(20, 22, "INPUT", 13, BLUE, weight="700")
    for i, lab in enumerate(["TLE today", "TLE −1", "TLE −2", "⋮", "TLE −39"]):
        y = 40 + i * 34
        if lab == "⋮":
            b += text(95, y + 22, "⋮", 18, MUTED, "middle")
            continue
        b += box(20, y, 150, 28, lab, "", size=11)
    b += text(95, 230, "40 history tokens", 11.5, INK, "middle", "700")
    b += text(95, 245, "7 numbers each", 11, MUTED, "middle")
    b += box(20, 262, 150, 52, "Query token", ["Δt, Δt², orbit (5)", "7 numbers"], fill="#fff7ee", stroke=ORANGE, size=11)
    # projections
    b += arrow(170, 130, 215, 130) + arrow(170, 288, 215, 288)
    b += box(215, 100, 145, 60, "Linear 7 → 64", "+ position (learned)", size=11.5)
    b += box(215, 258, 145, 60, "MLP 7 → 64 → 64", "", size=11.5)
    b += arrow(360, 130, 405, 185) + arrow(360, 288, 405, 215)
    b += box(405, 165, 90, 70, "41 × 64", ["tokens", "(1 + 40)"], fill="#f4f5f7", size=12)
    # encoder
    b += arrow(495, 200, 520, 200)
    b += f'<rect x="520" y="70" width="135" height="260" rx="9" fill="{FILL}" stroke="{BLUE}" stroke-width="1.6"/>'
    b += text(587, 92, "Encoder × 3", 13, INK, "middle", "700")
    b += box(532, 105, 111, 70, "Self-attention", ["4 heads", "every token looks", "at every token"], size=11)
    b += box(532, 190, 111, 55, "Feed-forward", "64 → 256 → 64", size=11)
    b += text(587, 270, "LayerNorm before each", 9.5, MUTED, "middle")
    b += text(587, 284, "block, + residual", 9.5, MUTED, "middle")
    b += text(587, 312, "dropout 0.2", 9.5, MUTED, "middle")
    # head
    b += arrow(655, 200, 680, 200)
    b += text(667, 190, "query", 9.5, MUTED, "middle")
    b += text(667, 222, "token", 9.5, MUTED, "middle")
    b += box(680, 160, 125, 80, "Head MLP", ["64 → 64 → 9", "a, b, c for", "R, T and N"], size=11.5)
    # output row
    b += text(20, 375, "OUTPUT", 13, BLUE, weight="700")
    b += arrow(742, 240, 742, 390)
    b += box(560, 390, 245, 64, "error = a + b·τ + c·τ²", ["τ = Δt / 7 days", "one value for R, T and N"], fill="#fff", size=12)
    b += arrow(560, 422, 520, 422)
    b += box(360, 390, 160, 64, "× scale S", ["of this satellite", "(back to km)"], size=12)
    b += arrow(360, 422, 320, 422)
    b += box(170, 390, 150, 64, "× k(Δt)", ["calibration", "per horizon"], size=12)
    b += arrow(170, 422, 130, 422)
    b += box(10, 390, 120, 64, "R, T, N", ["SGP4 error", "in km"], fill=FILL, stroke=BLUE, size=12.5)
    return svgwrap(W, 465, b)


# ---------- Figure 4: what one history token contains ----------
TOKEN_ROWS = [
    ["1", "time_rel", "How long ago this TLE was, compared with today", "(epoch − today) / 40"],
    ["2", "gap", "Days since the previous TLE", "capped at 5 days"],
    ["3", "res R", "Radial residual: how wrong SGP4 was on the previous TLE gap", "÷ satellite scale S, clipped ±8"],
    ["4", "res T", "Along-track residual (the important one)", "÷ S, clipped ±8"],
    ["5", "res N", "Cross-track residual", "÷ S, clipped ±8"],
    ["6", "ΔB*", "Change of the drag coefficient B* vs today", "relative, clipped ±3"],
    ["7", "jump", "1 if this TLE is a known anomaly (manoeuvre / glitch)", "0 or 1"],
]
QUERY_ROWS = [
    ["1", "τ", "The question: how many days ahead? (Δt / 7)", "1 to 7 days → 0.14 to 1"],
    ["2", "τ²", "Same, squared (error grows ~ like time²)", ""],
    ["3", "n", "Revolutions per day (≈ altitude)", "z-score on train"],
    ["4", "e", "Eccentricity (how round the orbit is)", "z-score"],
    ["5", "cos i", "Inclination of the orbit", "z-score"],
    ["6", "log S", "Typical error size of this satellite", "z-score"],
    ["7", "log |B*|", "Drag coefficient today", "z-score"],
]


# ---------- small architecture drawings ----------
def flow(items, new=()):
    out = []
    for i, (t, s) in enumerate(items):
        out.append(f'<div class="box{" new" if i in new else ""}"><b>{t}</b><span>{s}</span></div>')
    return '<div class="flow">' + "<i>→</i>".join(out) + "</div>"


ARCH = {
    "a1": flow([("8 last TLEs", "12 raw numbers each"), ("Linear → 64", "+ position"), ("Encoder", "3 layers, 4 heads; query = (τ, τ²)"),
                ("Head", "a, b, c × 3"), ("Error (km)", "a + bτ + cτ²")]),
    "a2": flow([("8 last TLEs", "7 numbers each"), ("÷ scale S", "per satellite"), ("Encoder", "query + orbit features"), ("Head", "a, b, c × 3"),
                ("× scale S", "back to km")], new=(1, 4)),
    "a3": flow([("<u>40</u> last TLEs", "≈ 40 days"), ("÷ scale S", ""), ("Encoder", "41 tokens"), ("Head", "a, b, c × 3"), ("× scale S", "")], new=(0,)),
    "a4": flow([("40 last TLEs", "÷ S"), ("Encoder", "3 layers"), ("Cross-attention", "1 token per other satellite (19) + 1 'none'"),
                ("Head", "a, b, c × 3"), ("× scale S", "")], new=(2,)),
    "lstm": flow([("40 last TLEs", "same input"), ("Linear → 64", ""), ("LSTM", "reads TLEs one by one, in order; keeps last state"),
                  ("+ query MLP", "τ, τ², orbit"), ("Head → × S", "same output")], new=(2,)),
    "mlp": flow([("40 last TLEs", "same input"), ("Flatten", "40 × 7 = 280 numbers"), ("Dense 280 → 128 → 64", "no attention, no order"),
                 ("+ query MLP", "τ, τ², orbit"), ("Head → × S", "same output")], new=(1, 2)),
    "direct": flow([("40 last TLEs", "same input"), ("Encoder", "same"), ("Head 64 → 3", "R, T, N directly"), ("× scale S", "")], new=(2,)),
}

EXP = [  # (#, model, what changes, trained on, test 20 originals, test 270, verdict)
    ("–", "SGP4 alone", "Reference: no correction", "–", "62.5", "56.2", "–"),
    ("1", "Architecture 1", "Simple Transformer, 8 last TLEs", "20", "60.9", "–", "≈ SGP4"),
    ("2", "Architecture 2", "+ per-satellite error scale S", "20", "61.9", "–", "≈ SGP4"),
    ("3", "<b>Architecture 3</b>", "+ long history: 40 TLEs instead of 8 (avg of 5 models)", "20", "<b>48.5</b>", "–", "<b>✓ −22 %</b>"),
    ("4", "Architecture 4", "+ cross-attention to the other satellites", "20", "60.5", "–", "≈ SGP4"),
    ("5", "Arch. 3, trial 1", "Same settings, 13× more objects (1 model)", "270", "51.1", "52.3", "✓ −7 %"),
    ("6", "Arch. 3, trial 2", "Retuned learning rate & size, ATLAS removed from training", "270", "52.4", "56.8", "✗"),
    ("7", "Arch. 3, trial 3", "Average of 5 models", "270", "50.5", "50.0", "✓ −11 %"),
    ("8", "", "+ calibration per horizon (1 to 7 days)", "270", "48.9", "49.1", "✓ −13 %"),
    ("9", "", "+ solar activity indices (F10.7, Ap)", "270", "58.2", "56.4", "✗ worse"),
    ("10", "<b>Arch. 3, trial 4</b>", "Also trained on the 6 validation weeks just before the test", "270 + val.", "<b>43.7</b>", "<b>46.3</b>", "<b>✓ −18 %</b>"),
    ("11", "Arch. 3, trial 5", "More weight on recent examples", "270", "–", "–", "✗ (val.)"),
    ("12", "<b>Arch. 3, trial 5 ★</b>", "Average of 10 models instead of 5", "270 + val.", "<b>43.9</b>", "<b>45.9</b>", "<b>✓ −18 %</b>"),
    ("13", "History length", "80 TLEs instead of 40 (as n° 7)", "270", "48.2", "47.1", "✓ −16 %, not chosen*"),
    ("14", "", "120 TLEs instead of 40", "270", "51.9", "45.6", "✓ −19 %, not chosen*"),
    ("15", "LSTM", "Recurrent network instead of attention (as n° 7)", "270", "51.4", "53.3", "✓ −5 %"),
    ("16", "MLP", "Plain dense network, no attention (as n° 7)", "270", "46.6", "54.1", "✓ −4 %"),
    ("17", "Direct output", "Head gives R, T, N directly, no a + bτ + cτ² (as n° 12)", "270 + val.", "42.2", "46.7", "✓ −17 %"),
]

PAGES = []

# ---------------- PAGE 1 ----------------
PAGES.append(f"""<h1>Correcting SGP4 with deep learning</h1>
<p class="sub">Full report of everything we tried: the data, what goes in and out of the network, the architectures, and the results.
Written for group members working on other parts of the project.</p>
<div class="key"><b>In one paragraph.</b> SGP4 predicts where a satellite will be, but its error grows to about 100 km after 7 days.
We trained a small <b>Transformer</b> that looks at the last 40 TLEs of a satellite and <b>predicts SGP4's error</b>, which we then subtract.
Best model (n° 12): <b>45.9 km instead of 56.2 km</b> on 270 objects (<b>−18 %</b>), and 43.9 instead of 62.5 km on the 20 original objects (−30 %).
We tried 17 variants; the two things that mattered most were a <b>long history</b> (40 TLEs) and <b>training on the most recent weeks</b>.</div>
<h2>1. The problem</h2>
<div class="two"><div>
<p><b>TLE</b> (Two-Line Element): a short public message, published about once a day per object, that describes its orbit at a given time (the <i>epoch</i>).</p>
<p><b>SGP4</b>: the standard formula that takes a TLE and computes the position at any future time. It is fast but models the atmosphere's drag poorly,
so its error grows with time: about 2 km after 1 day, about 100 km after 7 days (test set).</p>
<p><b>Our idea</b>: we do not replace SGP4. The network learns <b>how wrong SGP4 will be</b>, and we remove that error:</p>
<p class="eq">corrected position = SGP4 position − predicted error</p>
</div><div>
<p><b>The error is measured in 3 directions</b> (the RTN frame, attached to the satellite):</p>
{fig_rtn()}
<p class="cap">Almost all the error (&gt; 99 %) is <b>along-track (T)</b>: drag makes the satellite arrive early or late on its orbit.</p>
</div></div>
{fig_idea()}
<h2>2. The data</h2>
<ul><li><b>Source:</b> the project's GitHub repo (preprocess.py). One year of TLEs, April 2024 – March 2025, satellites in low orbit (400–800 km), with no manoeuvres.</li>
<li><b>Objects:</b> first the repo's <b>20 objects</b> (18 rocket bodies, Hubble, ENVISAT), then all <b>270 candidate objects</b> of the repo (13× more).</li>
<li><b>One example</b> = a starting TLE <i>i</i> + a later TLE <i>j</i>, 1 to 7 days after. We propagate TLE <i>i</i> with SGP4 to the epoch of <i>j</i>.
The difference with TLE <i>j</i> is the <b>target</b>: 3 numbers (R, T, N) in km. TLE <i>j</i> is used as the "truth".</li>
<li><b>Cleaning (repo rules):</b> TLEs less than 1 h apart removed, TLEs SGP4 cannot propagate removed, abnormal jumps flagged.</li>
<li><b>Split by time</b> (never random), with a 7-day gap between blocks so no information leaks:</li></ul>
{M.table(["Block", "Dates", "Examples (20 obj.)", "Examples (270 obj.)", "Used for"],
         [["Train (70 %)", "27 Apr – 20 Dec 2024", "24 251", "≈ 332 000", "learning the weights"],
          ["Validation (15 %)", "27 Dec 2024 – 8 Feb 2025", "4 330", "–", "choosing settings, early stopping, calibration"],
          ["Test (15 %)", "15 Feb – 31 Mar 2025", "4 698", "64 019", "final score only"]], 3)}
<p><b>Metric (imposed by the repo):</b> <b>RMSE</b> = root of the mean squared distance between corrected and true position, in km, in 3D and per component.
Big errors weigh a lot. Lower is better.</p>""")

# ---------------- PAGE 2 ----------------
PAGES.append(f"""<h2>3. The Transformer: inputs and outputs</h2>
<p>This is the final architecture (architecture 3, used by the best model n° 12). For <b>one satellite, today, and one horizon Δt</b>, the network gives one error vector (R, T, N).</p>
{fig_transformer()}
<h3>Input A — 40 history tokens (one per past TLE of this satellite, oldest to newest)</h3>
{M.table(["#", "Feature", "Meaning", "Normalisation"], TOKEN_ROWS)}
<h3>Input B — 1 query token (the question we ask)</h3>
{M.table(["#", "Feature", "Meaning", "Normalisation"], QUERY_ROWS)}
<div class="two"><div>
<h3>Output</h3>
<ul><li>The head gives <b>9 numbers</b>: a, b, c for each of R, T, N.</li>
<li>They are turned into the error with <b>a + b·τ + c·τ²</b> (τ = Δt/7). The τ² term matches physics: a drag error grows roughly like time².</li>
<li>Multiplied by the satellite's scale <b>S</b>, then by a per-horizon factor <b>k</b> → <b>3 numbers in km</b>.</li>
<li>To get the error at 1, 2, … 7 days, we ask 7 queries (only τ changes).</li></ul>
</div><div>
<h3>Three normalisations, in plain words</h3>
<ul><li><b>Scale S per satellite:</b> median |residual| over its last 20 TLEs (past only). A very low satellite has errors 100× larger than a high one;
dividing by S lets the network learn one shared "shape" for all of them.</li>
<li><b>z-score</b> of the orbit features, using train statistics only.</li>
<li><b>Clipping</b> of extreme values (±8, ±3) so one glitch cannot dominate.</li>
<li>Missing history (new objects) is padded on the left and masked.</li></ul>
</div></div>""")

# ---------------- PAGE 3 ----------------
PAGES.append(f"""<h2>4. All architectures we built</h2>
<p>Blue boxes = what changed compared with the previous version. All Transformers: dimension 64, 4 attention heads, 3 layers. The output part is the same everywhere
(except n° 17).</p>
<h3>Architecture 1 — simple Transformer (160 521 parameters)</h3>
{ARCH['a1']}
<p class="cap">Starting point, BERT-like encoder written from scratch. Problem found: one very low object carried 53 % of the squared error, so the network mostly learned that object.</p>
<h3>Architecture 2 — per-satellite scale (160 521 parameters)</h3>
{ARCH['a2']}
<p class="cap">Inputs and outputs divided by the satellite's own error scale S; the query also gets the orbit features. Fairer between objects, but still ≈ SGP4 on the test.</p>
<h3>Architecture 3 — long history ★ final (162 569 parameters; 163 k with 270 objects)</h3>
{ARCH['a3']}
<p class="cap">Same as 2 but with 40 TLEs (≈ 40 days) instead of 8. Drag follows the Sun's rotation (≈ 27 days); 8 days cannot see that cycle, 40 can.
<b>This is the change that worked:</b> 61.9 → 48.5 km.</p>
<h3>Architecture 4 — look at the other satellites (201 993 parameters)</h3>
{ARCH['a4']}
<p class="cap">All satellites cross the same atmosphere, so their errors are correlated (0.75). After reading its own history, the query attends to the last 8 TLEs of the 19 others.
Result: worse (60.5 km). Likely overfitting: with ~240 training days, the shared state almost identifies the date, and the network memorises days.</p>
<h3>LSTM — simpler sequence model (43 k parameters)</h3>
{ARCH['lstm']}
<h3>MLP — simplest model (54 k parameters)</h3>
{ARCH['mlp']}
<p class="cap">Same inputs, same outputs and same training as Transformer n° 7, to measure what attention brings. Both beat SGP4, but gain only 4–5 % vs 11 % for the Transformer.</p>
<h3>Direct output — no polynomial (same Transformer)</h3>
{ARCH['direct']}
<p class="cap">Checks whether the a + bτ + cτ² form is needed. Answer: no clear difference (46.7 vs 45.9 km, not significant). The Transformer learns the shape alone; we keep the polynomial.</p>""")

# ---------------- PAGE 4 ----------------
PAGES.append(f"""<h2>5. How we trained</h2>
{M.table(["Setting", "Value", "Why"],
         [["Loss", "Huber (smooth L1, β = 1) on error ÷ S", "like MSE for small errors, like L1 for big ones: robust to outliers"],
          ["Optimiser", "AdamW, learning rate 5·10⁻⁴, OneCycle schedule", "standard for Transformers"],
          ["Batch, dropout", "256, 0.2", ""],
          ["Early stopping", "on validation RMSE, patience 15 (270 obj.: best epoch ≈ 3)", "stops before memorising"],
          ["Start point", "last layer initialised at zero", "the model starts exactly at SGP4 (error = 0)"],
          ["Ensemble", "average of 5 or 10 models with different seeds", "≈ 2 km better than one model"],
          ["Calibration k", "one factor per horizon & component, fitted on validation, in [0, 1.5]", "corrects too-small / too-large predictions"],
          ["Final retraining", "train + validation, fixed number of epochs (3)", "uses the most recent weeks"],
          ["Hardware", "Kaggle, NVIDIA T4 GPU; ≈ 25 s per epoch (270 objects)", ""]])}
<h2>6. Every experiment (test RMSE 3D, km, lower is better)</h2>
{M.table(["N°", "Model", "What changes", "Trained on (objects)", "Test, 20 original objects", "Test, 270 objects", "Verdict vs SGP4"], [list(r) for r in EXP], 12)}
<p class="cap">"Test, 20 original objects" is the only column available for every model. ★ = best model.
* n° 13–14: on validation, 40 TLEs was still best (26.5 vs 27.7 and 26.7 km), so 40 was kept; on the test, 80 and 120 did better — validation does not predict the test perfectly.
n° 11 was rejected on validation and never tested. Gains proven statistically (95 % interval above 0, week-block bootstrap) for n° 3, 8, 10 and 12.</p>
""")

# ---------------- PAGE 5 ----------------
PAGES.append(f"""<h2>7. Results of the best model (n° 12)</h2>
<p class="sub">Test: 15 Feb – 31 Mar 2025, 270 objects, 64 019 predictions. Same pairs for every model.</p>
<h3>Accuracy per component (km)</h3>
{M.table(["Model", "Radial", "Along-track", "Cross-track", "3D RMSE", "Gain", "3D without ATLAS*", "99th percentile", "Max"],
         [["SGP4", "4.87", "56.03", "0.32", "56.24", "–", "43.94", "173.6", "2&nbsp;572"],
          ["MLP (n° 16)", "", "", "", "54.09", "−3.8 %", "", "149.2", "3&nbsp;393"],
          ["LSTM (n° 15)", "", "", "", "53.32", "−5.2 %", "", "145.1", "3&nbsp;003"],
          ["Transformer (n° 7)", "", "", "", "50.03", "−11.0 %", "", "141.9", "2&nbsp;629"],
          ["<b>Best Transformer (n° 12)</b>", "4.82", "45.67", "0.11", "<b>45.92</b>", "<b>−18.3&nbsp;%</b>", "34.11", "135.9", "2&nbsp;428"]], 4)}
<p class="cap">* ATLAS H R/B (14691) is re-entering the atmosphere: it falls faster than anything in training and carries 39 % of the squared error. Without it, the gain is −22 %.
The max error is one single prediction on another re-entering object (ELECTRON kick stage); no model fixes it, the 99th percentile is a more stable worst case.</p>
<h3>Error by horizon (km, without ATLAS)</h3>
{M.table(["Horizon", "1 day", "2 days", "3 days", "4 days", "5 days", "6 days", "7 days"],
         [["SGP4", "2.1", "7.0", "15.7", "26.4", "43.8", "65.4", "96.9"],
          ["<b>Best model</b>", "1.9", "6.1", "13.1", "21.1", "35.0", "49.2", "75.6"],
          ["Gain", "−10 %", "−13 %", "−17 %", "−20 %", "−20 %", "−25 %", "−22 %"]], 1)}
<p class="cap">The gain grows with the horizon: that is where drag errors pile up. The model improves 266 of the 270 objects.</p>
<h3>Comparison with Chronos (another group member's foundation model) — same exam</h3>
{M.table(["Model", "3D RMSE", "Along-track MAE", "Max", "Inference"],
         [["SGP4", "36.86", "15.16", "444", "–"], ["Best Chronos (Small, LoRA)", "36.99", "16.87", "413", "≈ 289 ms"],
          ["<b>Our Transformer (arch. 3, 20 obj.)</b>", "<b>30.06</b>", "<b>12.55</b>", "<b>336</b>", "a few ms"],
          ["Our LSTM / MLP", "34.28 / 34.26", "", "443 / 405", ""]], 2)}
<p class="cap">Validation set, 20 original objects, 4 330 pairs. Chronos's SGP4 row matches ours exactly, so the pairs are the same. Our models beat Chronos on every column.</p>
<h3>Cost</h3>
{M.table(["Model", "Parameters", "Models averaged", "s / epoch (T4)", "Inference, 1 query (CPU, whole ensemble)"],
         [["MLP", "54 k", "5", "3.9", "≈ 2 ms"], ["LSTM", "43 k", "5", "5.2", "≈ 5 ms"], ["Transformer n° 12", "163 k", "10", "25.1", "≈ 16 ms"]], 2)}
<h3>One model for one satellite? (Hubble, test, km)</h3>
{M.table(["Model", "Hubble test RMSE 3D"],
         [["SGP4 alone", "20.5"], ["Model trained on Hubble only, 40 TLEs", "32.9 to 39.1 ✗"], ["Model trained on Hubble only, 320 TLEs", "20.8 ≈ SGP4"],
          ["Shared model for 270 objects (n° 7)", "18.7 ✓"], ["<b>Best shared model (n° 12)</b>", "<b>17.6 ✓</b>"]], 4)}
<p class="cap">Too few examples for a single satellite: it memorises. One shared model learns from all objects and does better on each.</p>""")

# ---------------- PAGE 6 ----------------
PAGES.append(f"""<h2>8. What we learned</h2>
<h3>What worked</h3>
<ul><li><b>A long history (40 TLEs ≈ 1 month).</b> The only architecture change that really mattered (n° 2 → 3: −13 km). Attention lets today's TLE connect directly with the one 27 days ago.</li>
<li><b>Training on the most recent weeks</b> (train + validation): the biggest gain on 270 objects (n° 8 → 10).</li>
<li><b>Averaging several models:</b> up to 2 km better (n° 5 → 7). More than 5 models brings nothing (n° 10 → 12).</li>
<li><b>Per-satellite scale S</b>: makes the network fair between very low and high satellites.</li>
<li><b>Attention vs simpler models:</b> the Transformer gains 11 %, LSTM and MLP only 4–5 % with the same data.</li></ul>
<h3>What did not work</h3>
<ul><li><b>Looking at other satellites</b> (arch. 4), <b>more objects alone</b> (n° 5), <b>retuning</b> (n° 6): the satellites share the same atmosphere on the same days, so they bring little new information.</li>
<li><b>Solar activity indices</b> (n° 9): better validation, worse test. With one year only, the model learns cases specific to the training period.</li>
<li><b>One model per satellite</b> (Hubble): too few examples, it memorises.</li>
<li><b>Removing the polynomial</b> (n° 17): no real difference — neither helpful nor harmful.</li></ul>
<h3>Limitations (please read before reusing the numbers)</h3>
<ul><li>The <b>"truth" is another TLE</b>, which has its own error (≈ 1–2 km). This matters mostly at 1 day.</li>
<li><b>One year of data</b>, ~240 training days: the main limit. Results plateau after 2–3 epochs, whatever the settings.</li>
<li>The <b>test set was looked at after each trial</b>. The final numbers should be confirmed on a new period (from April 2025).</li>
<li>Test = 6 weeks, near the solar maximum, on objects seen during training (new dates, not new objects).</li>
<li><b>Re-entering objects</b> (ATLAS H R/B, ELECTRON kick stage) are not filtered by the repo and dominate the error.</li></ul>
<h3>Next steps we would suggest</h3>
<ul><li>Several years of data (to see more solar conditions), then re-try solar indices.</li>
<li>Filter re-entering objects like manoeuvres are filtered (mean motion rising &gt; 0.3 rev/day in a year).</li>
<li>Keep 30 objects completely out of training, to measure generalisation to new satellites.</li></ul>
<h2>9. Glossary</h2>
{M.table(["Word", "Meaning"],
         [["Token", "One input vector of the Transformer; here one past TLE (or the query), turned into 64 numbers"],
          ["Self-attention", "Each token computes how much to look at every other token, then mixes their information"],
          ["Query token", "An extra token carrying the question (horizon Δt + orbit); its final state is used to answer"],
          ["Horizon Δt", "How far ahead we predict: 1 to 7 days"],
          ["Residual", "How wrong SGP4 was between two consecutive past TLEs: known history of the error"],
          ["B*", "Drag coefficient inside each TLE"],
          ["Ensemble", "Several identical networks trained from different random starts; we average their answers"],
          ["RMSE / MAE", "Root mean squared error / mean absolute error. RMSE punishes big errors more"]])}
<p class="cap">Code: src/train_archs.py (models and training), src/eval_all.py (evaluation), scripts/kaggle_270.py (Kaggle runs). Results: results/ (126 saved models).</p>""")

html = (f"<!doctype html><html lang=en><meta charset=utf-8><title>SGP4 error correction — full report</title><style>{M.CSS}"
        ".tight td,.tight th{font-size:8.3pt} .flow .box{font-size:7.8pt} .tight h2{margin-top:2mm}</style>"
        + "".join(f"<section class=tight>{x}<footer>{i + 1} / {len(PAGES)}</footer></section>" for i, x in enumerate(PAGES)))
out = M.ROOT / "rapport"
src = out / "full_report.html"
src.write_text(html)
subprocess.run([M.CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={out / 'full_report.pdf'}", src.as_uri()], check=True, capture_output=True, timeout=120)
print("ok")
