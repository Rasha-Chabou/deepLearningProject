# Transformer from scratch — correcting SGP4's error

A small Transformer encoder, written from scratch in PyTorch, that predicts **how wrong SGP4 will be**
1 to 7 days ahead. We then subtract that error:

```
corrected position = SGP4 position − predicted error (R, T, N)
```

**Best result (model n° 12):** 3D RMSE on the test set **45.9 km instead of 56.2 km** for SGP4 on 270 objects
(**−18 %**), and 43.9 instead of 62.5 km on the 20 original objects (−30 %).

> New here? Read [`rapport/full_report.pdf`](rapport/full_report.pdf) first (6 pages, English, with drawings).
> It explains the inputs, the outputs, every architecture and every result.

---

## 1. Where to start

| You want to… | Go to |
|---|---|
| Understand the whole work in 10 minutes | [`rapport/full_report.pdf`](rapport/full_report.pdf) (EN) |
| Learn how a Transformer works, then see ours | [`rapport/transformer_bases.pdf`](rapport/transformer_bases.pdf) (FR) |
| See the 6 evaluation metrics (R, T, N, 3D, max, latency) | [`rapport/metriques_test.pdf`](rapport/metriques_test.pdf) (EN) |
| See the loss comparison (Huber, MSE, MAE, log-cosh, Gaussian) | [`rapport/losses.pdf`](rapport/losses.pdf) (EN) |
| Read the model code | [`src/train_archs.py`](src/train_archs.py) |
| Re-run a training on a free GPU | [§ 5](#5-how-to-run) |
| Get the raw numbers | [`results/`](results/) (JSON) |

## 2. Folder layout

```
Transformer from scratch/
├── src/                      the model and the data pipeline
│   ├── train_transformer.py    architecture 1 (8 TLEs, uses data/processed from the repo)
│   ├── train_archs.py          architectures 2–4, LSTM, MLP, all losses  ← the main file
│   ├── prep_all.py             builds the 270-object dataset with the same rules as src/preprocess.py
│   ├── eval_all.py             test evaluation (270 objects + the 20 original ones)
│   └── evaluate.py             compares architectures 1–4 (bootstrap confidence intervals)
├── scripts/
│   ├── kaggle_run.py           runs architecture 1 in a PRIVATE Kaggle notebook (T4 GPU)
│   ├── kaggle_exp.py           same, for train_archs.py on the 20 objects
│   ├── kaggle_270.py           same, on the 270 objects (prep + train + eval in one notebook)
│   ├── compare_losses.py       builds results/losses.json
│   └── make_*.py               build the PDFs in rapport/ (HTML → PDF with headless Chrome)
├── rapport/                  all reports (PDF)
└── results/                  metrics of every run (JSON only; model weights are not in git)
```

Code comments are in Spanish, like the rest of the repo.

## 3. The model in one picture

```
 INPUT                                                        OUTPUT
 40 history tokens (7 numbers)  ─ Linear 7→64 + position ─┐
                                                          ├─ 41×64 ─ Encoder ×3 ─ query token ─ Head 64→64→9
 1 query token (7 numbers)      ─ MLP 7→64→64 ───────────┘           (4 heads,                 (a, b, c for
                                                                      FF 256,                   R, T, N)
                                                                      pre-norm)                    │
                                                                                                   ▼
   error (km) = k(Δt) × S × (a + b·τ + c·τ²),   τ = Δt / 7      →   corrected = SGP4 − error
```

**Size:** 3 layers, d_model 64, 4 heads, feed-forward 256, 41 tokens, ≈ 163 000 parameters.

### Inputs

**40 history tokens**, one per past TLE of the satellite (oldest → today):

| # | Feature | Meaning | Normalisation |
|---|---|---|---|
| 1 | time_rel | how long ago this TLE was | (epoch − today) / 40 |
| 2 | gap | days since the previous TLE | capped at 5 |
| 3–5 | res R, T, N | SGP4's error on the previous TLE gap (known past error) | ÷ satellite scale S, clipped ±8 |
| 6 | ΔB* | change of the drag coefficient vs today | relative, clipped ±3 |
| 7 | jump | abnormal TLE flag | 0 / 1 |

**1 query token** (the question: "what will the error be in Δt days, for this satellite?"):

| # | Feature | Meaning |
|---|---|---|
| 1–2 | τ, τ² | horizon, τ = Δt / 7 |
| 3–7 | n, e, cos i, log S, log \|B*\| | orbit of the satellite today (z-scored on train) |

**S** = median |residual| over the satellite's last 20 TLEs (past only). Dividing by S lets one network
handle very low and high satellites together.

### Output

9 numbers (a, b, c for R, T, N) → error = a + b·τ + c·τ² → × S (back to km) → × k(Δt), a per-horizon
calibration fitted on validation. For the errors at 1…7 days, ask 7 queries (only τ changes).
The last layer starts at zero, so an untrained model is exactly SGP4.

### Training

| Setting | Value |
|---|---|
| Loss | Huber (smooth L1, β = 1) on error ÷ S |
| Optimiser | AdamW, lr 5·10⁻⁴, OneCycle, batch 256, dropout 0.2 |
| Model selection | validation RMSE; best epoch ≈ 3 on 270 objects |
| Ensemble | average of 10 models (different seeds) |
| Final model | retrained on train + validation for 3 epochs |
| Hardware | Kaggle T4 GPU, ≈ 25 s per epoch |

## 4. Data and splits

Same data and rules as the rest of the repo (`src/preprocess.py`): one example = a TLE today + a TLE 1–7
days later; target = SGP4 propagation error in R, T, N (km). First the repo's 20 objects, then all
270 candidates (`prep_all.py`, same code). Chronological split with a 7-day gap between blocks:

| Block | Dates | Examples (270 objects) |
|---|---|---|
| Train | 27 Apr – 20 Dec 2024 | ≈ 332 000 |
| Validation | 27 Dec 2024 – 8 Feb 2025 | 58 389 |
| Test | 15 Feb – 31 Mar 2025 | 64 019 |

## 5. How to run

Requirements: Python 3.10+, `torch`, `numpy`, `pandas`, `pyarrow`, `sgp4`, and the `kaggle` CLI for GPU runs.

```bash
# from the repo root
cd "Transformer from scratch"

# 1. build the 270-object dataset (≈ 20–40 min on a laptop)
python src/prep_all.py --repo .. --out d270

# 2. train the best recipe (n° 12): 10 models, train + val, 3 epochs, Huber
python src/train_archs.py --data d270 --L 40 --alphas 0 --seeds 10 --stop-at 3 --patience 15 --trainval --out run_best

# 3. evaluate on the test set (all objects + the 20 original ones)
python src/eval_all.py --data d270 --run run_best/final --orig ../data/processed
```

Useful options of `train_archs.py`: `--L` (history length), `--arch transformer|lstm|mlp`,
`--loss huber|mse|l1|logcosh|nll`, `--direct` (3 outputs, no polynomial), `--cross` (architecture 4),
`--sw SW-All.csv` (solar activity).

**On a free Kaggle GPU** (needs your own `~/.kaggle` credentials; notebooks are created private):

```bash
python scripts/kaggle_270.py my-run "--L 40 --alphas 0 --seeds 10 --stop-at 3 --patience 15 --trainval"
```

Several runs in one notebook: separate them with `||`. Results are downloaded into `results/my-run/`.

## 6. Results

Test, 3D RMSE in km (lower is better). "20 orig." is the only column available for every model.

| N° | Model | What changes | Trained on | Test, 20 orig. | Test, 270 obj. |
|---|---|---|---|---|---|
| – | SGP4 alone | no correction | – | 62.5 | 56.2 |
| 1 | Architecture 1 | simple Transformer, 8 TLEs | 20 obj. | 60.9 | – |
| 2 | Architecture 2 | + per-satellite scale S | 20 obj. | 61.9 | – |
| 3 | **Architecture 3** | + 40 TLEs instead of 8 | 20 obj. | **48.5** | – |
| 4 | Architecture 4 | + cross-attention to other satellites | 20 obj. | 60.5 | – |
| 5 | Arch. 3 | 270 objects, 1 model | 270 | 51.1 | 52.3 |
| 6 | Arch. 3 | retuned settings | 270 | 52.4 | 56.8 |
| 7 | Arch. 3 | average of 5 models | 270 | 50.5 | 50.0 |
| 8 | Arch. 3 | + per-horizon calibration | 270 | 48.9 | 49.1 |
| 9 | Arch. 3 | + solar activity (F10.7, Ap) | 270 | 58.2 | 56.4 |
| 10 | Arch. 3 | trained on train + validation | 270 + val | 43.7 | 46.3 |
| 11 | Arch. 3 | more weight on recent examples | 270 | rejected on validation | |
| 12 | **Arch. 3 ★ best** | average of 10 models | 270 + val | **43.9** | **45.9** |
| 13 | Arch. 3 | 80 TLEs | 270 | 48.2 | 47.1 |
| 14 | Arch. 3 | 120 TLEs | 270 | 51.9 | 45.6 |
| 15 | LSTM | recurrent network instead of attention | 270 | 51.4 | 53.3 |
| 16 | MLP | dense network, no attention | 270 | 46.6 | 54.1 |
| 17 | Arch. 3 | direct output (no a + bτ + cτ²) | 270 + val | 42.2 | 46.7 |

n° 13–14 were not chosen because validation preferred 40 TLEs. Gains are statistically proven
(week-block bootstrap, 95 % interval above 0) for n° 3, 8, 10 and 12.

**Losses** (n° 12 recipe, only the loss changes, test 270 objects): Huber 45.9, MSE 45.9, MAE 45.8,
log-cosh 45.9, Gaussian NLL 55.3 (fails). Huber is kept (best on validation). See `rapport/losses.pdf`.

**Best model, per component (test, km):** radial 4.87 → 4.82, along-track 56.03 → 45.67,
cross-track 0.32 → 0.11, 99th percentile 174 → 136. It improves 266 of the 270 objects.

**By horizon (test, without the re-entering ATLAS H R/B, km):**

| | 1 d | 2 d | 3 d | 4 d | 5 d | 6 d | 7 d |
|---|---|---|---|---|---|---|---|
| SGP4 | 2.1 | 7.0 | 15.7 | 26.4 | 43.8 | 65.4 | 96.9 |
| Best model | 1.9 | 6.1 | 13.1 | 21.1 | 35.0 | 49.2 | 75.6 |

## 7. What we learned

- **What worked:** a long history (40 TLEs ≈ one solar rotation of 27 days), training on the most recent
  weeks, averaging several models, the per-satellite scale S.
- **What did not:** looking at the other satellites, more objects alone, solar indices (one year of data
  is too little), one model per satellite, simpler networks (LSTM / MLP gain half as much).
- **Limits:** the "truth" is another TLE; only one year of data; the test set was looked at after each
  trial, so the final numbers should be confirmed on a new period (from April 2025); re-entering
  objects (ATLAS H R/B, ELECTRON kick stage) dominate the error and are not filtered by the repo.

## 8. Reports in `rapport/`

| File | Language | Content |
|---|---|---|
| `full_report.pdf` | EN | everything: data, inputs/outputs, all architectures drawn, all results |
| `transformer_bases.pdf` | FR | Transformer basics, then our model piece by piece |
| `metriques_test.pdf` | EN | the 6 evaluation metrics on the test set |
| `losses.pdf` | EN | comparison of 5 training losses |
| `resume_modeles.pdf` | FR | one table of every model tried |
| `rapport_transformers.pdf` | FR | architectures 1–4 on 20 objects, in detail |
| `rapport_270_objets.pdf` | FR | the move to 270 objects, trials 1–5 |
