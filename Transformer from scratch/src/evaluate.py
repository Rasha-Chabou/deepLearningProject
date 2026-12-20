"""Compara las cuatro arquitecturas sobre los mismos pares (val y test) y guarda results/comparison.json.

Intervalos de confianza: bootstrap por semanas (los pares cercanos en el tiempo no son independientes).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
RUNS = {"Arch. 1": R / "kaggle/final/pred_A_{}.npz", "Arch. 2": R / "sgp4-arch2/arch2/final/pred_{}.npz",
        "Arch. 3": R / "sgp4-arch3/arch3_L40/final/pred_{}.npz", "Arch. 4": R / "sgp4-arch4/arch4/final/pred_{}.npz"}


def rmse(se):
    return float(np.sqrt(np.mean(se)))


def main():
    pairs = pd.read_parquet(ROOT / "data/processed/pairs.parquet")
    alt = pd.read_csv(ROOT / "data/processed/selected_objects.csv").set_index("norad")["alt_km"]
    res = {}
    for sp in ("val", "test"):
        q = pairs[pairs["split"] == sp]
        y = q[["eR", "eT", "eN"]].values
        a, norad, dt = alt.loc[q["norad"]].values, q["norad"].values, q["dt_bin"].values
        week = ((q["jd_i"] - q["jd_i"].min()) // 7).astype(int).values
        se = {"SGP4": (y ** 2).sum(1)}
        for name, f in RUNS.items():
            d = np.load(str(f).format(sp))
            assert (d["pair_idx"] == q.index.values).all(), name
            se[name] = ((y - d["pred"]) ** 2).sum(1)
        W = [np.flatnonzero(week == w) for w in np.unique(week)]
        rng = np.random.default_rng(0)
        boot = [np.concatenate([W[j] for j in rng.integers(len(W), size=len(W))]) for _ in range(2000)]
        ratio = lambda e: float(np.mean([rmse(e[norad == n]) / rmse(se["SGP4"][norad == n]) for n in np.unique(norad)]))
        out = {}
        for name, e in se.items():
            g = [100 * (1 - rmse(e[b]) / rmse(se["SGP4"][b])) for b in boot]
            out[name] = {"rmse": rmse(e), "median": float(np.median(np.sqrt(e))), "gain_pct": 100 * (1 - rmse(e) / rmse(se["SGP4"])),
                         "gain_ci95": np.percentile(g, [2.5, 97.5]).tolist(), "ratio_sat": ratio(e),
                         "sats_better": int(sum(rmse(e[norad == n]) < rmse(se["SGP4"][norad == n]) for n in np.unique(norad))),
                         "by_dt": {int(k): rmse(e[dt == k]) for k in np.unique(dt)},
                         "by_alt": {f"{l}-{l + 100}": rmse(e[(a >= l) & (a < l + 100)]) for l in range(400, 800, 100)},
                         "by_week": [rmse(e[w]) for w in W],
                         "by_sat": {int(n): rmse(e[norad == n]) for n in np.unique(norad)}}
        names = list(se)
        for p, c in zip(names[1:], names[2:]):
            d = [rmse(se[p][b]) - rmse(se[c][b]) for b in boot]
            out[c]["vs_prev_km_ci95"] = np.percentile(d, [2.5, 97.5]).tolist()
        res[sp] = out
        print(f"\n{sp} (n={len(q)}, {len(W)} semanas)")
        for k, v in out.items():
            print(f"  {k:8s} RMSE {v['rmse']:6.2f}  mediana {v['median']:5.2f}  ganancia {v['gain_pct']:5.1f}% "
                  f"IC95 [{v['gain_ci95'][0]:.1f}, {v['gain_ci95'][1]:.1f}]  ratio/sat {v['ratio_sat']:.3f}  mejor en {v['sats_better']}/20"
                  + (f"  vs anterior (km) [{v['vs_prev_km_ci95'][0]:.2f}, {v['vs_prev_km_ci95'][1]:.2f}]" if "vs_prev_km_ci95" in v else ""))
            print("      alt", {i: round(x, 2) for i, x in v["by_alt"].items()}, "dt", [round(x, 1) for x in v["by_dt"].values()])
            print("      sem", [round(x, 1) for x in v["by_week"]])
    (R / "comparison.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
