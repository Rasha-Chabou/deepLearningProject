"""Compare training losses with the n° 12 protocol: validation (3 models) + calibrated test (10 models, train+val).

    ../.venv/bin/python scripts/compare_losses.py <pairs.parquet>   ->  results/losses.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
ATLAS = 14691
RUNS = {  # loss: (validation run, test run)
    "Huber": (R / "sgp4-arch3-270-recA/run0/final", R / "sgp4-arch3-270-recB/run0/final"),
    "MSE": (R / "sgp4-loss/run0/final", R / "sgp4-loss/run2/final"),
    "MAE (L1)": (R / "sgp4-loss/run1/final", R / "sgp4-loss/run3/final"),
    "Log-cosh": (R / "sgp4-loss2/run1/final", R / "sgp4-loss2/run3/final"),
    "Gaussian NLL": (R / "sgp4-loss2/run0/final", R / "sgp4-loss2/run2/final"),
}
pairs = pd.read_parquet(sys.argv[1])
orig = set(pd.read_csv(ROOT / "data/processed/selected_objects.csv")["norad"])
rmse = lambda e: float(np.sqrt((e ** 2).sum(1).mean()))


def load(run, split):
    d = np.load(run / f"pred_{split}.npz")
    q = pairs.iloc[d["pair_idx"]]
    return d["pred"], q[["eR", "eT", "eN"]].values, q["norad"].values, q["dt_bin"].values


def calib(p, y, nor, b):
    m = nor != ATLAS
    return {k: np.clip((y[m & (b == k)] * p[m & (b == k)]).sum(0) / (p[m & (b == k)] ** 2).sum(0), 0, 1.5) for k in range(1, 8)}


def boot(y, p1, p2, jd, n=2000, seed=0):  # week blocks: gain of p1 vs p2 (%)
    w = ((jd - jd.min()) // 7).astype(int)
    ws = np.unique(w)
    idx = [np.flatnonzero(w == k) for k in ws]
    rng = np.random.default_rng(seed)
    g = []
    for _ in range(n):
        s = np.concatenate([idx[k] for k in rng.integers(0, len(ws), len(ws))])
        g.append(100 * (1 - rmse(y[s] - p1[s]) / rmse(y[s] - p2[s])))
    return [float(x) for x in np.percentile(g, [2.5, 50, 97.5])]


out, preds = {}, {}
for name, (rv, rt) in RUNS.items():
    if not (rv / "pred_val.npz").exists() or not (rt / "pred_test.npz").exists():
        print("missing", name)
        continue
    pv, yv, nv, bv = load(rv, "val")
    k = calib(pv, yv, nv, bv)
    pt, yt, nt, bt = load(rt, "test")
    pc = pt * np.stack([k[x] for x in bt])
    preds[name] = pc
    na, o = nt != ATLAS, np.isin(nt, list(orig))
    sat = [rmse(yt[nt == s] - pc[nt == s]) < rmse(yt[nt == s]) for s in np.unique(nt)]
    out[name] = {"val": rmse(yv - pv), "val_sgp4": rmse(yv), "test": rmse(yt - pc), "test_raw": rmse(yt - pt), "test_sgp4": rmse(yt),
                 "noatlas": rmse(yt[na] - pc[na]), "noatlas_sgp4": rmse(yt[na]), "orig20": rmse(yt[o] - pc[o]), "orig20_sgp4": rmse(yt[o]),
                 "improved": int(sum(sat)), "n_obj": len(sat), "T": float(np.sqrt(((yt[:, 1] - pc[:, 1]) ** 2).mean())),
                 "p99": float(np.percentile(np.linalg.norm(yt - pc, axis=1), 99)),
                 "by_dt": [rmse(yt[na & (bt == d)] - pc[na & (bt == d)]) for d in range(1, 8)],
                 "by_dt_sgp4": [rmse(yt[na & (bt == d)]) for d in range(1, 8)]}
    jd, ytest = pairs.iloc[np.load(rt / "pred_test.npz")["pair_idx"]]["jd_j"].values, yt
for name in out:
    if name != "Huber" and "Huber" in preds:
        out[name]["vs_huber_ci"] = boot(ytest, preds[name], preds["Huber"], jd)
for n, v in out.items():
    print(f"{n:14s} val {v['val']:.2f}  test {v['test']:.2f} (raw {v['test_raw']:.2f})  noATLAS {v['noatlas']:.2f}  orig20 {v['orig20']:.2f}"
          f"  improved {v['improved']}/{v['n_obj']}  p99 {v['p99']:.1f}  CI {v.get('vs_huber_ci')}")
(R / "losses.json").write_text(json.dumps(out, indent=1))
