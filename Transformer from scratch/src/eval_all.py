"""Evalúa en test el modelo entrenado con 270 objetos: todos los objetos y los 20 originales.

    python src/eval_all.py --data <datos 270> --run <carpeta final> --orig <data/processed original>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def rmse(e):
    return float(np.sqrt((np.asarray(e, np.float64) ** 2).sum(1).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--orig", required=True)
    a = p.parse_args()
    pairs = pd.read_parquet(Path(a.data) / "pairs.parquet")
    c = pd.read_csv(Path(a.data) / "selected_objects.csv", index_col=0)
    orig20 = set(pd.read_csv(Path(a.orig) / "selected_objects.csv")["norad"])
    res = {}
    for sp in ("val", "test"):
        d = np.load(Path(a.run) / f"pred_{sp}.npz")
        q = pairs.iloc[d["pair_idx"]]
        y, pr = q[["eR", "eT", "eN"]].values, d["pred"]
        alt = c.loc[q["norad"], "alt_km"].values
        m20 = q["norad"].isin(orig20).values
        r = {}
        for name, m in (("270 objetos", np.ones(len(q), bool)), ("20 originales", m20), ("250 nuevos", ~m20)):
            r[name] = {"n": int(m.sum()), "sgp4": rmse(y[m]), "model": rmse((y - pr)[m]),
                       "per_seed": [rmse((y - s)[m]) for s in d["per_seed"]],
                       "ratio_sat": float(np.mean([rmse((y - pr)[m & (q.norad.values == n)]) / rmse(y[m & (q.norad.values == n)])
                                                   for n in np.unique(q.norad.values[m])])),
                       "by_alt": {f"{l}-{l + 100}": [rmse(y[m & (alt >= l) & (alt < l + 100)]), rmse((y - pr)[m & (alt >= l) & (alt < l + 100)])]
                                  for l in range(400, 800, 100) if (m & (alt >= l) & (alt < l + 100)).any()}}
        res[sp] = r
        if sp == "test":
            np.savez_compressed(Path(a.run) / "test20_keys.npz", norad=q["norad"].values[m20], i=q["i"].values[m20],
                                j=q["j"].values[m20], pred=pr[m20], per_seed=d["per_seed"][:, m20])
    print(json.dumps(res, indent=1))
    (Path(a.run) / "eval_all.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
