"""Prepara los 270 objetos candidatos con el mismo código que src/preprocess.py (20 objetos).

    python src/prep_all.py --repo <carpeta del repo> --out <carpeta de salida>

Mismo procesado por objeto (limpieza, residuos, saltos, pares) y mismas fechas de los bloques
train/val/test que con 20 objetos, para que la comparación sea justa.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0, help="solo para pruebas")
    a = p.parse_args()
    repo, out = Path(a.repo), Path(a.out)
    sys.path.insert(0, str(repo / "src"))
    import preprocess as P

    c = pd.read_csv(repo / "data/candidates.csv", index_col=0)
    d = pd.read_parquet(repo / "data/candidates_tles.parquet")
    c["alt_km"] = (c["perigee_km"] + c["apogee_km"]) / 2
    T, PR, t0 = [], [], time.time()
    for n in (c.index[:a.limit] if a.limit else c.index):
        try:
            tl, pr = P.process_object(d[d["Satellite_Number"] == n])
        except Exception as e:  # un objeto que SGP4 no sabe procesar no para el resto
            print(f"{n}: omitido ({e})")
            continue
        T.append(tl)
        PR.append(pr)
    tl, pairs = pd.concat(T, ignore_index=True), pd.concat(PR, ignore_index=True)
    # mismas fronteras de bloques que con 20 objetos
    orig = pd.read_parquet(repo / "data/processed/tles_clean.parquet")["jd"].values
    blocks = P.split(pairs, orig)
    pairs["dt_bin"] = pairs["dt_days"].round().astype(int)
    out.mkdir(parents=True, exist_ok=True)
    tl.to_parquet(out / "tles_clean.parquet")
    pairs.to_parquet(out / "pairs.parquet")
    c.to_csv(out / "selected_objects.csv")
    print(f"{tl['norad'].nunique()} objetos, {len(tl)} TLEs, {int(tl['jump'].sum())} saltos, {time.time() - t0:.0f} s")
    print(pairs["split"].value_counts().to_dict())
    print("bloques:", {k: [round(x - 2460000, 1) for x in v] for k, v in blocks.items()})


if __name__ == "__main__":
    main()
