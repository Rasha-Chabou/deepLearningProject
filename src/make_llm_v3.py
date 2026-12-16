"""Version v3 de los datos del LLM: v2 (error / dt^2) + la caida observada.

Idea fisica: el error along-track (T) de SGP4 viene sobre todo del arrastre
atmosferico. Si el satelite esta cayendo mas rapido de lo que SGP4 supone, su
numero de vueltas al dia (mean motion, n) sube mas deprisa. Asi que medimos la
"caida observada": la pendiente de n frente al tiempo con los TLEs de los
ultimos 7 dias (solo TLEs anteriores o iguales al TLE ancla, nada del futuro).

Unidades: 1e-5 rev/dia^2, redondeado a entero (el LLM lee digito a digito).
Ejemplo: 123 significa que n sube 0.00123 rev/dia cada dia.

Lee data/processed/llm_{split}_dt2.jsonl, pairs.parquet y tles_clean.parquet y
escribe data/processed/llm_{split}_v3.jsonl. Pares, split y test: los mismos.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
WINDOW_DAYS = 7
MIN_TLES = 3

pairs = pd.read_parquet(PROC / "pairs.parquet")
tles = pd.read_parquet(PROC / "tles_clean.parquet").sort_values(["norad", "k"])

# caida observada en cada TLE (usando solo el pasado)
trend = {}
for norad, g in tles.groupby("norad"):
    jd, n = g["jd"].to_numpy(), g["n_revday"].to_numpy()
    for idx, k in enumerate(g["k"].to_numpy()):
        m = (jd >= jd[idx] - WINDOW_DAYS) & (jd <= jd[idx])
        trend[(norad, k)] = np.polyfit(jd[m] - jd[idx], n[m], 1)[0] if m.sum() >= MIN_TLES else np.nan

for split in ["train", "val", "test"]:
    out, n_missing = [], 0
    for line in open(PROC / f"llm_{split}_dt2.jsonl"):
        r = json.loads(line)
        p = pairs.loc[r["pair_idx"]]
        s = trend[(p["norad"], p["i"])]
        if np.isnan(s):
            txt, n_missing = "n/a", n_missing + 1
        else:
            txt = f"{int(round(s * 1e5))}e-5 rev/day^2"
        head, tail = r["prompt"].split(" Horizon:")
        r["prompt"] = f"{head} Observed mean-motion trend over last {WINDOW_DAYS} days: {txt}. Horizon:{tail}"
        out.append(r)
    with open(PROC / f"llm_{split}_v3.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"{split}: {len(out)} ejemplos, sin tendencia (pocos TLEs): {n_missing}")
