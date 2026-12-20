"""Version v4 de los datos del LLM: v1 (error en metros) + historia larga.

Idea (del Transformer de Racha): con solo 5 TLEs de historia el modelo no ve el ciclo de
rotacion del Sol (~27 dias), que modula el frenado. Con 40 TLEs (~40 dias) si.
Aqui anadimos al prompt el residuo along-track (T, en metros enteros) de los ultimos 40 TLEs
hasta el ancla (incluido), del mas antiguo al mas reciente. Solo pasado: nada del futuro.
Los R y N siguen con 5 TLEs (son pequenos y casi no cambian).

Lee data/processed/llm_{split}.jsonl, pairs.parquet y tles_clean.parquet y escribe
data/processed/llm_{split}_v4.jsonl. Pares, split y test: los mismos.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
N_HIST = 40

pairs = pd.read_parquet(PROC / "pairs.parquet")
tles = pd.read_parquet(PROC / "tles_clean.parquet").sort_values(["norad", "k"])
hist = {}
for norad, g in tles.groupby("norad"):
    rT = np.round(g["resT"].to_numpy() * 1000).astype(int)   # km -> m
    for idx, k in enumerate(g["k"].to_numpy()):
        hist[(norad, k)] = rT[max(0, idx - N_HIST + 1): idx + 1]

for split in ["train", "val", "test"]:
    out, largo = [], []
    for line in open(PROC / f"llm_{split}.jsonl"):
        r = json.loads(line)
        p = pairs.loc[r["pair_idx"]]
        h = hist[(p["norad"], p["i"])]
        head, tail = r["prompt"].split(" Horizon:")
        r["prompt"] = (f"{head} Along-track residuals T in m of the last {len(h)} TLEs (about one per day), "
                       f"oldest to newest: {' '.join(str(v) for v in h)}. Horizon:{tail}")
        out.append(r); largo.append(len(h))
    with open(PROC / f"llm_{split}_v4.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"{split}: {len(out)} ejemplos, historia media {np.mean(largo):.1f} TLEs (min {min(largo)})")
