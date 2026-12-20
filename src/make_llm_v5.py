"""Version v5 de los datos del LLM: v4 (historia de 40 TLEs) + escala S de cada satelite.

Idea (del Transformer de Racha): un satelite muy bajo tiene errores 100 veces mayores que uno alto.
Si dividimos el along-track por la escala tipica S del satelite, todos los numeros tienen un
tamano parecido y el modelo aprende una sola "forma" para todos.

S = mediana de |residuo T| de los ultimos 20 TLEs hasta el ancla (incluido), solo pasado.
- La historia de 40 residuos T se escribe en unidades de S, con 1 decimal (p. ej. "0.4 -1.2 3.1").
- El objetivo T tambien en unidades de S, con 1 decimal. R y N siguen en metros (son pequenos).
- Cada ejemplo guarda S_km para volver a km: T_km = T_en_S * S_km.

Lee data/processed/llm_{split}.jsonl (v1), pairs.parquet y tles_clean.parquet y escribe
data/processed/llm_{split}_v5.jsonl. Pares, split y test: los mismos.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
N_HIST, N_ESCALA, S_MIN_KM = 40, 20, 0.01

pairs = pd.read_parquet(PROC / "pairs.parquet")
tles = pd.read_parquet(PROC / "tles_clean.parquet").sort_values(["norad", "k"])

hist, escala = {}, {}
for norad, g in tles.groupby("norad"):
    rT = g["resT"].to_numpy()                       # km; el primer TLE de cada objeto tiene 0
    for idx, k in enumerate(g["k"].to_numpy()):
        w = np.abs(rT[max(1, idx - N_ESCALA + 1): idx + 1])
        w = w[w > 0]
        escala[(norad, k)] = max(float(np.median(w)), S_MIN_KM) if len(w) else None
        hist[(norad, k)] = rT[max(0, idx - N_HIST + 1): idx + 1]
S_DEFECTO = float(np.median([v for v in escala.values() if v is not None]))   # para los primeros TLEs

for split in ["train", "val", "test"]:
    out = []
    for line in open(PROC / f"llm_{split}.jsonl"):
        r = json.loads(line)
        p = pairs.loc[r["pair_idx"]]
        S = escala[(p["norad"], p["i"])] or S_DEFECTO
        h = hist[(p["norad"], p["i"])] / S
        head, tail = r["prompt"].split(" Horizon:")
        tail = tail.replace("Predicted SGP4 error R,T,N in m:", "Predicted SGP4 error R in m, T in units of S, N in m:")
        r["prompt"] = (f"{head} Typical along-track residual of this object S = {S * 1000:.0f} m. "
                       f"Along-track residuals T in units of S of the last {len(h)} TLEs (about one per day), "
                       f"oldest to newest: {' '.join(f'{v:.1f}' for v in h)}. Horizon:{tail}")
        R_m, _, N_m = r["completion"].strip().split(",")
        r["completion"] = f" {R_m},{p['eT'] / S:.1f},{N_m}"
        r["S_km"] = S
        out.append(r)
    with open(PROC / f"llm_{split}_v5.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    z = np.array([abs(float(o["completion"].split(",")[1])) for o in out])
    print(f"{split}: {len(out)} ejemplos | |T/S| mediana {np.median(z):.1f}, p99 {np.percentile(z, 99):.0f}")
