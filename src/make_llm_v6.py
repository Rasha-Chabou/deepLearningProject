"""Version v6 de los datos del LLM: v5 (40 TLEs + escala S) entrenado con los 270 objetos candidatos.

Con los 270 objetos hay ~330 000 pares de train: entrenar con todos llevaria >11 h en una T4.
Tomamos una muestra aleatoria de N_TRAIN pares de train repartidos entre los 270 objetos.
Validacion y test NO cambian: son los mismos llm_val_v5.jsonl / llm_test_v5.jsonl de los 20 objetos,
para comparar directamente con v5, con Chronos y con el Transformer en el mismo test.

Mismo preprocesado que src/preprocess.py (limpieza, residuos, pares) y mismos bloques de fechas
que el conjunto de 20 objetos (calculados con sus TLEs), asi que ningun par de train cae en val/test.

Escribe data/processed/llm_train_v6.jsonl.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import process_object, SPLIT, GAP   # noqa: E402

PROC = ROOT / "data" / "processed"
N_TRAIN, N_HIST, N_ESCALA, LLM_HIST, S_MIN_KM = 48000, 40, 20, 5, 0.01

# Bloques de fechas: los mismos que con los 20 objetos
jd20 = pd.read_parquet(PROC / "tles_clean.parquet")["jd"].to_numpy()
t0, t1 = jd20.min(), jd20.max()
fin_train = t0 + SPLIT[0] * (t1 - t0)

cand = pd.read_csv(ROOT / "data" / "candidates.csv").set_index("norad")
tles = pd.read_parquet(ROOT / "data" / "candidates_tles.parquet")

T, P = [], []
for k, (n, g) in enumerate(tles.groupby("Satellite_Number")):
    tl, pr = process_object(g)
    T.append(tl); P.append(pr)
    if k % 30 == 0:
        print(f"{k}/270 objetos procesados", flush=True)
tl = pd.concat(T, ignore_index=True)
pairs = pd.concat(P, ignore_index=True)
tr = pairs[(pairs["jd_i"] >= t0) & (pairs["jd_j"] <= fin_train)]
print(f"pares de train con 270 objetos: {len(tr)}")
tr = tr.sample(min(N_TRAIN, len(tr)), random_state=0)

t = tl.set_index(["norad", "k"]).sort_index()
hist, escala = {}, {}
for norad, g in tl.sort_values(["norad", "k"]).groupby("norad"):
    rT = g["resT"].to_numpy()
    for idx, k in enumerate(g["k"].to_numpy()):
        w = np.abs(rT[max(1, idx - N_ESCALA + 1): idx + 1]); w = w[w > 0]
        escala[(norad, k)] = max(float(np.median(w)), S_MIN_KM) if len(w) else None
        hist[(norad, k)] = rT[max(0, idx - N_HIST + 1): idx + 1]
S_DEF = float(np.median([v for v in escala.values() if v is not None]))

def prompt_v5(p, S):
    h5 = []
    for k in range(int(p.i) - LLM_HIST + 1, int(p.i) + 1):
        if (p.norad, k) not in t.index:
            continue
        r = t.loc[(p.norad, k)]
        h = round((r.jd - p.jd_i) * 24)
        h5.append(f"{h:+d}h: {round(r.resR*1e3)},{round(r.resT*1e3)},{round(r.resN*1e3)}")
    a = t.loc[(p.norad, int(p.i))]
    alt = round((cand.loc[p.norad, "perigee_km"] + cand.loc[p.norad, "apogee_km"]) / 2)
    hs = hist[(p.norad, int(p.i))] / S
    return (f"Object {int(p.norad)} ({cand.loc[p.norad, 'name']}), altitude {alt} km, "
            f"B*={a.bstar:.2e}, {a.n_revday:.4f} rev/day. "
            f"Recent SGP4 residuals R,T,N in m (time relative to anchor TLE): " + " | ".join(h5) +
            f". Typical along-track residual of this object S = {S * 1000:.0f} m. "
            f"Along-track residuals T in units of S of the last {len(hs)} TLEs (about one per day), "
            f"oldest to newest: {' '.join(f'{v:.1f}' for v in hs)}. "
            f"Horizon: {p.dt_days:.2f} days. Predicted SGP4 error R in m, T in units of S, N in m:")

with open(PROC / "llm_train_v6.jsonl", "w") as f:
    for p in tr.itertuples():
        S = escala[(p.norad, int(p.i))] or S_DEF
        comp = f" {round(p.eR*1e3)},{p.eT / S:.1f},{round(p.eN*1e3)}"
        f.write(json.dumps({"prompt": prompt_v5(p, S), "completion": comp, "norad": int(p.norad), "S_km": S}) + "\n")
print(f"llm_train_v6.jsonl: {len(tr)} ejemplos de {tr['norad'].nunique()} objetos")
