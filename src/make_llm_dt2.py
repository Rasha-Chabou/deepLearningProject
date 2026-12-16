"""Version v2 de los datos del LLM: el modelo predice el error dividido por dt^2.

El error along-track (T) crece aproximadamente con dt^2 (arrastre), asi que al
dividir por dt^2 todos los numeros quedan de un tamano parecido y el modelo no
tiene que adivinar cuantas cifras escribir. Para volver a metros:
    error_m = prediccion * dt_dias**2

Lee data/processed/llm_{split}.jsonl y pairs.parquet y escribe
data/processed/llm_{split}_dt2.jsonl. Los pares, el split y el test son los mismos.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROC = Path(__file__).resolve().parents[1] / "data" / "processed"
OLD_TAIL = "Predicted SGP4 error R,T,N in m:"
NEW_TAIL = "Predicted SGP4 error divided by horizon^2, R,T,N in m/day^2:"

pairs = pd.read_parquet(PROC / "pairs.parquet")
for split in ["train", "val", "test"]:
    rows = [json.loads(l) for l in open(PROC / f"llm_{split}.jsonl")]
    out, err = [], []
    for r in rows:
        p = pairs.loc[r["pair_idx"]]
        dt2 = p["dt_days"] ** 2
        e_m = np.array([p["eR"], p["eT"], p["eN"]]) * 1000
        q = np.round(e_m / dt2).astype(int)
        assert r["prompt"].endswith(OLD_TAIL)
        out.append({"pair_idx": r["pair_idx"], "dt_days": round(float(p["dt_days"]), 6),
                    "prompt": r["prompt"][: -len(OLD_TAIL)] + NEW_TAIL,
                    "completion": " " + ",".join(str(v) for v in q)})
        err.append(np.abs(q * dt2 - e_m).max())
    with open(PROC / f"llm_{split}_dt2.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(f"{split}: {len(out)} ejemplos, error maximo por redondear {max(err):.1f} m")
