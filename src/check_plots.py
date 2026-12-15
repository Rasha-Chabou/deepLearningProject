"""Figuras de comprobación: error de SGP4 frente al horizonte (debe salir ~parábola, sobre todo en T)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
p = pd.read_parquet(ROOT / "data/processed/pairs.parquet")
s = pd.read_csv(ROOT / "data/processed/selected_objects.csv", index_col=0)
p["alt"] = p["norad"].map(s["alt_km"])
p["band"] = pd.cut(p["alt"], [400, 500, 600, 700, 800], labels=["400-500", "500-600", "600-700", "700-800"])
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for c, lab in zip(["eR", "eT", "eN"], ["radial", "along-track", "cross-track"]):
    r = p.groupby("dt_bin")[c].apply(lambda x: np.sqrt((x**2).mean()))
    ax[0].semilogy(r.index, r.values, "o-", label=lab)
ax[0].set_title("RMSE por componente (todos los objetos)")
for b, g in p.groupby("band", observed=True):
    r = g.groupby("dt_bin")["eT"].apply(lambda x: np.sqrt((x**2).mean()))
    ax[1].plot(r.index, r.values, "o-", label=f"{b} km")
ax[1].set_title("RMSE along-track por altitud")
for a in ax:
    a.set_xlabel("horizonte Δt (días)"); a.set_ylabel("km"); a.grid(alpha=0.3); a.legend(fontsize=8)
fig.suptitle("Error de SGP4 frente al siguiente TLE (abr 2024 - mar 2025)")
fig.tight_layout(); fig.savefig(ROOT / "figures/sgp4_error_vs_dt.png", dpi=150)
