"""Regenera los ficheros de data/ a partir del dataset SpaceTrack-TimeSeries (Figshare).

No descarga el zip entero (10,5 GB): lee solo la parte de TLEs (~0,6 GB comprimida)
con peticiones por rangos.

    pip install remotezip pandas pyarrow
    python scripts/get_data.py
"""
from pathlib import Path

import pandas as pd
from remotezip import RemoteZip

URL = "https://ndownloader.figshare.com/files/55333235"  # data.zip, DOI 10.6084/m9.figshare.29067764
OUT = Path(__file__).resolve().parents[1] / "data"
RAW = OUT / "raw"
MU, RE = 398600.4418, 6378.137


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL) as z:
        files = [i for i in z.infolist()
                 if i.filename.startswith("data/TLE/full_data/") and i.filename.endswith(".csv")]
        for i in files:
            z.extract(i, RAW)
    df = pd.concat([pd.read_csv(f) for f in sorted(RAW.rglob("*.csv"))], ignore_index=True)

    n = df["Mean_Motion"] / 60  # rad/min -> rad/s
    a = (MU / n**2) ** (1 / 3)
    df["perigee_km"] = a * (1 - df["Eccentricity"]) - RE
    df["apogee_km"] = a * (1 + df["Eccentricity"]) - RE

    g = df.groupby("Satellite_Number").agg(
        name=("Satellite_Name", "first"), n_tles=("Timestamp", "size"),
        perigee_km=("perigee_km", "median"), apogee_km=("apogee_km", "median"),
        first_epoch=("Timestamp", "min"), last_epoch=("Timestamp", "max")).round(1)
    g.index.name = "norad"
    g.to_csv(OUT / "catalog_summary.csv")

    # candidatos: cuerpos de cohete casi siempre sin maniobras, 400-800 km, todo el año,
    # más HST (sin propulsión) y ENVISAT (inactivo)
    pool = g[(g["name"].str.contains("R/B") & (g["perigee_km"] >= 400) & (g["apogee_km"] <= 800)
              & (g["n_tles"] >= 300)) | g.index.isin([20580, 27386])]
    pool.to_csv(OUT / "candidates.csv")
    sub = df[df["Satellite_Number"].isin(pool.index)].drop(columns=["perigee_km", "apogee_km"])
    sub.sort_values(["Satellite_Number", "Timestamp"]).to_parquet(
        OUT / "candidates_tles.parquet", index=False)
    print(f"{len(g)} objetos en total, {len(pool)} candidatos, {len(sub)} TLEs guardados")


if __name__ == "__main__":
    main()
