# SGP4 error prediction (M2 SAR, Deep Learning)

Predicción del error de posición de SGP4 a 1–7 días para objetos LEO sin maniobras, comparando
tres modelos: un Transformer desde cero, Chronos con LoRA y un LLM pequeño con fine-tuning.

## Datos

Fuente: **SpaceTrack-TimeSeries** (Xu y Guo, 2025), [arXiv 2506.13034](https://arxiv.org/abs/2506.13034),
datos en [Figshare, DOI 10.6084/m9.figshare.29067764](https://figshare.com/articles/dataset/SpaceTrack-TimeSeries_Time_Series_Dataset_towards_Satellite_Orbit_Analysis/29067764).
TLEs de Space-Track del 27 abr 2024 al 31 mar 2025. Solo usamos la parte de TLEs, no las efemérides
(solo Starlink, una semana).

| Fichero | Qué es |
|---|---|
| `data/catalog_summary.csv` | los 27.086 objetos del dataset: nº de TLEs, perigeo y apogeo medianos (km), primera y última época |
| `data/candidates.csv` | 270 objetos candidatos: cuerpos de cohete con perigeo ≥ 400 km, apogeo ≤ 800 km y ≥ 300 TLEs, más HST (20580) y ENVISAT (27386) |
| `data/candidates_tles.parquet` | los 88.234 TLEs de esos candidatos |
| `scripts/get_data.py` | regenera todo lo anterior desde Figshare (el bruto completo pesa 1,4 GB y no está en el repo) |

De los 270 candidatos tenéis que **elegir 15–20**, repartidos en altitud.

### Columnas y unidades

`Satellite_Number` (NORAD), `Satellite_Name`, `International_Designator`, `Timestamp` (época, UTC),
`Mean_Anomaly`, `Right_Ascension_of_Node`, `Argument_of_Perigee`, `Inclination` (**radianes**),
`Eccentricity`, `Mean_Motion` (**rad/min**), `First_Derivative_of_Mean_Motion` y
`Second_Derivative_of_Mean_Motion` (rad/min² y rad/min³), `BSTAR_Drag_Term` (1/radio terrestre),
`Revolution_Number_at_Epoch`, `Element_Number`.

### Cosas a tener en cuenta

- **~1 TLE al día por objeto** (el dataset guarda una foto diaria), no 1–3. Con Δt de 1 a 7 días
  salen unos 7 pares por TLE ancla: unos 2.300 pares por objeto, ~45.000 con 20 objetos.
- **No trae las dos líneas del TLE**, solo los elementos. SGP4 se crea con `Satrec.sgp4init`
  (época en días desde 1949-12-31):

```python
from sgp4.api import Satrec, WGS72
jd = pd.Timestamp(r.Timestamp).to_julian_date()
s = Satrec()
s.sgp4init(WGS72, "i", int(r.Satellite_Number), jd - 2433281.5, r.BSTAR_Drag_Term,
           r.First_Derivative_of_Mean_Motion, r.Second_Derivative_of_Mean_Motion,
           r.Eccentricity, r.Argument_of_Perigee, r.Inclination, r.Mean_Anomaly,
           r.Mean_Motion, r.Right_Ascension_of_Node)
```

  Comprobado con el HST: sale a ~514 km de altitud y ~7,6 km/s.
- **Hay épocas casi repetidas** entre días consecutivos (cuando no hubo TLE nuevo): quitad duplicados.
- **Las maniobras no están marcadas.** Los cuerpos de cohete casi nunca maniobran, pero mirad que el
  movimiento medio no dé saltos.
- **Todo el periodo cae cerca del máximo del ciclo solar 25**: comentarlo en el informe.
