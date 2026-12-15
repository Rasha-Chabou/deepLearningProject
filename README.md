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

## Datos preprocesados (`data/processed/`, se regeneran con `python src/preprocess.py`)

**20 objetos** (`selected_objects.csv`): 18 cuerpos de cohete sin saltos en el movimiento medio, casi
circulares, con TLEs todo el año y repartidos de 400 a 780 km, más el HST y ENVISAT.
**33.279 pares** (ancla, verdad) con 1 ≤ Δt ≤ 7 días.

| Bloque | Fechas | Pares | RMSE 3D de SGP4 sin corregir | Persistencia |
|---|---|---|---|---|
| train | 27 abr – 20 dic 2024 | 24.251 | 48,2 km | 63,8 km |
| val | 27 dic 2024 – 8 feb 2025 | 4.330 | 36,9 km | 51,3 km |
| test | 15 feb – 31 mar 2025 | 4.698 | 62,5 km | 88,2 km |

Hueco de 7 días entre bloques; un par solo cuenta si sus dos TLEs están dentro del bloque.
El error crece como ~Δt² y casi todo está en along-track (`figures/sgp4_error_vs_dt.png`):
RMSE 3D de SGP4 en test de 3 km a 1 día y 130 km a 7 días. Domina la franja de 400–500 km
(máximo solar): conviene entrenar con la pérdida normalizada y reportar también por altitud.

| Fichero | Para quién | Contenido |
|---|---|---|
| `pairs.parquet` | todas | un par por fila: `norad, i, j, jd_i, jd_j, dt_days, eR, eT, eN` (km, RTN, SGP4 − verdad), `dvR, dvT, dvN` (km/s), `split`, `dt_bin`, `persR/T/N` (baseline de persistencia) |
| `tles_clean.parquet` | todas | TLEs limpios con residuo consecutivo `resR/T/N` (km) y `jump` (salto detectado) |
| `baselines.json` | todas | RMSE de SGP4 y persistencia por bloque y por Δt: **el número que hay que batir** |
| `seqA_L8_{train,val,test}.npz` | Transformer / LSTM | repr. A: `x` (M, 8, 12) últimos 8 TLEs, `mask`, `q` = (Δt/7, (Δt/7)²), `y` (km), `pair_idx` |
| `seqB_W7d_{...}.npz` | Transformer | repr. B: rejilla regular de 7 días cada 6 h, `x` (M, 28, 12), mismas claves |
| `normalization.json` | Transformer | nombres de las 12 features, media/desv. de x (ya aplicadas) y `y_std` para normalizar y |
| `llm_{train,val,test}.jsonl` | LLM | `prompt` (historia de 5 TLEs en texto) y `completion` (" R,T,N" en metros enteros) |
| `chronos_daily_series.parquet` | Chronos | serie diaria regular por objeto (forward-fill): `resR/T/N, n_revday, bstar` |

Features de cada token: `time_rel` (días respecto al ancla), `age` (antigüedad del TLE, solo B),
`gap_days`, `resR/T/N`, `drag` (= resT / gap²), `n_revday`, `ecc`, `bstar`, `ndot`, `cos(incl)`.
Todas son observables en t_i: no hay información del futuro.

Cargar en PyTorch:

```python
import numpy as np, json, torch
d = np.load("data/processed/seqA_L8_train.npz")
y_std = np.array(json.load(open("data/processed/normalization.json"))["y_std"])
x, mask, q = map(torch.from_numpy, (d["x"], d["mask"], d["q"]))
y = torch.from_numpy(d["y"] / y_std).float()       # entrenar en unidades normalizadas
# para evaluar: pred_km = pred * y_std ; error residual = y_km - pred_km
```

Para comparar modelos, evaluad siempre sobre `split == "test"` y unid por `pair_idx`.
