"""Preprocesado completo: de los TLEs de SpaceTrack-TimeSeries a datos listos para los modelos.

    python src/preprocess.py

Pasos
  1. Selección de 20 objetos: cuerpos de cohete casi circulares sin saltos en el movimiento medio
     (sin maniobras), con TLEs todo el año, repartidos en altitud de 400 a 800 km + HST y ENVISAT.
  2. Limpieza: épocas casi repetidas (< 1 h) fuera; TLEs que SGP4 no propaga fuera.
  3. Residuo consecutivo de cada TLE k: propagar TLE_{k-1} hasta t_k y restar TLE_k @ t_k (RTN, km).
     Es un error ya OBSERVABLE en t_k: sirve como entrada. Saltos anómalos -> marcados.
  4. Pares (i, j) con 1 <= t_j - t_i <= 7 días, sin saltos entre medias:
         e_ij = r_SGP4(TLE_i -> t_j) - r_SGP4(TLE_j @ t_j)   en RTN del estado verdad (km)
     (convención: SGP4 - verdad; la corrección es r_corr = r_SGP4 - ê)
  5. Split cronológico 70/15/15 con hueco de 7 días; un par cuenta solo si sus dos TLEs caen
     dentro del bloque. Baselines: SGP4 (ê = 0) y persistencia.
  6. Formatos: Transformer A (últimos L TLEs) y B (rejilla regular), LLM (JSONL), Chronos (series diarias).

Salida en data/processed/ (ver README).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sgp4.api import WGS72, Satrec

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

N_SATS = 20
DT_MIN, DT_MAX = 1.0, 7.0
SPLIT, GAP = (0.70, 0.15, 0.15), 7.0
L_A = 8                  # repr. A: nº de TLEs de historia
W_B, STEP_B = 7.0, 6.0   # repr. B: ventana (días) y paso de la rejilla (horas)
LLM_HIST = 5             # TLEs de historia en el prompt del LLM
LLM_TRAIN_MAX = 30000
JD1950 = 2433281.5
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- 1. selección
def select_objects(c, d):
    rows = []
    for k, g in d.groupby("Satellite_Number"):
        g = g.sort_values("Timestamp")
        n = g["Mean_Motion"].values * 1440 / (2 * np.pi)
        dn = np.diff(n)
        mad = np.median(np.abs(dn - np.median(dn))) + 1e-12
        t = pd.to_datetime(g["Timestamp"])
        rows.append((k, np.max(np.abs(dn - np.median(dn))) / mad,
                     t.diff().max().total_seconds() / 86400))
    s = pd.DataFrame(rows, columns=["norad", "jumpscore", "maxgap_d"]).set_index("norad")
    c = c.join(s)
    c["alt_km"] = (c["perigee_km"] + c["apogee_km"]) / 2
    fixed = [20580, 27386]  # HST (sin propulsión), ENVISAT (inactivo)
    ok = c[(c["n_tles"] >= 320) & (c["maxgap_d"] <= 4) & (c["apogee_km"] - c["perigee_km"] <= 150)
           & (c["jumpscore"] < 60) & c["name"].str.contains("R/B")]
    ok = ok.assign(bin=pd.cut(ok["alt_km"], np.linspace(400, 800, N_SATS - len(fixed) + 1)))
    pick = ok.sort_values("jumpscore").groupby("bin", observed=True).head(1)
    rest = ok.drop(pick.index).sort_values("jumpscore")
    pick = pd.concat([pick, rest.head(N_SATS - len(fixed) - len(pick))])
    sel = pd.concat([c.loc[fixed], pick.drop(columns="bin")]).sort_values("alt_km")
    return sel[["name", "alt_km", "perigee_km", "apogee_km", "n_tles", "jumpscore"]]


# ---------------------------------------------------------------- utilidades SGP4
def make_sat(r):
    jd = pd.Timestamp(r.Timestamp).to_julian_date()
    s = Satrec()
    s.sgp4init(WGS72, "i", int(r.Satellite_Number), jd - JD1950, r.BSTAR_Drag_Term,
               r.First_Derivative_of_Mean_Motion, r.Second_Derivative_of_Mean_Motion,
               r.Eccentricity, r.Argument_of_Perigee, r.Inclination, r.Mean_Anomaly,
               r.Mean_Motion, r.Right_Ascension_of_Node)
    return s, jd


def prop(sat, jd):
    jd = np.atleast_1d(np.asarray(jd, float))
    w = np.floor(jd)
    return sat.sgp4_array(w, jd - w)


def rtn(vec, r, v):
    R = r / np.linalg.norm(r, axis=-1, keepdims=True)
    h = np.cross(r, v)
    N = h / np.linalg.norm(h, axis=-1, keepdims=True)
    T = np.cross(N, R)
    return np.stack([(vec * R).sum(-1), (vec * T).sum(-1), (vec * N).sum(-1)], -1)


# ---------------------------------------------------------------- 2-4. limpieza, residuos, pares
def process_object(g):
    g = g.sort_values("Timestamp").reset_index(drop=True)
    sats, jd = zip(*(make_sat(r) for r in g.itertuples()))
    jd = np.array(jd)
    keep = np.r_[True, np.diff(jd) > 1 / 24]            # épocas casi repetidas fuera
    g, jd = g[keep].reset_index(drop=True), jd[keep]
    sats = [s for s, k in zip(sats, keep) if k]
    K = len(g)
    r0, v0, ok = np.zeros((K, 3)), np.zeros((K, 3)), np.ones(K, bool)
    for k in range(K):
        e, r, v = prop(sats[k], jd[k])
        ok[k], r0[k], v0[k] = e[0] == 0, r[0], v[0]
    res, gap = np.zeros((K, 3)), np.zeros(K)
    for k in range(1, K):
        e, r, _ = prop(sats[k - 1], jd[k])
        if e[0] == 0:
            res[k] = rtn(r[0] - r0[k], r0[k], v0[k])
        gap[k] = jd[k] - jd[k - 1]
    score = np.linalg.norm(res, axis=1) / np.maximum(gap, 0.25) ** 2
    med = np.median(score[1:])
    mad = np.median(np.abs(score[1:] - med)) + 1e-9
    jump = (score > med + 20 * 1.4826 * mad) | ~ok
    jump[0] = False
    jc = np.cumsum(jump)

    tl = pd.DataFrame({
        "norad": g["Satellite_Number"].values, "k": np.arange(K), "jd": jd,
        "epoch": pd.to_datetime(g["Timestamp"]).values,
        "n_revday": g["Mean_Motion"].values * 1440 / (2 * np.pi),
        "ecc": g["Eccentricity"].values, "incl_deg": np.degrees(g["Inclination"].values),
        "bstar": g["BSTAR_Drag_Term"].values, "ndot": g["First_Derivative_of_Mean_Motion"].values,
        "gap_days": gap, "resR": res[:, 0], "resT": res[:, 1], "resN": res[:, 2], "jump": jump})

    rows = []
    for i in range(K):
        if not ok[i]:
            continue
        js = np.arange(np.searchsorted(jd, jd[i] + DT_MIN),
                       np.searchsorted(jd, jd[i] + DT_MAX, side="right"))
        js = js[(jc[js] == jc[i]) & ok[js]]
        if not len(js):
            continue
        e, r, v = prop(sats[i], jd[js])
        m = e == 0
        js, r, v = js[m], r[m], v[m]
        er, ev = rtn(r - r0[js], r0[js], v0[js]), rtn(v - v0[js], r0[js], v0[js])
        for q, j in enumerate(js):
            rows.append((g["Satellite_Number"].iloc[0], i, j, jd[i], jd[j], jd[j] - jd[i],
                         *er[q], *ev[q]))
    pairs = pd.DataFrame(rows, columns=["norad", "i", "j", "jd_i", "jd_j", "dt_days",
                                        "eR", "eT", "eN", "dvR", "dvT", "dvN"])
    return tl, pairs


# ---------------------------------------------------------------- 5. split y baselines
def split(pairs, jd_all):
    t0, t1 = jd_all.min(), jd_all.max()
    b1, b2 = t0 + SPLIT[0] * (t1 - t0), t0 + (SPLIT[0] + SPLIT[1]) * (t1 - t0)
    blocks = {"train": (t0, b1), "val": (b1 + GAP, b2), "test": (b2 + GAP, t1)}
    pairs["split"] = "none"
    for name, (a, b) in blocks.items():
        pairs.loc[(pairs["jd_i"] >= a) & (pairs["jd_j"] <= b), "split"] = name
    return blocks


def persistence(pairs):
    """Último error ya observado (t_j' <= t_i) del mismo objeto con el mismo horizonte redondeado."""
    pairs["dt_bin"] = pairs["dt_days"].round().astype(int)
    pred = np.zeros((len(pairs), 3))
    for _, g in pairs.groupby(["norad", "dt_bin"]):
        g2 = g.sort_values("jd_j")
        pos = np.searchsorted(g2["jd_j"].values, g["jd_i"].values, side="right") - 1
        has = pos >= 0
        pred[g.index[has]] = g2[["eR", "eT", "eN"]].values[pos[has]]
    pairs[["persR", "persT", "persN"]] = pred


def rmse_report(p):
    out = {}
    for s in ("train", "val", "test"):
        q = p[p["split"] == s]
        y = q[["eR", "eT", "eN"]].values
        yp = y - q[["persR", "persT", "persN"]].values
        f = lambda e: {"R": float(np.sqrt((e[:, 0] ** 2).mean())), "T": float(np.sqrt((e[:, 1] ** 2).mean())),
                       "N": float(np.sqrt((e[:, 2] ** 2).mean())),
                       "3d": float(np.sqrt((np.linalg.norm(e, axis=1) ** 2).mean()))}
        out[s] = {"n": int(len(q)), "sgp4_zero": f(y), "persistence": f(yp),
                  "sgp4_3d_by_dt": {int(b): float(np.sqrt((np.linalg.norm(g[["eR", "eT", "eN"]].values, axis=1) ** 2).mean()))
                                    for b, g in q.groupby("dt_bin")}}
    return out


# ---------------------------------------------------------------- 6. formatos para los modelos
FEATS = ["time_rel", "age", "gap_days", "resR", "resT", "resN", "drag", "n_revday", "ecc",
         "bstar", "ndot", "cosi"]


def token_table(tl):
    t = tl.copy()
    t["drag"] = t["resT"] / np.maximum(t["gap_days"], 0.25) ** 2
    t["cosi"] = np.cos(np.radians(t["incl_deg"]))
    t["bstar"] = t["bstar"] * 1e4
    t["ndot"] = t["ndot"] * 1e10
    return t


def build_sequences(tl, pairs, blocks):
    t = token_table(tl)
    base = t[FEATS[2:]].values.astype(np.float32)
    jd, code = t["jd"].values, pd.factorize(t["norad"])[0]
    train_rows = t["jd"].values <= blocks["train"][1]
    mu = np.r_[0, 0, base[train_rows].mean(0)].astype(np.float32)
    sd = np.r_[1, 1, base[train_rows].std(0) + 1e-8].astype(np.float32)
    row_of = {(n, k): r for r, (n, k) in enumerate(zip(t["norad"], t["k"]))}
    ri = np.array([row_of[(n, i)] for n, i in zip(pairs["norad"], pairs["i"])])
    ytr = pairs.loc[pairs["split"] == "train", ["eR", "eT", "eN"]].values
    norm = {"feats": FEATS, "x_mean": mu.tolist(), "x_std": sd.tolist(),
            "y_mean": [0.0, 0.0, 0.0], "y_std": ytr.std(0).tolist(),
            "note": "x ya normalizado en los .npz; y en km SIN normalizar (dividir por y_std para entrenar)"}

    def finish(rows, tref, tgrid=None):
        mask = rows >= 0
        r = np.where(mask, rows, 0)
        x = np.zeros(rows.shape + (len(FEATS),), np.float32)
        x[..., 2:] = base[r]
        if tgrid is None:
            x[..., 0] = jd[r] - tref[:, None]
        else:
            x[..., 0] = tgrid - tref[:, None]
            x[..., 1] = tgrid - jd[r]
        x = (x - mu) / sd
        x[~mask] = 0
        return x, mask

    gkey = code * 1e4 + (jd - jd.min())
    for s in ("train", "val", "test"):
        idx = np.flatnonzero(pairs["split"].values == s)
        p, rr = pairs.iloc[idx], ri[idx]
        q = np.stack([p["dt_days"].values / 7, (p["dt_days"].values / 7) ** 2], 1).astype(np.float32)
        y = p[["eR", "eT", "eN"]].values.astype(np.float32)
        # A: últimos L_A TLEs hasta el ancla (incluido), relleno a la izquierda
        rows = rr[:, None] + np.arange(-L_A + 1, 1)[None]
        same = (rows >= 0) & (code[np.clip(rows, 0, None)] == code[rr][:, None])
        xa, ma = finish(np.where(same, rows, -1), p["jd_i"].values)
        np.savez_compressed(OUT / f"seqA_L{L_A}_{s}.npz", x=xa, mask=ma, q=q, y=y, pair_idx=idx)
        # B: rejilla regular de W_B días con paso STEP_B h; en cada punto el último TLE disponible
        nB = int(W_B * 24 / STEP_B)
        grid = p["jd_i"].values[:, None] - (np.arange(nB)[::-1] * STEP_B / 24)[None]
        rows = np.searchsorted(gkey, code[rr][:, None] * 1e4 + (grid - jd.min()), side="right") - 1
        okb = (rows >= 0) & (code[np.clip(rows, 0, None)] == code[rr][:, None])
        xb, mb = finish(np.where(okb, rows, -1), p["jd_i"].values, grid)
        np.savez_compressed(OUT / f"seqB_W{W_B:g}d_{s}.npz", x=xb, mask=mb, q=q, y=y, pair_idx=idx)
        print(f"  {s}: A {xa.shape}, B {xb.shape}")
    (OUT / "normalization.json").write_text(json.dumps(norm, indent=1))


def build_llm(tl, pairs, sel):
    """Un ejemplo por par: prompt (historia en texto) -> completion (error R,T,N en metros enteros)."""
    t = tl.set_index(["norad", "k"])
    names = sel["name"].to_dict()
    alt = sel["alt_km"].round().astype(int).to_dict()

    def prompt(p):
        hist = []
        for k in range(int(p.i) - LLM_HIST + 1, int(p.i) + 1):
            if (p.norad, k) not in t.index:
                continue
            r = t.loc[(p.norad, k)]
            h = round((r.jd - p.jd_i) * 24)
            hist.append(f"{h:+d}h: {round(r.resR*1e3)},{round(r.resT*1e3)},{round(r.resN*1e3)}")
        a = t.loc[(p.norad, int(p.i))]
        return (f"Object {int(p.norad)} ({names.get(p.norad, '')}), altitude {alt.get(p.norad, 0)} km, "
                f"B*={a.bstar:.2e}, {a.n_revday:.4f} rev/day. "
                f"Recent SGP4 residuals R,T,N in m (time relative to anchor TLE): " + " | ".join(hist) +
                f". Horizon: {p.dt_days:.2f} days. Predicted SGP4 error R,T,N in m:")

    for s in ("train", "val", "test"):
        q = pairs[pairs["split"] == s]
        if s == "train" and len(q) > LLM_TRAIN_MAX:
            q = q.sample(LLM_TRAIN_MAX, random_state=0)
        with open(OUT / f"llm_{s}.jsonl", "w") as f:
            for idx, p in q.iterrows():
                comp = f" {round(p.eR*1e3)},{round(p.eT*1e3)},{round(p.eN*1e3)}"
                f.write(json.dumps({"pair_idx": int(idx), "prompt": prompt(p), "completion": comp}) + "\n")
        print(f"  llm_{s}.jsonl: {len(q)} ejemplos")


def build_chronos(tl):
    """Series diarias regulares por objeto (forward-fill del último TLE): para modelos que solo
    aceptan muestreo regular. Qué serie se predice exactamente lo decide quien use Chronos."""
    out = []
    for n, g in tl.groupby("norad"):
        g = g.set_index(pd.to_datetime(g["epoch"]))[["resR", "resT", "resN", "n_revday", "bstar"]]
        d = g.resample("1D").last().ffill()
        d["norad"] = n
        out.append(d)
    pd.concat(out).rename_axis("date").reset_index().to_parquet(OUT / "chronos_daily_series.parquet")


def main():
    c = pd.read_csv(DATA / "candidates.csv", index_col=0)
    d = pd.read_parquet(DATA / "candidates_tles.parquet")
    sel = select_objects(c, d)
    sel.to_csv(OUT / "selected_objects.csv")
    print(f"{len(sel)} objetos:\n{sel[['name', 'alt_km']].to_string()}\n")

    T, P = [], []
    for n in sel.index:
        tl, pr = process_object(d[d["Satellite_Number"] == n])
        print(f"{n:6d} {sel.loc[n, 'name']:18s} {len(tl)} TLEs, {int(tl['jump'].sum())} saltos, {len(pr)} pares")
        T.append(tl); P.append(pr)
    tl = pd.concat(T, ignore_index=True)
    pairs = pd.concat(P, ignore_index=True)
    blocks = split(pairs, tl["jd"].values)
    persistence(pairs)
    tl.to_parquet(OUT / "tles_clean.parquet")
    pairs.to_parquet(OUT / "pairs.parquet")
    rep = rmse_report(pairs)
    rep["blocks"] = {k: [str(pd.Timestamp(a - 2440587.5, unit="D").date()),
                         str(pd.Timestamp(b - 2440587.5, unit="D").date())] for k, (a, b) in blocks.items()}
    (OUT / "baselines.json").write_text(json.dumps(rep, indent=1))
    print("\nBloques:", rep["blocks"])
    for s in ("train", "val", "test"):
        r = rep[s]
        print(f"{s:5s} n={r['n']:6d}  SGP4 RMSE R/T/N/3D = "
              + "/".join(f"{r['sgp4_zero'][c]:.3f}" for c in "RTN") + f"/{r['sgp4_zero']['3d']:.3f} km"
              + f"   persistencia 3D = {r['persistence']['3d']:.3f} km")
    print("SGP4 RMSE 3D por Δt (test):", {k: round(v, 2) for k, v in rep["test"]["sgp4_3d_by_dt"].items()})

    print("\nTransformer:"); build_sequences(tl, pairs, blocks)
    print("LLM:"); build_llm(tl, pairs, sel)
    build_chronos(tl); print("Chronos: chronos_daily_series.parquet")


if __name__ == "__main__":
    main()
