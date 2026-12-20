"""Arquitecturas 2, 3 y 4 para el error de SGP4 (la 1 está en train_transformer.py).

  --L 8             arq. 2: encoder con escala propia de cada satélite (entrada y salida)
  --L 40            arq. 3: + historia larga (~40 días: más de una rotación solar de 27 días)
  --L 40 --cross    arq. 4: + atención cruzada hacia los otros satélites

Escala: mediana de |resT|/gap^2 en los últimos 20 TLEs, todos con época <= ancla (sin información del
futuro). La red predice y / escala; los factores constantes se calibran solo con train.
Las métricas impresas y guardadas son solo de val. Las predicciones de test se guardan sin evaluarlas:
se comparan todas a la vez, al final, con evaluate.py.
"""
import math
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

H_SCALE, K_NB = 20, 8


def build(data, L, device, cross=True, decay=0.0, sw=None, trainval=False, only=0):
    tl = pd.read_parquet(Path(data) / "tles_clean.parquet").sort_values(["norad", "k"]).reset_index(drop=True)
    pairs = pd.read_parquet(Path(data) / "pairs.parquet")
    if only:  # un solo objeto
        tl = tl[tl["norad"] == only].reset_index(drop=True)
        pairs = pairs[pairs["norad"] == only].reset_index(drop=True)
        print(f"solo el objeto {only}: {len(tl)} TLE, {len(pairs)} pares", flush=True)
    code, sats = pd.factorize(tl["norad"])
    jd, k = tl["jd"].values, tl["k"].values
    gap = np.maximum(tl["gap_days"].values, 0.25)
    raw = np.stack([tl["resR"].values, tl["resT"].values / gap ** 2, tl["resN"].values], 1)
    good = (k > 0) & ~tl["jump"].values
    n = len(tl)

    # escala local por TLE (R, T/gap^2, N), solo con el pasado
    S = np.full((n, 3), np.nan)
    for r in range(n):
        a = np.arange(max(r - k[r], r - H_SCALE + 1), r + 1)
        a = a[good[a]]
        if len(a) >= 3:
            S[r] = np.median(np.abs(raw[a]), 0)
    valid = ~np.isnan(S[:, 0])
    S = np.where(valid[:, None], np.maximum(S, 1e-4), 1.0)

    row_of = {key: r for r, key in enumerate(zip(tl["norad"], k))}
    anchor = np.array([row_of[key] for key in zip(pairs["norad"], pairs["i"])])
    y = pairs[["eR", "eT", "eN"]].values
    dt = pairs["dt_days"].values
    split = pairs["split"].values
    train_end = pairs.loc[split == "train", "jd_j"].max()
    trp = (split == "train") & valid[anchor]
    if decay > 0:  # objetos que caen: subida del movimiento medio en train > decay rev/día
        t = tl[tl["jd"] <= train_end].groupby("norad")["n_revday"]
        fall = set((t.last() - t.first())[lambda x: x > decay].index)
        trp &= ~pairs["norad"].isin(fall).values
        print(f"excluidos del entrenamiento (caen > {decay} rev/día): {len(fall)} objetos", sorted(fall)[:12], flush=True)
    trr = (jd <= train_end) & valid
    if trainval:  # reentrenamiento final: train + val (normalización: solo train)
        trp |= (split == "val") & valid[anchor]
        print(f"entrenamiento con train + val: {trp.sum()} pares", flush=True)

    # factor constante (train): la salida de la red queda de orden 1
    c = np.sqrt(np.median((y[trp] / S[anchor[trp]]) ** 2, 0)) * 1.5
    Y_S = S * c

    std = lambda v: (v - v[trr].mean()) / (v[trr].std() + 1e-9)
    static = np.stack([std(tl["n_revday"].values), std(tl["ecc"].values), std(np.cos(np.radians(tl["incl_deg"].values))),
                       std(np.log(S[:, 1])), std(np.log(np.abs(tl["bstar"].values) + 1e-7))], 1)

    tok_sw = np.zeros((n, 0))
    if sw:
        w = pd.read_csv(sw, usecols=["DATE", "F10.7_OBS", "AP_AVG"])
        day0 = pd.Timestamp("2000-01-01")
        w["d"] = (pd.to_datetime(w["DATE"]) - day0).dt.days
        w = w.set_index("d").sort_index()
        f107, ap = w["F10.7_OBS"], np.log1p(w["AP_AVG"])
        day = np.floor(jd - 2451544.5).astype(int)  # día UTC de cada TLE (días desde 2000-01-01)
        win = lambda s_, a0, a1: np.array([s_.loc[x - a1:x - a0].mean() for x in day])  # días x-a1 .. x-a0
        tok_sw = np.stack([f107.reindex(day - 1).values, ap.reindex(day - 1).values], 1)
        sol = np.stack([win(f107, 1, 7), win(f107, 21, 27), win(f107, 1, 81), win(ap, 1, 7), win(ap, 21, 27), win(ap, 1, 27)], 1)
        assert np.isfinite(tok_sw).all() and np.isfinite(sol).all()
        z = lambda v: (v - v[trr].mean(0)) / (v[trr].std(0) + 1e-9)
        tok_sw, static = z(tok_sw), np.concatenate([static, z(sol)], 1)
        print("actividad solar: 2 variables por TLE y 6 en la consulta (solo días anteriores)", flush=True)

    # tokens temporales del propio satélite
    rows = np.arange(n)[:, None] + np.arange(-L + 1, 1)[None]
    mask = rows >= (np.arange(n) - k)[:, None]
    rr = np.where(mask, rows, 0)
    bs = tl["bstar"].values
    X = np.concatenate([
        ((jd[rr] - jd[:, None]) / L)[..., None],
        np.minimum(tl["gap_days"].values[rr], 5)[..., None],
        np.clip(raw[rr] / S[:, None], -8, 8),
        np.clip(bs[rr] / (np.abs(bs)[:, None] + 1e-7) - 1, -3, 3)[..., None],
        tl["jump"].values[rr].astype(float)[..., None], tok_sw[rr]], -1)
    X[~mask] = 0

    # tokens de los demás satélites: sus últimos K_NB TLEs con época <= ancla, en su propia escala
    M = len(sats) if cross else 1  # sin --cross no hace falta (y con 270 objetos no cabría en memoria)
    NB, NM = np.zeros((n, M, 3 * K_NB + 2), np.float32), np.zeros((n, M), bool)
    for m in range(M if cross else 0):
        ids = np.flatnonzero(code == m)
        last = np.searchsorted(jd[ids], jd, side="right") - 1
        ok = (last >= K_NB) & (code != m)
        ok[ok] &= valid[ids[last[ok]]]
        a = np.flatnonzero(ok)
        w = ids[last[a][:, None] + np.arange(-K_NB + 1, 1)[None]]
        s = S[ids[last[a]], 1]
        NB[a, m] = np.concatenate([np.clip(raw[w, 1] / s[:, None], -8, 8), (jd[w] - jd[a][:, None]) / 8,
                                   tl["jump"].values[w], (static[ids[last[a]], 0] - static[a, 0])[:, None],
                                   static[ids[last[a]], 3][:, None]], 1)
        NM[a, m] = (jd[a] - jd[ids[last[a]]]) < 5
    f = lambda v: torch.tensor(np.asarray(v), dtype=torch.float32, device=device)
    b = lambda v: torch.tensor(v, device=device)
    tok = {"x": f(X), "mask": b(mask), "static": f(static), "S": f(Y_S), "nb": f(NB), "nm": b(NM)}
    P = {}
    for s in ("train", "val", "test"):
        idx = np.flatnonzero(trp if s == "train" else split == s)
        if s != "train":
            assert valid[anchor[idx]].all()
        q = dt[idx] / 7
        P[s] = {"a": b(anchor[idx]), "q": f(np.stack([q, q ** 2], 1)), "y": f(y[idx]), "pair_idx": idx,
                "norad": pairs["norad"].values[idx], "jd": f(pairs["jd_j"].values[idx])}
    return tok, P


class ScaledTransformer(nn.Module):
    def __init__(self, nf, ns, nn_f, L, d=64, heads=4, layers=3, drop=0.2, cross=False, direct=False, nll=False):
        super().__init__()
        self.nll = nll  # True: 3 salidas más, log σ² (incertidumbre) para la pérdida gaussiana
        self.direct = direct  # True: la cabeza da directamente el error (3 números), sin a + b·h + c·h²
        self.inp = nn.Linear(nf, d)
        self.pos = nn.Parameter(torch.randn(1, L, d) * 0.02)
        self.query = nn.Sequential(nn.Linear(2 + ns, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.cross = cross
        if cross:
            self.nb_inp = nn.Sequential(nn.Linear(nn_f, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
            self.none = nn.Parameter(torch.zeros(1, 1, d))  # siempre visible: permite ignorar a los demás
            self.att = nn.MultiheadAttention(d, heads, drop, batch_first=True)
            self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, (3 if direct else 9) + (3 if nll else 0)))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, t, a, q):
        mask = t["mask"][a]
        h = torch.cat([self.query(torch.cat([q, t["static"][a]], 1))[:, None], self.inp(t["x"][a]) + self.pos], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
        h = self.enc(h, src_key_padding_mask=pad)[:, 0]
        if self.cross:
            kv = torch.cat([self.none.expand(len(a), -1, -1), self.nb_inp(t["nb"][a])], 1)
            nm = t["nm"][a]
            pad = torch.cat([torch.zeros_like(nm[:, :1]), ~nm], 1)
            h = h + self.att(h[:, None], kv, kv, key_padding_mask=pad, need_weights=False)[0][:, 0]
            h = h + self.ff(h)
        o = self.head(h)
        if self.nll:
            self.logvar, o = o[:, -3:].clamp(-12, 12), o[:, :-3]
        if self.direct:
            return o
        c = o.reshape(-1, 3, 3)
        return (c * torch.cat([torch.ones_like(q[:, :1]), q], 1)[:, None]).sum(-1)


class SimpleNet(nn.Module):
    """Alternativas más simples al Transformer, con la misma entrada y la misma salida.
    lstm: un LSTM lee los L TLEs en orden y se queda con su último estado.
    mlp: los L TLEs aplanados en un solo vector, y capas densas."""
    def __init__(self, nf, ns, L, kind="lstm", d=64, layers=1, drop=0.2):
        super().__init__()
        self.kind = kind
        self.query = nn.Sequential(nn.Linear(2 + ns, d), nn.GELU(), nn.Linear(d, d))
        if kind == "lstm":
            self.inp = nn.Linear(nf, d)
            self.rnn = nn.LSTM(d, d, layers, batch_first=True, dropout=drop if layers > 1 else 0.0)
        else:
            self.mlp = nn.Sequential(nn.Linear(L * nf, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 9))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, t, a, q):
        x, m = t["x"][a], t["mask"][a]
        if self.kind == "lstm":  # el relleno va al principio y el último TLE siempre es válido
            h = self.rnn(self.inp(x) * m[..., None])[0][:, -1]
        else:
            h = self.mlp(x.flatten(1))
        h = h + self.query(torch.cat([q, t["static"][a]], 1))
        c = self.head(h).view(-1, 3, 3)
        return (c * torch.cat([torch.ones_like(q[:, :1]), q], 1)[:, None]).sum(-1)


@torch.no_grad()
def predict(model, tok, p, bs=4096):
    model.eval()
    return torch.cat([model(tok, p["a"][i:i + bs], p["q"][i:i + bs]) * tok["S"][p["a"][i:i + bs]]
                      for i in range(0, len(p["a"]), bs)]).cpu().numpy()


def rmse3d(e):
    return float(np.sqrt((np.asarray(e, np.float64) ** 2).sum(1).mean()))


def sat_ratio(y, pred, norad):
    """Media por satélite de RMSE_modelo / RMSE_SGP4: todos los satélites pesan igual."""
    return float(np.mean([rmse3d((y - pred)[norad == n]) / rmse3d(y[norad == n]) for n in np.unique(norad)]))


def train_one(seed, tok, P, a, device):
    torch.manual_seed(seed)
    if a.arch == "transformer":
        model = ScaledTransformer(tok["x"].shape[-1], tok["static"].shape[-1], tok["nb"].shape[-1], a.L,
                                  a.d, 4, a.layers, a.drop, a.cross, a.direct, a.loss == "nll").to(device)
    else:
        model = SimpleNet(tok["x"].shape[-1], tok["static"].shape[-1], a.L, a.arch, a.d, a.layers, a.drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    tr, va = P["train"], P["val"]
    n = len(tr["a"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * -(-n // a.bs), pct_start=0.1)
    w = tok["S"][tr["a"]][:, 1] ** a.alpha  # alpha > 0: pesan más los satélites con más error
    if a.halflife > 0:  # más peso a los ejemplos recientes: se divide por 2 cada `halflife` días
        w = w * 0.5 ** ((tr["jd"].max() - tr["jd"]) / a.halflife)
    w = (w / w.mean())[:, None]
    yv = va["y"].cpu().numpy()
    best, state, bad, hist = 1e9, None, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        perm, tot = torch.randperm(n, device=device), 0.0
        for i in range(0, n, a.bs):
            b = perm[i:i + a.bs]
            r = tr["a"][b]
            pr, yt = model(tok, r, tr["q"][b]), tr["y"][b] / tok["S"][r]
            if a.loss == "mse":
                l = nn.functional.mse_loss(pr, yt, reduction="none")
            elif a.loss == "l1":
                l = nn.functional.l1_loss(pr, yt, reduction="none")
            elif a.loss == "logcosh":  # log(cosh(d)), forma estable
                d_ = (pr - yt).abs()
                l = d_ + nn.functional.softplus(-2 * d_) - math.log(2)
            elif a.loss == "nll":  # log-verosimilitud negativa gaussiana: el modelo da también σ²
                l = 0.5 * (model.logvar + (pr - yt) ** 2 * torch.exp(-model.logvar))
            else:
                l = nn.functional.smooth_l1_loss(pr, yt, beta=a.beta, reduction="none")
            loss = (l * w[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        pv = predict(model, tok, va)
        v = rmse3d(yv - pv)
        hist.append({"epoch": ep, "train_loss": tot / n, "val_rmse3d": v, "val_ratio": sat_ratio(yv, pv, va["norad"])})
        if v < best:
            best, bad, state = v, 0, {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
        if a.stop_at and ep == a.stop_at:  # número de épocas fijado de antemano
            state = {k: x.detach().cpu().clone() for k, x in model.state_dict().items()}
            break
        if bad >= a.patience and not a.stop_at:
            break
    b = hist[-1] if a.stop_at else min(hist, key=lambda h: h["val_rmse3d"])
    print(f"  seed {seed}: ep {b['epoch']}/{len(hist)}  val {b['val_rmse3d']:.2f} km  ratio/sat {b['val_ratio']:.3f}", flush=True)
    model.load_state_dict(state)
    return model, hist


def run(a, tok, P, device, out):
    out.mkdir(parents=True, exist_ok=True)
    t0, models, hist = time.time(), [], {}
    for s in range(a.seeds):
        m, hist[s] = train_one(s, tok, P, a, device)
        models.append(m)
        torch.save({"state_dict": m.state_dict(), "args": vars(a)}, out / f"model_seed{s}.pt")
    for sp in ("val", "test"):
        p = P[sp]
        preds = np.stack([predict(m, tok, p) for m in models])
        np.savez_compressed(out / f"pred_{sp}.npz", pair_idx=p["pair_idx"], pred=preds.mean(0), per_seed=preds)
        if sp == "val":
            y = p["y"].cpu().numpy()
            val = {"rmse3d": rmse3d(y - preds.mean(0)), "ratio": sat_ratio(y, preds.mean(0), p["norad"]),
                   "per_seed": [rmse3d(y - q) for q in preds]}
    val |= {"params": sum(x.numel() for x in models[0].parameters()), "seconds": time.time() - t0}
    (out / "metrics.json").write_text(json.dumps({"args": vars(a), "val": val, "history": hist}, indent=1))
    print(f"  => val {val['rmse3d']:.2f} km, ratio/sat {val['ratio']:.3f}, {val['params']} params, {val['seconds']:.0f} s", flush=True)
    return val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="results/arch2")
    p.add_argument("--L", type=int, default=8)
    p.add_argument("--cross", action="store_true")
    p.add_argument("--alphas", type=float, nargs="+", default=[0, 1], help="se elige el mejor en val")
    p.add_argument("--drops", type=float, nargs="+", default=[0.2])
    p.add_argument("--lrs", type=float, nargs="+", default=None)
    p.add_argument("--ds", type=int, nargs="+", default=None)
    p.add_argument("--exclude-decay", type=float, default=0.0)
    p.add_argument("--only", type=int, default=0, help="NORAD de un único objeto")
    p.add_argument("--halflife", type=float, default=0.0, help="días; 0 = todos los ejemplos pesan igual")
    p.add_argument("--trainval", action="store_true", help="entrena con train + val")
    p.add_argument("--stop-at", type=int, default=0, help="se queda con el modelo de esta época, sin parada temprana")
    p.add_argument("--sw", default=None, help="SW-All.csv de CelesTrak: añade la actividad solar")
    p.add_argument("--search-seeds", type=int, default=3)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--loss", default="huber", choices=["huber", "mse", "l1", "logcosh", "nll"], help="pérdida de entrenamiento")
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--direct", action="store_true", help="Transformer: salida directa de 3 números")
    p.add_argument("--arch", default="transformer", choices=["transformer", "lstm", "mlp"])
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| args:", vars(a), flush=True)
    tok, P = build(a.data, a.L, device, a.cross, a.exclude_decay, a.sw, a.trainval, a.only)
    yv = P["val"]["y"].cpu().numpy()
    print(f"val SGP4: {rmse3d(yv):.2f} km; pares:", {k: len(v["a"]) for k, v in P.items()}, flush=True)
    out, res = Path(a.out), {}
    final = a.seeds
    lrs, ds = a.lrs or [a.lr], a.ds or [a.d]
    grid = [(al, dr, lr, d) for al in a.alphas for dr in a.drops for lr in lrs for d in ds]
    for al, dr, lr, d in (grid if len(grid) > 1 else []):
        a.alpha, a.drop, a.lr, a.d, a.seeds = al, dr, lr, d, a.search_seeds
        print(f"alpha {al} drop {dr} lr {lr:g} d {d}", flush=True)
        res[al, dr, lr, d] = run(a, tok, P, device, out / f"search_a{al:g}_d{dr:g}_lr{lr:g}_d{d}")["rmse3d"]
    a.alpha, a.drop, a.lr, a.d = min(res, key=res.get) if res else grid[0]
    print("Elegida (val):", a.alpha, a.drop, a.lr, a.d, flush=True)
    if res and a.search_seeds == final:  # mismo entrenamiento: no repetirlo
        import shutil
        shutil.copytree(out / f"search_a{a.alpha:g}_d{a.drop:g}_lr{a.lr:g}_d{a.d}", out / "final")
    else:
        a.seeds = final
        run(a, tok, P, device, out / "final")


if __name__ == "__main__":
    main()
