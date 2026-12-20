"""Transformer desde cero para predecir el error de SGP4 (R, T, N en km) a 1-7 días.

    python src/train_transformer.py --data data/processed --out results/transformer

Entrada: los últimos TLEs (repr. A) o la rejilla regular (repr. B), más el horizonte q = (dt/7, (dt/7)^2).
Salida:  y = c0 + c1*(dt/7) + c2*(dt/7)^2 por componente: el error crece como ~dt^2, y así la red solo
         tiene que aprender los coeficientes. La última capa empieza en cero, o sea, en el baseline SGP4.
La época se elige con val. El test se evalúa una sola vez, al final.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


class ErrorTransformer(nn.Module):
    def __init__(self, n_feats, seq_len, d=64, heads=4, layers=3, drop=0.2):
        super().__init__()
        self.inp = nn.Linear(n_feats, d)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
        self.query = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 9))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, mask, q):
        # time_rel y age vienen en días sin normalizar: se llevan a semanas
        x = torch.cat([x[..., :2] / 7, x[..., 2:]], -1)
        h = torch.cat([self.query(q)[:, None], self.inp(x) + self.pos], 1)
        pad = torch.cat([torch.zeros_like(mask[:, :1]), ~mask], 1)
        c = self.head(self.enc(h, src_key_padding_mask=pad)[:, 0]).view(-1, 3, 3)
        basis = torch.cat([torch.ones_like(q[:, :1]), q], 1)
        return (c * basis[:, None]).sum(-1)


def load(data, rep, split, device):
    name = {"A": "seqA_L8", "B": "seqB_W7d"}[rep]
    d = np.load(Path(data) / f"{name}_{split}.npz")
    t = {k: torch.from_numpy(d[k]).to(device) for k in ("x", "mask", "q", "y")}
    return t, d["pair_idx"]


@torch.no_grad()
def predict(model, t, y_std, bs=4096):
    model.eval()
    out = [model(t["x"][i:i + bs], t["mask"][i:i + bs], t["q"][i:i + bs]) for i in range(0, len(t["x"]), bs)]
    return torch.cat(out) * y_std


def rmse3d(err):
    return float(np.sqrt((np.asarray(err, dtype=np.float64) ** 2).sum(1).mean()))


def train_one(seed, tr, va, y_std, a, device):
    torch.manual_seed(seed)
    model = ErrorTransformer(tr["x"].shape[-1], tr["x"].shape[1], a.d, a.heads, a.layers, a.drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    n = len(tr["x"])
    steps = a.epochs * -(-n // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    loss_fn = nn.SmoothL1Loss(beta=a.beta)  # colas muy pesadas: máx. |eT| ~2400 km en train
    y_va = va["y"].cpu().numpy()
    best, best_state, bad, hist = rmse3d(y_va), None, 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        perm, tot = torch.randperm(n, device=device), 0.0
        for i in range(0, n, a.bs):
            b = perm[i:i + a.bs]
            loss = loss_fn(model(tr["x"][b], tr["mask"][b], tr["q"][b]), tr["y"][b] / y_std)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        v = rmse3d(predict(model, va, y_std).cpu().numpy() - y_va)
        hist.append({"epoch": ep, "train_loss": tot / n, "val_rmse3d": v})
        mark = ""
        if v < best:
            best, bad, mark = v, 0, " *"
            best_state = {k: w.detach().cpu().clone() for k, w in model.state_dict().items()}
        else:
            bad += 1
        print(f"seed {seed} ep {ep:3d}  loss {tot / n:.4f}  val RMSE 3D {v:.2f} km{mark}", flush=True)
        if bad >= a.patience:
            break
    if best_state is None:
        print(f"seed {seed}: nunca mejora a SGP4 en val; se queda la última época")
    else:
        model.load_state_dict(best_state)
    return model, hist


def report(y, pred, dt, alt=None):
    err = y - pred
    r = {"n": len(y), "sgp4": rmse3d(y), "model": rmse3d(err),
         "model_RTN": np.sqrt((err.astype(np.float64) ** 2).mean(0)).tolist(), "by_dt": {}}
    b = np.round(dt).astype(int)
    for k in np.unique(b):
        r["by_dt"][int(k)] = {"sgp4": rmse3d(y[b == k]), "model": rmse3d(err[b == k])}
    if alt is not None:
        r["by_alt"] = {}
        for lo in range(400, 800, 100):
            m = (alt >= lo) & (alt < lo + 100)
            if m.any():
                r["by_alt"][f"{lo}-{lo + 100}"] = {"sgp4": rmse3d(y[m]), "model": rmse3d(err[m])}
    return r


def altitudes(data, pair_idx):
    """Altitud de cada par (None si no se puede leer parquet)."""
    try:
        import pandas as pd
        norad = pd.read_parquet(Path(data) / "pairs.parquet", columns=["norad"])["norad"].values[pair_idx]
        alt = pd.read_csv(Path(data) / "selected_objects.csv").set_index("norad")["alt_km"]
        return alt.loc[norad].values
    except ImportError:
        print("Sin pyarrow: se omite el desglose por altitud")
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="results/transformer")
    p.add_argument("--rep", choices=["A", "B"], default="A")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--drop", type=float, default=0.2)
    p.add_argument("--no-test", action="store_true", help="solo val (para pruebas y ajuste)")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    y_std = torch.tensor(json.loads((Path(a.data) / "normalization.json").read_text())["y_std"],
                         dtype=torch.float32, device=device)
    tr, _ = load(a.data, a.rep, "train", device)
    va, va_idx = load(a.data, a.rep, "val", device)

    t0, models, hist = time.time(), [], {}
    for s in range(a.seeds):
        m, hist[s] = train_one(s, tr, va, y_std, a, device)
        models.append(m)
        torch.save({"state_dict": m.state_dict(), "args": vars(a)}, out / f"model_{a.rep}_seed{s}.pt")
    print(f"Entrenamiento: {time.time() - t0:.0f} s, {sum(w.numel() for w in models[0].parameters())} parámetros")

    res = {"args": vars(a), "history": hist}
    for split in ["val"] + ([] if a.no_test else ["test"]):
        t, idx = (va, va_idx) if split == "val" else load(a.data, a.rep, "test", device)
        y, dt = t["y"].cpu().numpy(), t["q"][:, 0].cpu().numpy() * 7
        preds = np.stack([predict(m, t, y_std).cpu().numpy() for m in models])
        r = report(y, preds.mean(0), dt, altitudes(a.data, idx))
        r["per_seed"] = [rmse3d(y - q) for q in preds]
        res[split] = r
        np.savez_compressed(out / f"pred_{a.rep}_{split}.npz", pair_idx=idx, pred=preds.mean(0), y=y)
        print(f"\n{split}: SGP4 {r['sgp4']:.2f} km -> Transformer (media de {a.seeds} semillas) {r['model']:.2f} km"
              f"  | por semilla: {np.mean(r['per_seed']):.2f} ± {np.std(r['per_seed']):.2f}")
        for title, key in (("dt (días)", "by_dt"), ("altitud (km)", "by_alt")):
            for k, v in r.get(key, {}).items():
                print(f"  {title} {k}: {v['sgp4']:.2f} -> {v['model']:.2f}")
    (out / f"metrics_{a.rep}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
