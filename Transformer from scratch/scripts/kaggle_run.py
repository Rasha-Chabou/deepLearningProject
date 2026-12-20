"""Entrena el Transformer en una GPU de Kaggle: crea un notebook PRIVADO, lo lanza, espera y baja los resultados.

    .venv/bin/python deepLearningProject/scripts/kaggle_run.py            # lanza, espera y descarga
    .venv/bin/python deepLearningProject/scripts/kaggle_run.py --no-push  # solo espera y descarga

Usa las credenciales de ~/.kaggle (nunca las imprime). Los datos se bajan del repo público de GitHub.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "mariavarelacaraballo/deepLearningProject"
SLUG = "sgp4-error-transformer"
BUILD, OUT = ROOT / "kaggle", ROOT / "results" / "kaggle"
KAGGLE = str(Path(sys.executable).parent / "kaggle")

FETCH = '''import io, tarfile, urllib.request, torch
url = "https://codeload.github.com/{repo}/tar.gz/{sha}"
with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(url).read())) as t:
    top = t.getnames()[0].split("/")[0]
    t.extractall("/tmp/repo", filter="data")
DATA = f"/tmp/repo/{{top}}/data/processed"
print(DATA)
assert torch.cuda.is_available(), "Sin GPU: revisa el acelerador del notebook"
print(torch.__version__, torch.cuda.get_device_name(0), torch.ones(2, device="cuda").sum().item())'''

SEARCH = '''import json, subprocess, sys
def run(*args):
    subprocess.run([sys.executable, "train_transformer.py", "--data", DATA, *map(str, args)], check=True)

# Elección de la configuración SOLO con val
val = {}
for rep in "AB":
    for beta in (1, 5):
        out = f"search/{rep}_beta{beta}"
        run("--rep", rep, "--beta", beta, "--seeds", 3, "--no-test", "--out", out)
        val[rep, beta] = json.load(open(f"{out}/metrics_{rep}.json"))["val"]["model"]
print("\\nRMSE 3D en val:", val)
best = min(val, key=val.get)
print("Elegida:", best)'''

FINAL = '''# Entrenamiento final con 5 semillas; el test se evalúa aquí, una sola vez
run("--rep", best[0], "--beta", best[1], "--seeds", 5, "--out", "final")'''


def cell(src, kind="code"):
    c = {"cell_type": kind, "metadata": {}, "source": src}
    return c | ({"outputs": [], "execution_count": None} if kind == "code" else {})


def kaggle(*args):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def username():
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api.config_values["username"]


def push(user):
    with urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/commits/main") as r:
        sha = json.load(r)["sha"]
    BUILD.mkdir(exist_ok=True)
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
          "cells": [cell("# Transformer para el error de SGP4 a 1-7 días", "markdown"),
                    cell(FETCH.format(repo=REPO, sha=sha)),
                    cell("%%writefile train_transformer.py\n" + (ROOT / "src/train_transformer.py").read_text()),
                    cell(SEARCH), cell(FINAL)]}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"c{i}"
    (BUILD / "transformer.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    (BUILD / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{SLUG}", "title": SLUG, "code_file": "transformer.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
        "kernel_sources": [], "model_sources": []}, indent=1))
    code, msg = kaggle("kernels", "push", "-p", str(BUILD))
    print(msg, flush=True)
    if code or "successfully pushed" not in msg:
        sys.exit("No se ha podido lanzar el notebook")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-push", action="store_true")
    p.add_argument("--max-min", type=float, default=120)
    a = p.parse_args()
    ref = f"{username()}/{SLUG}"
    if not a.no_push:
        push(ref.split("/")[0])
    t0, last = time.time(), ""
    while time.time() - t0 < a.max_min * 60:
        time.sleep(30)
        _, msg = kaggle("kernels", "status", ref)
        if msg != last:
            print(f"[{(time.time() - t0) / 60:.0f} min] {msg}", flush=True)
            last = msg
        if any(w in msg.replace(ref, "").lower() for w in ("complete", "error", "cancel")):
            break
    else:
        sys.exit("Sigue en marcha: vuelve a ejecutar con --no-push")
    OUT.mkdir(parents=True, exist_ok=True)
    print(kaggle("kernels", "output", ref, "-p", str(OUT))[1])


if __name__ == "__main__":
    main()
