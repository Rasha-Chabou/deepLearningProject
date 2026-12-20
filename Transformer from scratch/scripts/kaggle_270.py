"""Notebook PRIVADO de Kaggle: prepara los 270 objetos, entrena UN modelo de la arq. 3 y lo evalúa."""
import json
import sys
import time
import urllib.request

import kaggle_run as kr

SLUG = sys.argv[1] if len(sys.argv) > 1 else "sgp4-arch3-270"
TRAINS = [t.split() for t in sys.argv[2].split("||")] if len(sys.argv) > 2 else [["--L", "40", "--alphas", "0", "--seeds", "1"]]
RUN = ("import subprocess, sys\nfrom pathlib import Path\nREPO = str(Path(DATA).parents[1])\n"
       "def run(*a): subprocess.run([sys.executable, *a], check=True)\n")
CMDS = ['run("prep_all.py", "--repo", REPO, "--out", "d270")\n'
        'import urllib.request; urllib.request.urlretrieve("https://celestrak.org/SpaceData/SW-All.csv", "SW-All.csv")']
CMDS += [f'run("train_archs.py", "--data", "d270", *{t!r}, "--out", "run{k}")' +
         ("" if "--only" in t else f'\nrun("eval_all.py", "--data", "d270", "--run", "run{k}/final", "--orig", DATA)')
         for k, t in enumerate(TRAINS)]
CMDS += ['import shutil; shutil.rmtree("d270")']


def main():
    ref = f"{kr.username()}/{SLUG}"
    with urllib.request.urlopen(f"https://api.github.com/repos/{kr.REPO}/commits/main") as r:
        sha = json.load(r)["sha"]
    cells = [kr.cell(kr.FETCH.format(repo=kr.REPO, sha=sha)), kr.cell("!pip install -q sgp4")]
    cells += [kr.cell(f"%%writefile {f}\n" + (kr.ROOT / "src" / f).read_text()) for f in ("prep_all.py", "train_archs.py", "eval_all.py")]
    cells += [kr.cell(RUN)] + [kr.cell(c) for c in CMDS]
    for i, c in enumerate(cells):
        c["id"] = f"c{i}"
    b = kr.BUILD / SLUG
    b.mkdir(parents=True, exist_ok=True)
    (b / "nb.ipynb").write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}, indent=1))
    (b / "kernel-metadata.json").write_text(json.dumps({
        "id": ref, "title": SLUG, "code_file": "nb.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    code, msg = kr.kaggle("kernels", "push", "-p", str(b))
    print(msg, flush=True)
    if code or "successfully pushed" not in msg:
        sys.exit("No se ha podido lanzar el notebook")
    t0 = time.time()
    while time.time() - t0 < 4 * 3600:
        time.sleep(30)
        _, st = kr.kaggle("kernels", "status", ref)
        st = st.replace(ref, "")
        if any(w in st for w in ("COMPLETE", "ERROR", "CANCEL")):
            break
    out = kr.ROOT / "results" / SLUG
    out.mkdir(parents=True, exist_ok=True)
    kr.kaggle("kernels", "output", ref, "-p", str(out))
    print(f"{(time.time() - t0) / 60:.1f} min:{st}")
    for log in out.glob("*.log"):
        for e in json.loads(log.read_text()):
            if e["stream_name"] == "stdout" or "Error" in e["data"]:
                print(e["data"], end="")


if __name__ == "__main__":
    main()
