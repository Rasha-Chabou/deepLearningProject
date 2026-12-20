"""Lanza train_archs.py en un notebook PRIVADO de Kaggle con GPU, espera y baja los resultados.

    .venv/bin/python deepLearningProject/scripts/kaggle_exp.py sgp4-arch2 "--L 8 --out arch2"

Cada argumento después del nombre es una ejecución de train_archs.py.
"""
import json
import sys
import time
import urllib.request

import kaggle_run as kr


def main():
    slug, runs = sys.argv[1], sys.argv[2:]
    user = kr.username()
    ref = f"{user}/{slug}"
    with urllib.request.urlopen(f"https://api.github.com/repos/{kr.REPO}/commits/main") as r:
        sha = json.load(r)["sha"]
    cells = [kr.cell(kr.FETCH.format(repo=kr.REPO, sha=sha)),
             kr.cell("%%writefile train_archs.py\n" + (kr.ROOT / "src/train_archs.py").read_text())]
    cells += [kr.cell("import subprocess, sys\nsubprocess.run([sys.executable, 'train_archs.py', '--data', DATA, "
                      f"*{x.split()!r}], check=True)") for x in runs]
    for i, c in enumerate(cells):
        c["id"] = f"c{i}"
    build = kr.BUILD / slug
    build.mkdir(parents=True, exist_ok=True)
    (build / "nb.ipynb").write_text(json.dumps({
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}, indent=1))
    (build / "kernel-metadata.json").write_text(json.dumps({
        "id": ref, "title": slug, "code_file": "nb.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
    code, msg = kr.kaggle("kernels", "push", "-p", str(build))
    print(msg, flush=True)
    if code or "successfully pushed" not in msg:
        sys.exit("No se ha podido lanzar el notebook")
    t0 = time.time()
    while time.time() - t0 < 7200:
        time.sleep(20)
        _, st = kr.kaggle("kernels", "status", ref)
        st = st.replace(ref, "")
        if any(w in st for w in ("COMPLETE", "ERROR", "CANCEL")):
            break
    out = kr.ROOT / "results" / slug
    out.mkdir(parents=True, exist_ok=True)
    kr.kaggle("kernels", "output", ref, "-p", str(out))
    print(f"{(time.time() - t0) / 60:.1f} min:{st}")
    for log in out.glob("*.log"):
        for e in json.loads(log.read_text()):
            if e["stream_name"] == "stdout" or "Error" in e["data"]:
                print(e["data"], end="")


if __name__ == "__main__":
    main()
