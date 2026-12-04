"""Painel com a curva de convergência de todos os casos de ``results/``.

Lê o ``03_residuos.csv`` de cada pasta de caso (também dos casos ainda rodando, pois o
monitor descarrega o CSV a cada linha do log) e grava ``results/convergencia_todos.png``.

Uso:  python cases/convergence_overview.py [--out results]
"""
import argparse
import csv
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nuclear_cfd.monitor import NAMES  # noqa: E402

ORDER = ("lid_", "heated_", "moderator_", "pool_")


def read_residuals(path: pathlib.Path):
    it, t, step, res = [], [], [], {k: [] for k in NAMES}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                vals = [float(row[k]) for k in NAMES]
                it.append(int(row["iter"]))
                step.append(int(row["passo"]))
                t.append(float(row["t"]))
            except (TypeError, ValueError, KeyError):
                break  # última linha incompleta de um caso em andamento
            for k, v in zip(NAMES, vals):
                res[k].append(v)
    return np.array(it), np.array(step), np.array(t), {k: np.array(v) for k, v in res.items()}


def sort_key(p: pathlib.Path):
    name = p.parent.name
    group = next((i for i, pre in enumerate(ORDER) if name.startswith(pre)), len(ORDER))
    nums = [float(x) for x in __import__("re").findall(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", name)]
    return group, nums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = pathlib.Path(a.out)
    files = sorted(root.glob("*/03_residuos.csv"), key=sort_key)
    if not files:
        sys.exit(f"nenhum 03_residuos.csv em {root}")
    ncol = 3
    nrow = math.ceil(len(files) / ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.6 * nrow), squeeze=False)
    colors = dict(zip(NAMES, ("C0", "C1", "C2", "C3")))
    for ax, f in zip(axs.flat, files):
        it, step, t, res = read_residuals(f)
        name = f.parent.name
        if len(it) == 0:
            ax.set_title(f"{name}\n(sem dados ainda)", fontsize=9)
            continue
        done = (f.parent / "resultados.json").exists() and \
            (f.parent / "resultados.json").stat().st_mtime >= f.stat().st_mtime - 5
        transient = step[-1] > 1
        if transient:
            # resíduo na última iteração externa de cada passo, em função do tempo
            last = np.r_[np.nonzero(np.diff(step))[0], len(step) - 1]
            if not done:
                last = last[:-1]  # o passo atual ainda não terminou
            x = t[last]
            sel = {k: v[last] for k, v in res.items()}
        else:
            x, sel = it, res
        stride = max(1, len(x) // 4000)
        for k in NAMES:
            y = sel[k]
            if np.all(y == 0):
                continue  # caso sem energia
            ax.semilogy(x[::stride], np.where(y[::stride] > 1e-14, y[::stride], np.nan), lw=0.8,
                        color=colors[k], label=k)
        status = "concluído" if done else "em andamento"
        if transient:
            info = f"{step[-1]} passos, {it[-1]} iter. ({it[-1] / step[-1]:.1f}/passo), t* = {t[-1]:.4g}"
        else:
            info = f"{it[-1]} iter."
        ax.set_title(f"{name}\n{info} — {status}", fontsize=9)
        ax.axhline(1e-4 if transient else 1e-6, color="k", ls="--", lw=0.7)
        ax.set_xlabel("tempo t* (resíduo no fim de cada passo)" if transient else "iteração SIMPLEC", fontsize=8)
        ax.set_ylabel("resíduo normalizado", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3, which="both")
    for ax in axs.flat[len(files):]:
        ax.axis("off")
    h, lab = next((ax.get_legend_handles_labels() for ax in axs.flat
                   if len(ax.get_legend_handles_labels()[1]) == 4), axs.flat[0].get_legend_handles_labels())
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Curvas de convergência de todos os casos (SIMPLEC). Permanentes: resíduo por iteração, "
                 "tolerância 1e-6; transientes: resíduo no fim de cada passo, tolerância 1e-4", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    out = root / "convergencia_todos.png"
    fig.savefig(out, dpi=120)
    print(f"figura: {out}")


if __name__ == "__main__":
    main()
