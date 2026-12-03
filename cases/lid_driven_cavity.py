"""Verificação 1: cavidade com tampa móvel (Ghia et al., 1982).

Uso:  python cases/lid_driven_cavity.py --re 100 --n 64
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nuclear_cfd import BoxBC, Grid, Solver  # noqa: E402
from nuclear_cfd.monitor import ConvergenceMonitor  # noqa: E402
from nuclear_cfd.reference_data import GHIA_U, GHIA_Y  # noqa: E402


def run(re: float, n: int, t_end: float = 60.0, monitor=None) -> tuple[Solver, np.ndarray, np.ndarray]:
    s = Solver(Grid(n, n), nu=1.0 / re, alpha=1.0 / re, bc=BoxBC(u_top=1.0))
    s.run(t_end, steady_tol=1e-5, callback=monitor)
    if monitor is not None:
        monitor.close()
    # u na face x = 0.5 (n par): coluna de faces i = n/2
    y = np.concatenate([[0.0], (np.arange(n) + 0.5) / n, [1.0]])
    u = np.concatenate([[0.0], s.u[n // 2, 1:-1], [1.0]])
    return s, y, u


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=int, default=100, choices=sorted(GHIA_U))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", default="results")
    ap.add_argument("--monitor", action="store_true", help="log de resíduos e curva de convergência")
    a = ap.parse_args()
    mon = ConvergenceMonitor(f"lid_Re{a.re}_n{a.n}", a.out, every=500) if a.monitor else None
    s, y, u = run(a.re, a.n, monitor=mon)
    ref = GHIA_U[a.re]
    err = np.abs(np.interp(GHIA_Y, y, u) - ref).max()
    print(f"Re = {a.re}, malha {a.n}x{a.n}, t = {s.t:.1f}")
    print(f"Erro máximo em u (linha central) vs Ghia et al.: {err:.4f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(u, y, label=f"nuclear_cfd {a.n}x{a.n}")
    ax.plot(ref, GHIA_Y, "o", mfc="none", label="Ghia et al. (1982)")
    ax.set_xlabel("u (x = 0,5)")
    ax.set_ylabel("y")
    ax.set_title(f"Cavidade com tampa móvel, Re = {a.re}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"lid_cavity_Re{a.re}.png", dpi=150)
    print(f"Figura: {out / f'lid_cavity_Re{a.re}.png'}")


if __name__ == "__main__":
    main()
