"""Verificação 2: cavidade quadrada diferencialmente aquecida (de Vahl Davis, 1983).

Testa o acoplamento energia/empuxo (Boussinesq) — o mesmo mecanismo que
domina o tanque moderador quando o número de Richardson é alto.

Adimensionalização por difusão térmica: x/L, t*alpha/L^2, T em [-0,5; 0,5],
logo nu = Pr, alpha = 1, empuxo = Ra*Pr.

Uso:  python cases/heated_cavity.py --ra 1e4 --n 64
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nuclear_cfd import BoxBC, Grid, Solver  # noqa: E402
from nuclear_cfd.monitor import ConvergenceMonitor  # noqa: E402
from nuclear_cfd.reference_data import DE_VAHL_DAVIS_NU  # noqa: E402


def hot_wall_nusselt(s: Solver, Tw: float = 0.5) -> float:
    """Nusselt médio na parede quente (x = 0), derivada de 2ª ordem."""
    T1, T2 = s.T[1, 1:-1], s.T[2, 1:-1]
    dTdx = (-8.0 * Tw + 9.0 * T1 - T2) / (3.0 * s.g.dx)
    return float(-dTdx.mean())


def run(ra: float, n: int, pr: float = 0.71, t_end: float = 1.0, monitor=None) -> Solver:
    bc = BoxBC(T_left=0.5, T_right=-0.5)
    s = Solver(Grid(n, n), nu=pr, alpha=1.0, buoyancy=ra * pr, bc=bc)
    s.run(t_end, steady_tol=1e-3, callback=monitor)
    if monitor is not None:
        monitor.close()
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra", type=float, default=1e4)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", default="results")
    ap.add_argument("--monitor", action="store_true", help="log de resíduos e curva de convergência")
    a = ap.parse_args()
    mon = ConvergenceMonitor(f"cavity_Ra{a.ra:.0e}_n{a.n}", a.out, every=1000) if a.monitor else None
    s = run(a.ra, a.n, monitor=mon)
    nu = hot_wall_nusselt(s)
    ref = DE_VAHL_DAVIS_NU.get(a.ra)
    print(f"Ra = {a.ra:.0e}, malha {a.n}x{a.n}, t = {s.t:.3f}")
    msg = f"Nu médio (parede quente) = {nu:.3f}"
    if ref:
        msg += f"   referência de Vahl Davis = {ref:.3f}   erro = {100 * (nu / ref - 1):+.1f}%"
    print(msg)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    uc, vc = s.cell_velocity()
    x, y = s.g.xc[:, 0], s.g.yc[0, :]
    fig, ax = plt.subplots(figsize=(5, 4.3))
    cf = ax.contourf(x, y, s.T[1:-1, 1:-1].T, 21, cmap="coolwarm")
    ax.streamplot(x, y, uc.T, vc.T, color="k", linewidth=0.6, density=1.0)
    fig.colorbar(cf, label="T")
    ax.set_aspect("equal")
    ax.set_title(f"Cavidade aquecida, Ra = {a.ra:.0e}, Nu = {nu:.3f}")
    fig.tight_layout()
    fname = out / f"heated_cavity_Ra{a.ra:.0e}.png"
    fig.savefig(fname, dpi=150)
    print(f"Figura: {fname}")


if __name__ == "__main__":
    main()
