"""Verificação 1: cavidade com tampa deslizante (Ghia et al., 1982), SIMPLEC permanente.

Etapas: (1) domínio e condições de contorno -> (2) malha (mesh2d), estatísticas e
métricas -> (3) simulação com log e curva de convergência -> (4) resultados.

Uso:  python cases/lid_driven_cavity.py --re 100 --n 64
Saída em results/lid_Re<Re>_n<n>/
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nuclear_cfd import Grid, Parede, SimplecSolver  # noqa: E402
from nuclear_cfd.casefiles import CaseDir, banner, utf8_console  # noqa: E402
from nuclear_cfd.reference_data import GHIA_U, GHIA_Y  # noqa: E402


def build(re: float, n: int, **kw) -> SimplecSolver:
    g = Grid.generate(n, n, name=f"cavidade_{n}x{n}")
    return SimplecSolver(g, nu=1.0 / re, contornos={"superior": Parede(ut=1.0)}, **kw)


def centerline(s: SimplecSolver) -> tuple[np.ndarray, np.ndarray]:
    """u na linha vertical x = 0,5 (faces i = n/2, n par), com os valores de parede."""
    n = s.g.nx
    y = np.concatenate([[0.0], (np.arange(n) + 0.5) / n, [1.0]])
    u = np.concatenate([[0.0], s.u[n // 2], [1.0]])
    return y, u


def run(re: float, n: int, tol: float = 1e-6, max_iter: int = 20000, monitor=None):
    s = build(re, n)
    s.run_steady(max_iter, tol, callback=monitor)
    if monitor is not None:
        monitor.close()
    y, u = centerline(s)
    return s, y, u


def plot_results(s, y, u, re, fname) -> None:
    import matplotlib.pyplot as plt

    g = s.g
    psi = s.stream_function()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5))
    ax1.contour(g.xf, g.yf, psi.T, levels=np.r_[np.linspace(psi.min(), 0, 14)[:-1], np.linspace(0, psi.max(), 6)[1:]],
                colors="k", linewidths=0.7)
    uc, vc = s.cell_velocity()
    cf = ax1.pcolormesh(g.xf, g.yf, np.hypot(uc, vc).T, cmap="viridis", shading="flat")
    fig.colorbar(cf, ax=ax1, label="|u|")
    ax1.set_aspect("equal")
    ax1.set_title(f"linhas de corrente e |u|, ψ_min = {psi.min():.4f}")
    ax2.plot(u, y, label=f"SIMPLEC {g.nx}x{g.ny}")
    ax2.plot(GHIA_U[int(re)], GHIA_Y, "o", mfc="none", label="Ghia et al. (1982)")
    ax2.set_xlabel("u (x = 0,5)")
    ax2.set_ylabel("y")
    ax2.grid(alpha=0.3)
    ax2.legend()
    ax2.set_title("perfil de u na linha central vertical")
    fig.suptitle(f"Cavidade com tampa deslizante, Re = {re:g}")
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)


def main() -> None:
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=int, default=100, choices=sorted(GHIA_U))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default="results")
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    from nuclear_cfd.figures import plot_domain_lid
    from nuclear_cfd.mesh import mesh2d_report, plot_cartesian_mesh
    from nuclear_cfd.monitor import ConvergenceMonitor

    case = CaseDir(a.out, f"lid_Re{a.re}_n{a.n}")
    with case.logging():
        banner(f"Cavidade com tampa deslizante — Re = {a.re}, malha {a.n}x{a.n}")
        print("ETAPA 1: domínio e condições de contorno")
        plot_domain_lid(case.dominio, a.re, a.n)
        print(f"  figura: {case.dominio}")
        print("ETAPA 2: malha (gerador mesh2d), estatísticas e métricas")
        s0 = build(a.re, a.n)
        mesh2d_report(s0.g, case)
        plot_cartesian_mesh(s0.g, case.malha, f"Malha (mesh2d) — cavidade com tampa, {a.n} x {a.n}")
        print(f"  figura: {case.malha}")
        banner("ETAPA 3: simulação (SIMPLEC, regime permanente)")
        mon = ConvergenceMonitor(case.residuos, case.convergencia, f"cavidade com tampa Re = {a.re}, {a.n}²",
                                 tol=a.tol, every=a.log_every)
        s, y, u = run(a.re, a.n, a.tol, monitor=mon)
        print("ETAPA 4: resultados")
        ref = GHIA_U[a.re]
        err = float(np.abs(np.interp(GHIA_Y, y, u) - ref).max())
        psi = s.stream_function()
        res = {"Re": a.re, "n": a.n, "convergiu": s.converged, "iteracoes": s.iter,
               "tempo_s": round(s.wall_time, 1), "erro_max_u_vs_Ghia": err,
               "psi_min": float(psi.min()), "max_div": float(np.abs(s.divergence()).max()),
               "residuos_finais": s.last}
        for k, v in res.items():
            print(f"    {k}: {v}")
        plot_results(s, y, u, a.re, case.resultado)
        case.save_json(res)
        case.announce()


if __name__ == "__main__":
    main()
