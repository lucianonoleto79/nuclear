"""Verificação 2: cavidade quadrada diferencialmente aquecida (de Vahl Davis, 1983).

Testa o acoplamento energia/empuxo (Boussinesq) do SIMPLEC — o mesmo mecanismo
que domina o tanque moderador quando o número de Richardson é alto.

Adimensionalização por difusão térmica: x/L, t alpha/L^2, T em [-0,5; 0,5],
logo nu = Pr, alpha = 1, empuxo = Ra Pr.

Etapas: domínio -> malha (mesh2d) -> simulação com log e convergência -> resultados.

Uso:  python cases/heated_cavity.py --ra 1e4 --n 64
Saída em results/heated_Ra<Ra>_n<n>/
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nuclear_cfd import Grid, SimplecSolver, Temperatura  # noqa: E402
from nuclear_cfd.casefiles import CaseDir, banner, utf8_console  # noqa: E402
from nuclear_cfd.reference_data import DE_VAHL_DAVIS_NU  # noqa: E402


def hot_wall_nusselt(s: SimplecSolver, Tw: float = 0.5) -> float:
    """Nusselt médio na parede quente (x = 0): derivada de 2ª ordem com o valor da parede
    e os dois primeiros centros de volume."""
    T1, T2 = s.T[0], s.T[1]
    dTdx = (-8.0 * Tw + 9.0 * T1 - T2) / (3.0 * s.g.dx)
    return float(-dTdx.mean())


def build(ra: float, n: int, pr: float = 0.71, **kw) -> SimplecSolver:
    g = Grid.generate(n, n, name=f"cavidade_aquecida_{n}x{n}")
    kw.setdefault("alpha_u", 0.7 if ra < 5e5 else 0.5)
    return SimplecSolver(g, nu=pr, alpha=1.0, buoyancy=ra * pr,
                         termicos={"esquerda": Temperatura(0.5), "direita": Temperatura(-0.5)},
                         u_ref=max(1.0, float(np.sqrt(ra))), **kw)


def run(ra: float, n: int, pr: float = 0.71, tol: float = 1e-6, max_iter: int = 20000, monitor=None):
    s = build(ra, n, pr)
    s.run_steady(max_iter, tol, callback=monitor)
    if monitor is not None:
        monitor.close()
    return s


def plot_results(s, ra, nu, fname) -> None:
    import matplotlib.pyplot as plt

    g = s.g
    uc, vc = s.cell_velocity()
    x, y = g.xc[:, 0], g.yc[0, :]
    psi = s.stream_function()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.9))
    cf = ax1.contourf(x, y, s.T.T, 21, cmap="coolwarm")
    ax1.contour(x, y, s.T.T, 11, colors="k", linewidths=0.4)
    fig.colorbar(cf, ax=ax1, label="T")
    ax1.set_aspect("equal")
    ax1.set_title("isotermas")
    ax2.contour(g.xf, g.yf, psi.T, 15, colors="k", linewidths=0.7)
    sp = ax2.pcolormesh(g.xf, g.yf, np.hypot(uc, vc).T, cmap="viridis", shading="flat")
    fig.colorbar(sp, ax=ax2, label="|u|")
    ax2.set_aspect("equal")
    ax2.set_title(f"linhas de corrente, |ψ|max = {np.abs(psi).max():.3f}")
    ref = DE_VAHL_DAVIS_NU.get(ra)
    fig.suptitle(f"Cavidade aquecida, Ra = {ra:.0e}, {g.nx}x{g.ny}: Nu = {nu:.3f}"
                 + (f" (de Vahl Davis: {ref:.3f})" if ref else ""))
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    plt.close(fig)


def main() -> None:
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ra", type=float, default=1e4)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--pr", type=float, default=0.71)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--out", default="results")
    ap.add_argument("--log-every", type=int, default=10)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    from nuclear_cfd.figures import plot_domain_heated
    from nuclear_cfd.mesh import mesh2d_report, plot_cartesian_mesh
    from nuclear_cfd.monitor import ConvergenceMonitor

    case = CaseDir(a.out, f"heated_Ra{a.ra:.0e}_n{a.n}")
    with case.logging():
        banner(f"Cavidade diferencialmente aquecida — Ra = {a.ra:.0e}, Pr = {a.pr:g}, malha {a.n}x{a.n}")
        print("ETAPA 1: domínio e condições de contorno")
        plot_domain_heated(case.dominio, a.ra, a.pr, a.n)
        print(f"  figura: {case.dominio}")
        print("ETAPA 2: malha (gerador mesh2d), estatísticas e métricas")
        s0 = build(a.ra, a.n, a.pr)
        mesh2d_report(s0.g, case)
        plot_cartesian_mesh(s0.g, case.malha, f"Malha (mesh2d) — cavidade aquecida, {a.n} x {a.n}")
        print(f"  figura: {case.malha}")
        banner("ETAPA 3: simulação (SIMPLEC, regime permanente)")
        mon = ConvergenceMonitor(case.residuos, case.convergencia, f"cavidade aquecida Ra = {a.ra:.0e}, {a.n}²",
                                 tol=a.tol, every=a.log_every)
        s = run(a.ra, a.n, a.pr, a.tol, monitor=mon)
        print("ETAPA 4: resultados")
        nu = hot_wall_nusselt(s)
        ref = DE_VAHL_DAVIS_NU.get(a.ra)
        res = {"Ra": a.ra, "Pr": a.pr, "n": a.n, "convergiu": s.converged, "iteracoes": s.iter,
               "tempo_s": round(s.wall_time, 1), "Nu": nu, "Nu_ref": ref,
               "erro_Nu_%": (100 * (nu / ref - 1)) if ref else None,
               "max_div": float(np.abs(s.divergence()).max()), "residuos_finais": s.last}
        for k, v in res.items():
            print(f"    {k}: {v}")
        plot_results(s, a.ra, nu, case.resultado)
        case.save_json(res)
        case.announce()


if __name__ == "__main__":
    main()
