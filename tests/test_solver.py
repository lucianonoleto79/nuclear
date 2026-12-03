import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "cases"))

from nuclear_cfd import BoxBC, Grid, PoissonSolver, Solver  # noqa: E402
from nuclear_cfd.moderator import ModeratorConfig, build_moderator, summary  # noqa: E402
from nuclear_cfd.reference_data import DE_VAHL_DAVIS_NU, GHIA_U, GHIA_Y  # noqa: E402


def test_poisson_manufactured_solution():
    # phi = cos(pi x) cos(2 pi y) satisfaz Neumann homogêneo no quadrado unitário
    errs = []
    for n in (16, 32):
        g = Grid(n, n)
        x, y = g.xc, g.yc
        exact = np.cos(np.pi * x) * np.cos(2 * np.pi * y)
        rhs = -5 * np.pi**2 * exact
        phi = PoissonSolver(g).solve(rhs)
        phi += exact.mean() - phi.mean()
        errs.append(np.abs(phi - exact).max())
    assert errs[1] < 0.01
    assert errs[0] / errs[1] > 3.5  # ~2ª ordem


def test_projection_is_divergence_free():
    s = Solver(Grid(32, 32), nu=0.01, alpha=0.01, bc=BoxBC(u_top=1.0))
    rng = np.random.default_rng(0)
    s.u[1:-1, 1:-1] = rng.normal(size=s.u[1:-1, 1:-1].shape)
    s.v[1:-1, 1:-1] = rng.normal(size=s.v[1:-1, 1:-1].shape)
    s.step(1e-3)
    assert np.abs(s.divergence()).max() < 1e-9


def test_pure_conduction_linear_profile():
    # sem velocidade nem empuxo: perfil linear entre paredes a 1 e 0
    s = Solver(Grid(16, 8), nu=1.0, alpha=1.0, bc=BoxBC(T_left=1.0, T_right=0.0))
    s.run(2.0)
    x = s.g.xc[:, 0]
    assert np.allclose(s.T[1:-1, 1:-1], (1 - x)[:, None], atol=1e-6)


def test_lid_driven_cavity_re100_matches_ghia():
    from lid_driven_cavity import run

    _, y, u = run(100, 48)
    assert np.abs(np.interp(GHIA_Y, y, u) - GHIA_U[100]).max() < 0.02


def test_heated_cavity_ra1e4_nusselt():
    from heated_cavity import hot_wall_nusselt, run

    s = run(1e4, 40)
    assert hot_wall_nusselt(s) == pytest.approx(DE_VAHL_DAVIS_NU[1e4], rel=0.02)


def test_moderator_energy_and_mass_conservation():
    case = build_moderator(ModeratorConfig(n=64, ri=1.0))
    case.solver.run(5.0)
    res = summary(case)
    assert res["desbalanco_energia_max/potencia"] < 1e-9
    assert res["max_div"] < 1e-9
    # parede do tanque adiabática: nenhum fluxo pelas bordas da caixa
    assert np.abs(case.solver.diag.q_walls).max() < 1e-12
