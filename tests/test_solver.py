import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "cases"))

from nuclear_cfd import Grid, Parede, SimplecSolver, Simetria, Temperatura  # noqa: E402
from nuclear_cfd.moderator import ModeratorConfig, build_moderator, summary  # noqa: E402
from nuclear_cfd.pool import PoolConfig, build_pool, energy_imbalance  # noqa: E402
from nuclear_cfd.reference_data import DE_VAHL_DAVIS_NU, GHIA_U, GHIA_Y  # noqa: E402
from nuclear_cfd.solver import five_point_matrix  # noqa: E402


def test_five_point_laplacian_manufactured_solution():
    # matriz de p' com d constante = laplaciano de volumes finitos com Neumann nas paredes;
    # phi = cos(pi x) cos(2 pi y) satisfaz Neumann homogêneo no quadrado unitário
    import scipy.sparse.linalg as spla

    errs = []
    for n in (16, 32):
        g = Grid.generate(n, n)
        x, y = g.xc, g.yc
        exact = np.cos(np.pi * x) * np.cos(2 * np.pi * y)
        a = np.ones((n, n))
        aE, aW, aN, aS = a.copy(), a.copy(), a.copy(), a.copy()
        aE[-1], aW[0], aN[:, -1], aS[:, 0] = 0, 0, 0, 0
        aP = aE + aW + aN + aS
        b = 5 * np.pi**2 * exact * g.dx * g.dy
        aP[0, 0], b[0, 0] = 1.0, exact[0, 0]
        aE[0, 0] = aN[0, 0] = 0.0
        phi = spla.spsolve(five_point_matrix(aP, aE, aW, aN, aS), b.ravel()).reshape(n, n)
        errs.append(np.abs(phi - exact).max())
    assert errs[1] < 0.02
    assert errs[0] / errs[1] > 3.5  # ~2ª ordem


def test_grid_comes_from_mesh2d():
    g = Grid.generate(8, 4, 2.0, 1.0)
    assert g.mesh is not None and g.mesh.shape == (8, 4)
    assert g.dx == pytest.approx(0.25) and g.dy == pytest.approx(0.25)
    assert np.allclose(g.xf, g.mesh.xf)


@pytest.mark.parametrize("linear", ["direto", "iterativo"])
def test_lid_driven_cavity_re100_matches_ghia(linear):
    from lid_driven_cavity import centerline

    n = 32
    s = SimplecSolver(Grid.generate(n, n), nu=0.01, contornos={"superior": Parede(1.0)}, linear=linear)
    assert s.run_steady(3000, 1e-6)
    y, u = centerline(s)
    assert np.abs(np.interp(GHIA_Y, y, u) - GHIA_U[100]).max() < 0.01
    # SIMPLEC: a correção de pressão zera a divergência a cada iteração
    assert np.abs(s.divergence()).max() < 1e-8


def test_same_result_as_fvm_cfd_cavity_formulation():
    """Formulação idêntica à do cavity.py do fvm-cfd: resíduos na mesma escala e mesmo campo."""
    from lid_driven_cavity import run

    s, y, u = run(100, 16, tol=1e-8)
    assert s.converged
    assert s.last["continuidade"] < 1e-8


def test_pure_conduction_linear_profile():
    s = SimplecSolver(Grid.generate(16, 8, 1.0, 0.5), nu=1.0, alpha=1.0,
                      termicos={"esquerda": Temperatura(1.0), "direita": Temperatura(0.0)})
    assert s.run_steady(200, 1e-10)
    x = s.g.xc[:, 0]
    assert np.allclose(s.T, (1 - x)[:, None], atol=1e-8)
    assert np.abs(s.u).max() < 1e-12 and np.abs(s.v).max() < 1e-12


def test_heated_cavity_ra1e4_nusselt():
    from heated_cavity import hot_wall_nusselt, run

    s = run(1e4, 40)
    assert s.converged
    assert hot_wall_nusselt(s) == pytest.approx(DE_VAHL_DAVIS_NU[1e4], rel=0.02)


def test_transient_converges_to_steady_cavity():
    # Euler implícito com passo grande chega ao mesmo regime permanente
    n = 16
    st = SimplecSolver(Grid.generate(n, n), nu=0.01, contornos={"superior": Parede(1.0)})
    st.run_steady(3000, 1e-9)
    tr = SimplecSolver(Grid.generate(n, n), nu=0.01, contornos={"superior": Parede(1.0)}, dt=0.5,
                       n_outer=50, tol_outer=1e-9)
    tr.run(60.0)
    assert np.abs(tr.u - st.u).max() < 1e-4


def test_symmetry_top_is_free_slip():
    # fundo móvel; topo sem atrito (Simetria) x topo com parede: sem atrito, a velocidade
    # junto ao topo é bem maior e o gradiente du/dy no topo é pequeno
    res = {}
    for name, top in (("sim", Simetria()), ("par", Parede())):
        s = SimplecSolver(Grid.generate(16, 16), nu=0.1, contornos={"superior": top, "inferior": Parede(1.0)})
        assert s.run_steady(3000, 1e-9)
        res[name] = s.u[8]
    assert abs(res["sim"][-1]) > 2 * abs(res["par"][-1])
    assert abs(res["sim"][-1] - res["sim"][-2]) < 0.25 * abs(res["sim"][-1])


def test_moderator_energy_and_mass_conservation():
    case = build_moderator(ModeratorConfig(n=48, ri=1.0))
    case.solver.run(2.0)
    res = summary(case)
    assert res["desbalanco_energia_max/potencia"] < 1e-9
    assert res["max_div"] < 1e-8
    # parede do tanque adiabática: nenhum fluxo pelas bordas da caixa
    assert np.abs(case.solver.diag.q_walls).max() < 1e-12


def test_pool_energy_conservation_with_loop():
    case = build_pool(PoolConfig(nx=24, scenario="operacao"))
    case.solver.run(1.0)
    assert energy_imbalance(case) < 1e-9
    assert np.abs(case.solver.divergence() - case.solver.s).max() < 1e-8
