"""Gerador de malha (mesh2d), monitor/log e figuras de domínio de cada caso."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from nuclear_cfd import Grid, Parede, SimplecSolver  # noqa: E402
from nuclear_cfd.casefiles import CaseDir  # noqa: E402
from nuclear_cfd.mesh import mesh2d_report, plot_cartesian_mesh  # noqa: E402
from nuclear_cfd.mesh2d import (  # noqa: E402
    Mesh2D, classify, OQ_CLASSES, orthogonal_quality, quality_report, require_structured, skewness,
    structured_rect,
)
from nuclear_cfd.monitor import ConvergenceMonitor  # noqa: E402


def test_uniform_rect_is_ideal():
    m = structured_rect(0, 2, 0, 1, 8, 4)
    assert m.n_cells == 32 and m.n_nodes == 45
    assert np.allclose(orthogonal_quality(m), 1.0)
    assert np.allclose(skewness(m), 0.0)
    rep, _ = quality_report(m)
    assert rep["qualidade_ortogonal"]["faixas"]["Excelente"]["n"] == 32


def test_parallelogram_quality_from_mesh2d():
    m = Mesh2D([[0, 0], [1, 0], [1.5, np.sqrt(3) / 2], [0.5, np.sqrt(3) / 2]], [[0, 1, 2, 3]])
    assert skewness(m)[0] == pytest.approx(1 / 3)
    assert classify([0.5, 0.99], OQ_CLASSES)["Excelente"] == 1


def test_solver_rejects_non_cartesian_mesh():
    m = Mesh2D([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
    with pytest.raises(TypeError):
        require_structured(m)
    with pytest.raises(ValueError):
        Grid.from_mesh(structured_rect(0, 1, 0, 1, 8, 8, gx=1.2))


def test_case_outputs(tmp_path):
    from nuclear_cfd.figures import plot_domain_heated, plot_domain_lid

    cd = CaseDir(tmp_path, "caso")
    with cd.logging():
        print("linha de teste")
        g = Grid.generate(12, 12)
        plot_domain_lid(cd.dominio, 100, 12)
        plot_domain_heated(tmp_path / "d2.png", 1e4, 0.71, 12)
        rep = mesh2d_report(g, cd)
        plot_cartesian_mesh(g, cd.malha, "teste")
        s = SimplecSolver(g, nu=0.01, contornos={"superior": Parede(1.0)})
        mon = ConvergenceMonitor(cd.residuos, cd.convergencia, "teste", tol=1e-6, every=10)
        s.run_steady(50, 1e-6, callback=mon)
        mon.close()
    for f in (cd.dominio, cd.malha, cd.qualidade, cd.convergencia, cd.residuos, cd.malha_json, cd.log):
        assert f.exists() and f.stat().st_size > 0
    log = cd.log.read_text(encoding="utf-8")
    assert "linha de teste" in log and "x-mom" in log and "Qualidade ortogonal" in log
    assert rep["elementos"] == 144
    assert json.loads(cd.malha_json.read_text(encoding="utf-8"))["nos"] == 169
    rows = cd.residuos.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 51 and rows[0].startswith("iter,passo,t,x-mom")


def test_geometry_domain_figures(tmp_path):
    from nuclear_cfd.figures import plot_domain_moderator, plot_domain_pool
    from nuclear_cfd.moderator import ModeratorConfig, build_moderator
    from nuclear_cfd.pool import PoolConfig, build_pool

    cfg = ModeratorConfig(n=32)
    case = build_moderator(cfg)
    plot_domain_moderator(tmp_path / "m.png", case.solver.g, case.geometry, cfg)
    pcfg = PoolConfig(nx=16, scenario="operacao")
    pc = build_pool(pcfg)
    plot_domain_pool(tmp_path / "p.png", pc.solver.g, pc.geometry, pcfg)
    assert (tmp_path / "m.png").stat().st_size > 0 and (tmp_path / "p.png").stat().st_size > 0


def test_pause_and_resume_reproduce_uninterrupted_run(tmp_path):
    """Pausa (arquivo PARAR) + retomada do checkpoint = mesma simulação sem interrupção."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "cases"))
    from moderator_tank import simulate

    from nuclear_cfd.casefiles import SimulationPaused
    from nuclear_cfd.moderator import ModeratorConfig

    cfg = ModeratorConfig(n=32, ri=1.0)
    ref, *_ = simulate(cfg, 0.4, verbose=False)

    cd = CaseDir(tmp_path, "caso")
    cd.parar.touch()
    mon = ConvergenceMonitor(cd.residuos, cd.convergencia, "teste", every=1000, stream=lambda s: None)
    with pytest.raises(SimulationPaused):
        simulate(cfg, 0.4, verbose=False, monitor=mon, cd=cd)
    assert cd.checkpoint.exists() and not cd.parar.exists()
    ck = cd.read_checkpoint()
    assert 0 < ck["solver"]["t"] < 0.4

    mon = ConvergenceMonitor(cd.residuos, cd.convergencia, "teste", every=1000, stream=lambda s: None)
    case, ht, *_ = simulate(cfg, 0.4, verbose=False, monitor=mon, cd=cd, resume=ck)
    s, r = case.solver, ref.solver
    assert s.nstep == r.nstep and s.iter == r.iter and s.t == pytest.approx(r.t)
    for k in ("u", "v", "T"):
        assert np.abs(getattr(s, k) - getattr(r, k)).max() < 1e-10
    assert len(ht) == 200 and len(s.diag.time) == len(r.diag.time)
    rows = cd.residuos.read_text(encoding="utf-8").splitlines()
    assert len(rows) == s.iter + 1
