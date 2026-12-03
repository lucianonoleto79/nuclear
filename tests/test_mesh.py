import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nuclear_cfd.geometry import TankGeometry  # noqa: E402
from nuclear_cfd.grid import Grid  # noqa: E402
from nuclear_cfd.mesh import approve_mesh, build_cut_cells, polygon_metrics  # noqa: E402


def test_square_is_ideal():
    m = polygon_metrics(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))
    assert m["orthogonal_quality"] == pytest.approx(1.0)
    assert m["skewness"] == pytest.approx(0.0, abs=1e-12)
    assert m["aspect_ratio"] == pytest.approx(1.0)


def test_rectangle_aspect_ratio():
    m = polygon_metrics(np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float))
    assert m["aspect_ratio"] == pytest.approx(2.0)
    assert m["skewness"] == pytest.approx(0.0, abs=1e-12)


def test_equilateral_triangle_zero_skew():
    p = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])
    m = polygon_metrics(p)
    assert m["skewness"] == pytest.approx(0.0, abs=1e-12)
    assert m["aspect_ratio"] == pytest.approx(1.0)


def test_parallelogram_is_skewed_and_non_orthogonal():
    # ângulos de 60° e 120°: dissimetria = (120 - 90) / 90 = 1/3
    p = np.array([[0, 0], [1, 0], [1.5, np.sqrt(3) / 2], [0.5, np.sqrt(3) / 2]])
    m = polygon_metrics(p)
    assert m["skewness"] == pytest.approx(1 / 3)
    assert m["orthogonal_quality"] < 1.0


def test_neighbor_vector_reduces_orthogonality():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    # vizinho da aresta direita deslocado para cima: e_f não alinhado à normal
    nbs = [None, np.array([1.5, 1.5]), None, None]
    m = polygon_metrics(sq, nbs)
    assert m["orthogonal_quality"] == pytest.approx(1 / np.sqrt(2))


def _tank_mesh(n=64):
    geo = TankGeometry.phwr_like()
    L = 2.16
    return build_cut_cells(Grid(n, n, L, L, -L / 2, -L / 2), geo), geo


def test_cut_cell_area_matches_geometry():
    rep, geo = _tank_mesh()
    area = np.nansum(rep.metrics["area_fraction"]) * rep.grid.dx * rep.grid.dy
    # cordas no lugar dos arcos: erro pequeno
    assert area == pytest.approx(geo.exact_fluid_area(), rel=0.01)
    assert rep.stats["cut-cells"] > 0
    assert np.nanmin(rep.metrics["orthogonal_quality"]) > 0.0


def test_approve_mesh_choices():
    built = []

    def build(n):
        built.append(n)
        rep, _ = _tank_mesh(32)
        return rep

    answers = iter(["s"])
    n, _ = approve_mesh(build, 32, ask=lambda m: next(answers), stream=lambda *a: None)
    assert n == 32

    answers = iter(["n"])
    n, _ = approve_mesh(build, 32, ask=lambda m: next(answers), stream=lambda *a: None)
    assert n is None

    built.clear()
    answers = iter(["r", "40", "s"])
    n, _ = approve_mesh(build, 32, ask=lambda m: next(answers), stream=lambda *a: None)
    assert n == 40 and built == [32, 40]

    def eof(_):
        raise EOFError

    n, _ = approve_mesh(build, 32, ask=eof, stream=lambda *a: None)
    assert n is None

    n, _ = approve_mesh(build, 32, auto_yes=True, ask=eof, stream=lambda *a: None)
    assert n == 32
