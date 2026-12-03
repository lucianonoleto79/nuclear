"""Solver da equação de Poisson da pressão (Neumann homogêneo nas paredes da caixa).

A matriz é montada uma única vez com ``scipy.sparse`` e fatorada com LU
(``splu``); cada passo de tempo faz apenas a substituição direta/retroativa.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .grid import Grid


def _lap1d_neumann(n: int, h: float) -> sp.csr_matrix:
    main = -2.0 * np.ones(n)
    main[0] = main[-1] = -1.0
    off = np.ones(n - 1)
    return sp.diags([off, main, off], [-1, 0, 1], format="csr") / h**2


class PoissonSolver:
    """Resolve ``lap(phi) = rhs`` nas células internas com dphi/dn = 0.

    O problema de Neumann puro é singular (phi definido a menos de uma
    constante); removemos a média do lado direito e fixamos phi = 0 na
    primeira célula.
    """

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        ix = sp.identity(grid.nx, format="csr")
        iy = sp.identity(grid.ny, format="csr")
        a = sp.kron(_lap1d_neumann(grid.nx, grid.dx), iy) + sp.kron(
            ix, _lap1d_neumann(grid.ny, grid.dy)
        )
        a = a.tolil()
        a[0, :] = 0.0
        a[0, 0] = 1.0
        self._lu = spla.splu(a.tocsc())

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """``rhs`` tem forma (nx, ny); devolve phi com a mesma forma."""
        b = rhs.ravel() - rhs.mean()
        b[0] = 0.0
        return self._lu.solve(b).reshape(rhs.shape)
