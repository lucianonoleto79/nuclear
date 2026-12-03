"""Solver da equação de Poisson da pressão.

Paredes da caixa: Neumann homogêneo. Faces internas podem ser "fechadas"
(paredes imersas em escada, ex.: tanque circular e canais): nelas o
coeficiente é zero, o que impõe fluxo de massa nulo exatamente.

A matriz é montada uma vez com ``scipy.sparse`` e fatorada com LU
(``splu``); cada passo faz só substituição direta/retroativa.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage

from .grid import Grid


class PoissonSolver:
    """Resolve ``div(grad phi) = rhs`` nas células internas.

    ``open_x`` (nx-1, ny) e ``open_y`` (nx, ny-1) indicam as faces internas
    abertas. Células sem nenhuma face aberta (sólidas) recebem phi = 0. Cada
    região de fluido conexa é um problema de Neumann puro: removemos a média
    do lado direito na região e fixamos phi = 0 numa célula dela.
    """

    def __init__(self, grid: Grid, open_x=None, open_y=None) -> None:
        nx, ny = grid.nx, grid.ny
        ox = np.ones((nx - 1, ny), bool) if open_x is None else open_x.astype(bool)
        oy = np.ones((nx, ny - 1), bool) if open_y is None else open_y.astype(bool)
        idx = np.arange(nx * ny).reshape(nx, ny)
        rows, cols, vals = [], [], []
        diag = np.zeros((nx, ny))
        cx, cy = 1.0 / grid.dx**2, 1.0 / grid.dy**2
        for o, a, b, c in ((ox, idx[:-1, :], idx[1:, :], cx), (oy, idx[:, :-1], idx[:, 1:], cy)):
            a, b = a[o], b[o]
            rows += [a, b]
            cols += [b, a]
            vals += [np.full(a.size, c), np.full(b.size, c)]
        diag[:-1, :] -= cx * ox
        diag[1:, :] -= cx * ox
        diag[:, :-1] -= cy * oy
        diag[:, 1:] -= cy * oy

        # regiões conexas (através de faces abertas)
        active = diag < 0
        labels = self._components(ox, oy, active)
        self.labels = labels
        self.n_regions = int(labels.max())
        pinned = np.zeros((nx, ny), bool)
        for k in range(1, self.n_regions + 1):
            first = np.argmax((labels == k).ravel())
            pinned.flat[first] = True
        fixed = pinned | ~active  # linhas identidade
        rows = np.concatenate(rows) if rows else np.array([], int)
        cols = np.concatenate(cols) if cols else np.array([], int)
        vals = np.concatenate(vals) if vals else np.array([])
        keep = ~fixed.ravel()[rows]
        d = np.where(fixed, 1.0, diag).ravel()
        a = sp.coo_matrix(
            (np.concatenate([vals[keep], d]),
             (np.concatenate([rows[keep], idx.ravel()]), np.concatenate([cols[keep], idx.ravel()]))),
            shape=(nx * ny, nx * ny),
        ).tocsc()
        self._fixed = fixed
        self._lu = spla.splu(a)

    @staticmethod
    def _components(ox, oy, active):
        """Rotula regiões conexas de células ativas ligadas por faces abertas."""
        # ndimage.label com conectividade 4 sobre uma malha "explodida" 2x
        nx, ny = active.shape
        big = np.zeros((2 * nx - 1, 2 * ny - 1), bool)
        big[::2, ::2] = active
        big[1::2, ::2] = ox
        big[::2, 1::2] = oy
        lab, _ = ndimage.label(big)
        lab = lab[::2, ::2] * active
        # renumera 1..K
        uniq = np.unique(lab[lab > 0])
        out = np.zeros_like(lab)
        for k, u in enumerate(uniq, 1):
            out[lab == u] = k
        return out

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """``rhs`` tem forma (nx, ny); devolve phi com a mesma forma."""
        b = rhs.copy()
        lab = self.labels
        if self.n_regions == 1:
            m = lab == 1
            b[m] -= b[m].mean()
        else:
            sums = ndimage.mean(b, lab, np.arange(1, self.n_regions + 1))
            b[lab > 0] -= np.asarray(sums)[lab[lab > 0] - 1]
        b[self._fixed] = 0.0
        return self._lu.solve(b.ravel()).reshape(rhs.shape)
