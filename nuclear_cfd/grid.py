"""Malha cartesiana deslocada (arranjo desencontrado) lida do gerador ``mesh2d``.

A malha é sempre gerada por :mod:`nuclear_cfd.mesh2d` (``structured_rect``),
o mesmo gerador do projeto fvm-cfd. :class:`Grid` é só a vista que o solver usa:
número de volumes, passos e coordenadas.

Convenção de índices (``nx x ny`` volumes de controle, sem células fantasmas,
a mesma de ``fvm-cfd/python/cavity.py``):

* ``p``, ``T``: centros dos volumes, forma ``(nx, ny)``;
  ``p[i, j]`` em ``(x0 + (i + 1/2) dx, y0 + (j + 1/2) dy)``.
* ``u``: faces verticais, forma ``(nx + 1, ny)``; ``u[i, j]`` em ``(x0 + i dx, ...)``;
  ``u[0]`` e ``u[nx]`` são as paredes esquerda e direita.
* ``v``: faces horizontais, forma ``(nx, ny + 1)``; ``v[:, 0]`` e ``v[:, ny]`` são as
  paredes inferior e superior.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .mesh2d import StructuredMesh2D, require_structured, structured_rect


@dataclass
class Grid:
    nx: int
    ny: int
    lx: float = 1.0
    ly: float = 1.0
    x0: float = 0.0
    y0: float = 0.0
    dx: float = field(init=False)
    dy: float = field(init=False)
    mesh: StructuredMesh2D | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.dx = self.lx / self.nx
        self.dy = self.ly / self.ny

    # ------------------------------------------------------------ gerador
    @classmethod
    def generate(cls, nx: int, ny: int, lx: float = 1.0, ly: float = 1.0, x0: float = 0.0,
                 y0: float = 0.0, name: str = "malha") -> "Grid":
        """Gera a malha com ``mesh2d.structured_rect`` e devolve a vista do solver."""
        return cls.from_mesh(structured_rect(x0, x0 + lx, y0, y0 + ly, nx, ny, name=name))

    @classmethod
    def from_mesh(cls, mesh: StructuredMesh2D) -> "Grid":
        """Vista de uma malha cartesiana do gerador, com espaçamento constante em cada direção."""
        require_structured(mesh, "cartesiana", who="o solver SIMPLEC")
        dxs, dys = np.diff(mesh.xf), np.diff(mesh.yf)
        if not (np.allclose(dxs, dxs[0], rtol=1e-9) and np.allclose(dys, dys[0], rtol=1e-9)):
            raise ValueError("o solver SIMPLEC precisa de espaçamento constante em x e em y")
        nx, ny = mesh.shape
        g = cls(nx, ny, float(mesh.xf[-1] - mesh.xf[0]), float(mesh.yf[-1] - mesh.yf[0]),
                float(mesh.xf[0]), float(mesh.yf[0]))
        g.mesh = mesh
        return g

    def ensure_mesh(self) -> StructuredMesh2D:
        if self.mesh is None:
            self.mesh = structured_rect(self.x0, self.x0 + self.lx, self.y0, self.y0 + self.ly,
                                        self.nx, self.ny)
        return self.mesh

    # ------------------------------------------------------------ coordenadas
    @property
    def xf(self) -> np.ndarray:
        return self.x0 + np.arange(self.nx + 1) * self.dx

    @property
    def yf(self) -> np.ndarray:
        return self.y0 + np.arange(self.ny + 1) * self.dy

    @property
    def xc(self) -> np.ndarray:
        """Coordenada x dos centros, forma (nx, ny)."""
        x = self.x0 + (np.arange(self.nx) + 0.5) * self.dx
        return np.broadcast_to(x[:, None], (self.nx, self.ny)).copy()

    @property
    def yc(self) -> np.ndarray:
        y = self.y0 + (np.arange(self.ny) + 0.5) * self.dy
        return np.broadcast_to(y[None, :], (self.nx, self.ny)).copy()

    @property
    def cell_area(self) -> float:
        return self.dx * self.dy

    def zeros_p(self) -> np.ndarray:
        return np.zeros((self.nx, self.ny))

    def zeros_u(self) -> np.ndarray:
        return np.zeros((self.nx + 1, self.ny))

    def zeros_v(self) -> np.ndarray:
        return np.zeros((self.nx, self.ny + 1))
