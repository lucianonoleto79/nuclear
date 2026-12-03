"""Malha cartesiana uniforme deslocada (MAC) com células fantasma.

Convenção de índices (nx x ny células internas):

* ``p``, ``T``: centros de célula, forma ``(nx+2, ny+2)``; células internas
  ``i = 1..nx``, ``j = 1..ny``; ``i = 0``, ``nx+1`` (e idem em ``j``) são fantasmas.
* ``u``: faces verticais, forma ``(nx+1, ny+2)``; ``u[i, j]`` fica entre as
  células ``i`` e ``i+1`` (``i = 0`` e ``i = nx`` são as paredes esquerda/direita).
* ``v``: faces horizontais, forma ``(nx+2, ny+1)``; ``v[i, j]`` fica entre as
  células ``j`` e ``j+1`` (``j = 0`` e ``j = ny`` são as paredes inferior/superior).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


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

    def __post_init__(self) -> None:
        self.dx = self.lx / self.nx
        self.dy = self.ly / self.ny

    # Coordenadas dos centros das células internas, forma (nx, ny)
    @property
    def xc(self) -> np.ndarray:
        x = self.x0 + (np.arange(self.nx) + 0.5) * self.dx
        y = self.y0 + (np.arange(self.ny) + 0.5) * self.dy
        return np.meshgrid(x, y, indexing="ij")[0]

    @property
    def yc(self) -> np.ndarray:
        x = self.x0 + (np.arange(self.nx) + 0.5) * self.dx
        y = self.y0 + (np.arange(self.ny) + 0.5) * self.dy
        return np.meshgrid(x, y, indexing="ij")[1]

    @property
    def cell_area(self) -> float:
        return self.dx * self.dy

    def zeros_p(self) -> np.ndarray:
        return np.zeros((self.nx + 2, self.ny + 2))

    def zeros_u(self) -> np.ndarray:
        return np.zeros((self.nx + 1, self.ny + 2))

    def zeros_v(self) -> np.ndarray:
        return np.zeros((self.nx + 2, self.ny + 1))
