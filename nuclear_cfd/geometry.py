"""Geometria exata (independente da malha) do tanque moderador 2D.

A mesma descrição é usada pelo gerador de malha (cut-cells, métricas) e pela
montagem do caso no solver (máscaras em escada).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    r: float

    def contains(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (x - self.x) ** 2 + (y - self.y) ** 2 <= self.r**2


@dataclass
class Nozzle:
    region: Circle
    direction: tuple[float, float]  # vetor unitário do jato


@dataclass
class TankGeometry:
    radius: float = 1.0
    core_radius: float = 0.85
    channels: list[Circle] = field(default_factory=list)
    inlets: list[Nozzle] = field(default_factory=list)
    outlet: Circle | None = None

    @classmethod
    def phwr_like(
        cls,
        core_radius: float = 0.85,
        channel_pitch: float = 0.20,
        channel_radius: float = 0.045,
        nozzle_width: float = 0.10,
        nozzle_angle_deg: float = 0.0,
        jet_angle_deg: float = 90.0,
        outlet_radius: float = 0.08,
    ) -> "TankGeometry":
        """Tanque genérico: rede quadrada de canais, 2 bocais laterais, saída no fundo."""
        p = channel_pitch
        k = int(np.ceil(core_radius / p))
        channels = [
            Circle((i + 0.5) * p, (j + 0.5) * p, channel_radius)
            for i in range(-k, k + 1)
            for j in range(-k, k + 1)
            if np.hypot((i + 0.5) * p, (j + 0.5) * p) + channel_radius <= core_radius
        ]
        th = np.deg2rad(nozzle_angle_deg)
        ja = np.deg2rad(jet_angle_deg)
        hw = 0.5 * nozzle_width
        rn = 1.0 - 1.5 * hw  # centro do bocal, encostado na parede
        inlets = []
        for sign in (+1, -1):  # direito (+x) e esquerdo (-x), espelhados
            c = Circle(sign * rn * np.cos(th), rn * np.sin(th), hw)
            # ja medido a partir da horizontal apontando para dentro do tanque
            inlets.append(Nozzle(c, (-sign * np.cos(ja), np.sin(ja))))
        outlet = Circle(0.0, -(1.0 - 1.25 * outlet_radius), outlet_radius)
        return cls(1.0, core_radius, channels, inlets, outlet)

    # ------------------------------------------------------------- máscaras
    def tank_mask(self, x, y):
        return x**2 + y**2 <= self.radius**2

    def channel_mask(self, x, y):
        m = np.zeros(np.shape(x), bool)
        for c in self.channels:
            m |= c.contains(x, y)
        return m

    # ------------------------------------------------------------- geometria exata
    def fluid_shape(self, resolution: int = 64):
        """Região de moderador como polígono ``shapely`` (disco menos canais)."""
        from shapely.geometry import Point
        from shapely.ops import unary_union

        tank = Point(0.0, 0.0).buffer(self.radius, resolution)
        if not self.channels:
            return tank
        holes = unary_union([Point(c.x, c.y).buffer(c.r, resolution // 2) for c in self.channels])
        return tank.difference(holes)

    def exact_fluid_area(self) -> float:
        return np.pi * self.radius**2 - sum(np.pi * c.r**2 for c in self.channels)
