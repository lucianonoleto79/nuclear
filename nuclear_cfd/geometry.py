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

    # ------------------------------------------------- interface do gerador de malha
    zoom_box = (0.35, 1.02, 0.25, 0.92)  # (x0, x1, y0, y1) do detalhe da malha
    domain_figsize = (6, 6)
    grid_figsize = (12, 6)

    def solver_fluid_mask(self, x, y):
        """Células que o solver trata como fluido (centro no moderador)."""
        return self.tank_mask(x, y) & ~self.channel_mask(x, y)

    def required_regions(self):
        """Regiões que precisam de pelo menos uma célula de fluido."""
        out = [(f"bocal de injeção {k + 1}", nz.region.contains) for k, nz in enumerate(self.inlets)]
        if self.outlet is not None:
            out.append(("saída", self.outlet.contains))
        return out

    def describe(self) -> str:
        return f"tanque R = {self.radius:g}, {len(self.channels)} canais"

    def plot_domain(self, ax) -> None:
        from matplotlib.patches import Circle as C

        ax.add_patch(C((0, 0), self.radius, fc="#cfe3f7", ec="k", lw=1.5, label="moderador"))
        ax.add_patch(C((0, 0), self.core_radius, fill=False, ec="tab:orange", ls="--",
                       label="núcleo (fonte J0)"))
        for k, c in enumerate(self.channels):
            ax.add_patch(C((c.x, c.y), c.r, fc="0.45", ec="k", lw=0.4,
                           label="canais de refrigerante" if k == 0 else None))
        for k, nz in enumerate(self.inlets):
            r = nz.region
            ax.add_patch(C((r.x, r.y), r.r, fc="cyan", ec="b",
                           label="bocais de injeção" if k == 0 else None))
            ax.annotate("", (r.x + 0.25 * nz.direction[0], r.y + 0.25 * nz.direction[1]),
                        (r.x, r.y), arrowprops=dict(arrowstyle="->", color="b", lw=1.5))
        if self.outlet is not None:
            o = self.outlet
            ax.add_patch(C((o.x, o.y), o.r, fc="lime", ec="g", label="saída"))
        ax.annotate("g", (-1.0, -0.65), (-1.0, -0.35), ha="center",
                    arrowprops=dict(arrowstyle="->", lw=1.5))


@dataclass(frozen=True)
class Rect:
    x0: float
    x1: float
    y0: float
    y1: float

    def contains(self, x, y):
        return (x >= self.x0) & (x <= self.x1) & (y >= self.y0) & (y <= self.y1)

    @property
    def area(self) -> float:
        return (self.x1 - self.x0) * (self.y1 - self.y0)


@dataclass
class PoolGeometry:
    """Piscina retangular de reator de pesquisa (corte vertical 2D).

    Comprimento de referência: largura da piscina W = 1. O núcleo é um bloco
    poroso (fluido com arrasto de Darcy) apoiado acima do fundo. O circuito de
    resfriamento aspira água quente por uma tomada (``suction``) e devolve água
    fria por um retorno (``inlet``). A superfície livre (topo) é tratada como
    parede sem atrito e adiabática.
    """

    width: float = 1.0
    height: float = 2.0
    core: Rect = field(default_factory=lambda: Rect(0.35, 0.65, 0.15, 0.40))
    suction: Rect | None = field(default_factory=lambda: Rect(0.90, 0.98, 1.60, 1.70))
    inlet: Rect | None = field(default_factory=lambda: Rect(0.02, 0.10, 0.55, 0.65))
    inlet_direction: tuple = (1.0, 0.0)

    zoom_box = (0.25, 0.75, 0.05, 0.55)
    domain_figsize = (4.5, 7.5)
    grid_figsize = (10, 8)

    def fluid_shape(self, resolution: int = 64):
        from shapely.geometry import box

        return box(0.0, 0.0, self.width, self.height)

    def exact_fluid_area(self) -> float:
        return self.width * self.height

    def solver_fluid_mask(self, x, y):
        return (x >= 0) & (x <= self.width) & (y >= 0) & (y <= self.height)

    def required_regions(self):
        out = [("núcleo", self.core.contains)]
        if self.suction is not None:
            out.append(("tomada do circuito de resfriamento", self.suction.contains))
        if self.inlet is not None:
            out.append(("retorno do circuito de resfriamento", self.inlet.contains))
        return out

    def describe(self) -> str:
        return f"piscina {self.width:g} x {self.height:g}, núcleo poroso"

    def plot_domain(self, ax) -> None:
        from matplotlib.patches import Rectangle as R

        ax.add_patch(R((0, 0), self.width, self.height, fc="#cfe3f7", ec="k", lw=1.5, label="água"))
        c = self.core
        ax.add_patch(R((c.x0, c.y0), c.x1 - c.x0, c.y1 - c.y0, fc="tab:orange", ec="k", alpha=0.8,
                       hatch="///", label="núcleo (poroso, fonte de calor)"))
        if self.suction is not None:
            r = self.suction
            ax.add_patch(R((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fc="lime", ec="g",
                           label="tomada (aspiração)"))
        if self.inlet is not None:
            r = self.inlet
            ax.add_patch(R((r.x0, r.y0), r.x1 - r.x0, r.y1 - r.y0, fc="cyan", ec="b",
                           label="retorno (água fria)"))
            cx, cy = 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)
            d = self.inlet_direction
            ax.annotate("", (cx + 0.2 * d[0], cy + 0.2 * d[1]), (cx, cy),
                        arrowprops=dict(arrowstyle="->", color="b", lw=1.5))
        ax.plot([0, self.width], [self.height] * 2, "b--", lw=1, label="superfície livre")
        ax.annotate("g", (0.9, 0.85), (0.9, 1.15), ha="center",
                    arrowprops=dict(arrowstyle="->", lw=1.5))
