"""Montagem do caso "tanque moderador de PHWR" em 2D.

Inspirado qualitativamente nos estudos de Corzo, Ramajo & Nigro sobre o
tanque moderador de um PHWR (Applied Thermal Engineering, 2015/2016): o
moderador é aquecido (i) pela termalização de nêutrons/radiação no próprio
moderador e (ii) por calor vindo dos canais de refrigerante, e é resfriado por
um circuito externo que reinjeta água fria por bocais. O escoamento resulta da
competição entre os jatos de injeção (convecção forçada) e o empuxo
(convecção natural).

A geometria aqui é GENÉRICA (seção circular com bocais laterais e saída no
fundo, ao estilo de calandrias CANDU/PHWR) — não é a geometria real de
nenhuma usina.

Adimensionalização
------------------
* comprimento: raio do tanque R;  velocidade: velocidade do jato U_j
* temperatura: T* = (T - T_in) / dT_ref, com dT_ref = P / (rho cp Q_in),
  isto é, o aquecimento médio do fluido entre entrada e saída. Em regime
  permanente a temperatura de mistura na saída é T* = 1.
* Re = U_j R / nu,  Pr,  Ri = g beta dT_ref R / U_j^2 (Richardson).
  Ri << 1: dominado pelos jatos; Ri >> 1: dominado pelo empuxo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import j0

from .grid import Grid
from .solver import Solver

J0_FIRST_ZERO = 2.404825557695773


@dataclass
class ModeratorConfig:
    n: int = 128  # células por direção
    re: float = 200.0
    pr: float = 3.0
    ri: float = 1.0
    core_radius: float = 0.85  # raio do núcleo ativo (fonte J0 se anula aqui)
    channel_pitch: float = 0.20  # passo da rede quadrada de canais
    channel_radius: float = 0.045
    channel_fraction: float = 0.10  # fração da potência vinda dos canais
    nozzle_width: float = 0.10  # largura dos bocais (2D)
    nozzle_angle_deg: float = 0.0  # posição angular dos bocais (0 = laterais)
    jet_angle_deg: float = 90.0  # 0 = horizontal para dentro; 90 = vertical para cima
    outlet_radius: float = 0.08
    margin: float = 0.08  # folga entre o tanque e a caixa computacional
    cfl: float = 0.4
    gamma_min: float = 0.0


@dataclass
class ModeratorCase:
    solver: Solver
    cfg: ModeratorConfig
    fluid: np.ndarray  # células de moderador (fluido)
    channels: np.ndarray  # células dos canais
    inlet: np.ndarray
    outlet: np.ndarray
    power: float  # potência total adimensional (= vazão, pois T*_saída = 1)


def _disk(xc, yc, x0, y0, r):
    return (xc - x0) ** 2 + (yc - y0) ** 2 <= r**2


def build_moderator(cfg: ModeratorConfig | None = None) -> ModeratorCase:
    cfg = cfg or ModeratorConfig()
    L = 2.0 * (1.0 + cfg.margin)
    g = Grid(cfg.n, cfg.n, L, L, -L / 2, -L / 2)
    s = Solver(
        g,
        nu=1.0 / cfg.re,
        alpha=1.0 / (cfg.re * cfg.pr),
        buoyancy=cfg.ri,
        cfl=cfg.cfl,
        gamma_min=cfg.gamma_min,
    )
    x, y = g.xc, g.yc
    r = np.hypot(x, y)
    A = g.cell_area

    tank = r <= 1.0
    # canais: rede quadrada dentro do núcleo
    channels = np.zeros_like(tank)
    p = cfg.channel_pitch
    k = int(np.ceil(cfg.core_radius / p))
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            cx, cy = (i + 0.5) * p, (j + 0.5) * p
            if np.hypot(cx, cy) + cfg.channel_radius <= cfg.core_radius:
                channels |= _disk(x, y, cx, cy, cfg.channel_radius)
    fluid = tank & ~channels

    s.solid = ~fluid  # exterior e canais: velocidade nula
    s.insulated = ~tank  # exterior: fora do domínio térmico (parede adiabática)

    # bocais de injeção e saída
    th = np.deg2rad(cfg.nozzle_angle_deg)
    rn = 1.0 - 0.6 * cfg.nozzle_width - g.dx
    hw = 0.5 * cfg.nozzle_width
    inlets = []
    for sign in (+1, -1):  # direito (+x) e esquerdo (-x), simétricos
        cx, cy = sign * rn * np.cos(th), rn * np.sin(th)
        inlets.append((_disk(x, y, cx, cy, hw) & fluid, sign))
    ro = 1.0 - cfg.outlet_radius - g.dx
    outlet = _disk(x, y, 0.0, -ro, cfg.outlet_radius) & fluid
    inlet = inlets[0][0] | inlets[1][0]

    q_in = cfg.nozzle_width * 1.0  # vazão por bocal (U_j = 1)
    q_total = 2 * q_in
    for m, _ in inlets:
        s.s[m] = q_in / (m.sum() * A)
    s.s[outlet] = -q_total / (outlet.sum() * A)
    s.T_in = 0.0

    # velocidade-alvo nos bocais: jato tangente (para cima) ou com ângulo dado
    ja = np.deg2rad(cfg.jet_angle_deg)
    for m, sign in inlets:
        # ja medido a partir da horizontal apontando para dentro do tanque;
        # o bocal esquerdo é o espelho do direito
        ux = -sign * np.cos(ja)
        uy = np.sin(ja)
        mu = (m[:-1, :] | m[1:, :]).astype(float)
        mv = (m[:, :-1] | m[:, 1:]).astype(float)
        s.chi_u_extra = np.maximum(s.chi_u_extra, mu)
        s.chi_v_extra = np.maximum(s.chi_v_extra, mv)
        s.u_target = np.where(mu > 0, ux, s.u_target)
        s.v_target = np.where(mv > 0, uy, s.v_target)

    # fontes de calor: P = vazão total (T*_saída = 1 em regime permanente)
    power = q_total
    f = np.where(fluid & (r < cfg.core_radius), j0(J0_FIRST_ZERO * r / cfg.core_radius), 0.0)
    s.q[fluid] = (1 - cfg.channel_fraction) * power * f[fluid] / (f.sum() * A)
    s.q[channels] = cfg.channel_fraction * power / (channels.sum() * A)

    s.finalize()
    return ModeratorCase(s, cfg, fluid, channels, inlet, outlet, power)


def summary(case: ModeratorCase) -> dict:
    s = case.solver
    T = s.T[1:-1, 1:-1]
    d = s.diag
    n = len(d.time)
    k = max(1, n // 10)
    # balanço de energia nos últimos 10% da simulação
    E = np.array(d.energy)
    t = np.array(d.time)
    src = (
        np.array(d.q_volumetric)
        + np.array(d.q_channels)
        + np.array(d.q_inflow)
        + np.array(d.q_outflow)
        + np.array(d.q_walls)
    )
    dEdt = np.diff(E) / np.diff(t)
    imbalance = np.abs(dEdt - src[1:]).max() / case.power
    w = np.where(case.outlet, -s.s, 0.0)
    T_out = float((T * w).sum() / w.sum())
    q_out = -np.array(d.q_outflow[-k:]).mean()
    return {
        "t": s.t,
        "T_max_moderador": float(T[case.fluid].max()),
        "T_media_moderador": float(T[case.fluid].mean()),
        "T_saida_mistura": T_out,
        "calor_removido/potencia": q_out / case.power,
        "desbalanco_energia_max/potencia": float(imbalance),
        "max_div": d.max_div[-1],
    }
