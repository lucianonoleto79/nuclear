"""Proposta 2: piscina de reator de pesquisa (tipo TRIGA) em 2D.

Corte vertical de uma piscina retangular com o núcleo (bloco poroso aquecido)
perto do fundo. A água aquecida no núcleo sobe como uma pluma térmica e se
acumula no topo (estratificação). Um circuito de resfriamento opcional aspira
água quente por uma tomada e devolve água fria por um retorno.

Cenários
--------
* ``operacao``: potência nominal constante, circuito de resfriamento ligado.
* ``desligamento``: calor de decaimento (Way-Wigner), circuito ligado.
* ``perda_resfriamento``: calor de decaimento, circuito desligado; só a
  convecção natural redistribui o calor, e a piscina aquece.

Adimensionalização (escala de pluma térmica plana)
--------------------------------------------------
A pluma 2D gerada por uma fonte de potência P' (W por metro de profundidade)
tem a escala de velocidade clássica U = (g beta P' / (rho c_p))^(1/3).
Usamos:

* comprimento: largura da piscina W;  velocidade: U;  tempo: t_ref = W / U;
* temperatura: dT_ref = P' / (rho c_p U W), logo T* = (T - T0) / dT_ref;
* Re = U W / nu,  Pr = nu / alpha;
* com essas escalas o número de empuxo g beta dT_ref W / U^2 vale 1, e os
  coeficientes do solver ficam nu* = 1/Re, alpha* = 1/(Re Pr), b* = 1;
* a fonte do núcleo integra 1 (potência nominal adimensional), de modo que,
  sem resfriamento, a temperatura média da piscina sobe 1/(área) por unidade de
  t* à potência nominal.

O núcleo é um meio poroso com arrasto de Darcy  -(nu/K) u, isto é,
D* = (1/Re) / Da, com Da = K / W^2 (número de Darcy), implícito no aP do SIMPLEC.

Circuito de resfriamento: vazão Q = P/(loop_dt) (o fluido aquece loop_dt no
circuito à potência nominal). A tomada é um sumidouro de massa e o retorno uma
fonte de massa com quantidade de movimento horizontal u_in = Q / h_retorno.
Com o padrão loop_dt = 4 o jato de retorno tem u_in = 2,5 (com loop_dt = 1 seria
10, o que obrigaria a passos de tempo 4 vezes menores).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import PoolGeometry
from .grid import Grid
from .solver import SimplecSolver, Simetria

SCENARIOS = ("operacao", "desligamento", "perda_resfriamento")


# ------------------------------------------------------------------ decaimento
def way_wigner(t_s, t_op_s: float = 1.0e7, coef: float = 0.0622):
    """Fração da potência nominal após o desligamento (Way-Wigner).

    P/P0 = coef * [t^-0.2 - (t + T_op)^-0.2], com t (s) desde o desligamento e
    T_op (s) o tempo de operação antes dele. É uma correlação aproximada; o
    coeficiente varia entre fontes (valores em torno de 0,06–0,07 são comuns) e
    a precisão é da ordem de dezenas de por cento. Para análise real, use
    padrões como ANS-5.1 ou cálculos de inventário.
    """
    t = np.maximum(np.asarray(t_s, float), 1e-3)
    return coef * (t**-0.2 - (t + t_op_s) ** -0.2)


@dataclass
class PoolConfig:
    nx: int = 64  # células na largura (altura usa a mesma resolução)
    re: float = 500.0
    pr: float = 6.0
    darcy: float = 1e-3  # Da = K / W^2 do núcleo
    scenario: str = "perda_resfriamento"
    loop_dt: float = 4.0  # aquecimento adimensional no circuito à potência nominal (Q = 1/loop_dt)
    t0_s: float = 10.0  # tempo físico desde o desligamento no início (s)
    t_ref_s: float = 30.0  # segundos físicos por unidade de t* (ver physical_scales)
    t_op_s: float = 1.0e7  # tempo de operação antes do desligamento (s)
    cfl: float = 2.0  # Courant do passo implícito
    dt_max: float = 0.5
    n_outer: int = 20
    tol_outer: float = 1e-4
    geometry: PoolGeometry = field(default_factory=PoolGeometry)


@dataclass
class PoolCase:
    solver: SimplecSolver
    cfg: PoolConfig
    core: np.ndarray
    suction: np.ndarray
    inlet: np.ndarray
    power_nominal: float  # potência adimensional nominal (= 1)
    geometry: PoolGeometry

    def power_fraction(self, t: float) -> float:
        if self.cfg.scenario == "operacao":
            return 1.0
        c = self.cfg
        return float(way_wigner(c.t0_s + t * c.t_ref_s, c.t_op_s))


def build_pool(cfg: PoolConfig | None = None) -> PoolCase:
    cfg = cfg or PoolConfig()
    if cfg.scenario not in SCENARIOS:
        raise ValueError(f"cenário inválido: {cfg.scenario}; use {SCENARIOS}")
    geo = cfg.geometry
    ny = int(round(cfg.nx * geo.height / geo.width))
    g = Grid.generate(cfg.nx, ny, geo.width, geo.height, name=f"piscina_{cfg.nx}x{ny}")
    nu = 1.0 / cfg.re
    alpha = 1.0 / (cfg.re * cfg.pr)
    s = SimplecSolver(g, nu=nu, alpha=alpha, buoyancy=1.0, contornos={"superior": Simetria()},
                      cfl=cfg.cfl, dt=cfg.dt_max, n_outer=cfg.n_outer, tol_outer=cfg.tol_outer,
                      energy=True)
    x, y = g.xc, g.yc
    A = g.cell_area

    # núcleo: fonte de calor uniforme e arrasto de Darcy nas faces internas a ele
    core = geo.core.contains(x, y)
    power = 1.0  # potência nominal adimensional
    s.q[core] = power / (core.sum() * A)
    D = nu / cfg.darcy
    s.drag_u = D * (core[:-1, :] & core[1:, :])
    s.drag_v = D * (core[:, :-1] & core[:, 1:])

    case = PoolCase(s, cfg, core, np.zeros_like(core), np.zeros_like(core), power, geo)
    if cfg.scenario != "operacao":
        s.q_time = case.power_fraction

    # circuito de resfriamento
    if cfg.scenario != "perda_resfriamento" and geo.suction is not None and geo.inlet is not None:
        suc = geo.suction.contains(x, y)
        inl = geo.inlet.contains(x, y)
        if suc.sum() == 0 or inl.sum() == 0:
            raise ValueError("Malha grossa demais: tomada ou retorno sem células.")
        Q = power / cfg.loop_dt  # vazão: aquecimento loop_dt à potência nominal
        s.s[inl] = Q / (inl.sum() * A)
        s.s[suc] = -Q / (suc.sum() * A)
        s.T_in = 0.0
        # jato de retorno: fonte de massa com quantidade de movimento,
        # velocidade = Q / altura do bocal, na direção dada
        h_in = geo.inlet.y1 - geo.inlet.y0
        ux, uy = (Q / h_in) * np.asarray(geo.inlet_direction)
        s.u_in[inl], s.v_in[inl] = ux, uy
        case.suction, case.inlet = suc, inl

    s.finalize()
    return case


# ------------------------------------------------------------------ escalas físicas
def physical_scales(width_m: float, power_per_depth_w_m: float, beta: float = 3.0e-4,
                    nu: float = 8.0e-7, alpha: float = 1.48e-7, rho_cp: float = 4.18e6,
                    g: float = 9.81) -> dict:
    """Converte dados físicos nas escalas do caso (informativo).

    ``power_per_depth_w_m``: potência do núcleo dividida pela sua extensão na
    direção perpendicular ao plano (W/m). Os valores padrão de propriedades são
    APROXIMADOS para água em torno de 30 °C; confira em tabelas.
    """
    U = (g * beta * power_per_depth_w_m / rho_cp) ** (1.0 / 3.0)
    return {
        "U [m/s]": U,
        "t_ref [s]": width_m / U,
        "dT_ref [K]": power_per_depth_w_m / (rho_cp * U * width_m),
        "Re": U * width_m / nu,
        "Pr": nu / alpha,
    }


# ------------------------------------------------------------------ diagnósticos
def pool_state(case: PoolCase) -> dict:
    s = case.solver
    T = s.T
    ny = T.shape[1]
    k = max(1, ny // 10)
    top, bottom = T[:, -k:].mean(), T[:, :k].mean()
    uc, vc = s.cell_velocity()
    return {
        "t": s.t,
        "fracao_potencia": case.power_fraction(s.t) if s.q_time else 1.0,
        "T_max": float(T.max()),
        "T_media": float(T.mean()),
        "T_topo": float(top),
        "T_fundo": float(bottom),
        "estratificacao": float(top - bottom),
        "T_nucleo_max": float(T[case.core].max()),
        "vel_max": float(np.hypot(uc, vc).max()),
    }


def energy_imbalance(case: PoolCase) -> float:
    """Maior erro, por passo, do balanço global de energia (relativo a P nominal)."""
    d = case.solver.diag
    E, t = np.array(d.energy), np.array(d.time)
    src = (np.array(d.q_volumetric) + np.array(d.q_channels) + np.array(d.q_inflow)
           + np.array(d.q_outflow) + np.array(d.q_walls))
    if len(E) < 2:
        return 0.0
    return float(np.abs(np.diff(E) / np.diff(t) - src[1:]).max() / case.power_nominal)


def save_state(case: PoolCase, path) -> None:
    s = case.solver
    np.savez_compressed(path, **s.get_state(), nx=case.cfg.nx)


def load_state(case: PoolCase, path, reset_time: bool = True) -> None:
    d = dict(np.load(path))
    s = case.solver
    if d["T"].shape != s.T.shape:
        raise ValueError(f"estado {path} tem malha diferente ({d['T'].shape} != {s.T.shape})")
    s.set_state(d)
    if reset_time:
        s.t = 0.0
