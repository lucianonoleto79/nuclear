"""Solver 2D incompressível (passo fracionado de Chorin) com energia e Boussinesq.

Equações (forma adimensional genérica; quem escolhe a escala são os casos):

    du/dt + (u . grad) u = -grad p + nu lap u + b T e_y - (chi/eta)(u - u_alvo)
    div u = s                                   (s: fonte/sumidouro de massa)
    dT/dt + div(u T) = div(alpha_f grad T) + q + s_in T_in - s_out T + H (T_ch - T)

* Advecção do momento: esquema híbrido central/donor-cell de Griebel et al.
  ("Numerical Simulation in Fluid Dynamics", SIAM 1998), parâmetro gamma.
* Energia em forma de fluxo (conservativa), com máscara de faces: faces com
  máscara 0 são adiabáticas e impermeáveis. Isso permite paredes curvas em
  "escada" (tanque circular) com balanço de energia exato.
* Sólidos (fora do tanque, tubos de calandria) por penalização de Brinkman,
  tratada de forma implícita.
* Difusão explícita; dt limitado por CFL e por difusão.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import Grid
from .poisson import PoissonSolver


@dataclass
class BoxBC:
    """Condições de contorno nas quatro paredes da caixa retangular.

    Velocidade: sempre não-deslizamento; ``u_top`` é a velocidade tangencial
    da parede superior (tampa móvel). Temperatura: ``None`` = adiabática,
    número = temperatura prescrita (Dirichlet).
    """

    u_top: float = 0.0
    free_slip_top: bool = False  # topo sem atrito (superfície livre plana)
    T_left: float | None = None
    T_right: float | None = None
    T_bottom: float | None = None
    T_top: float | None = None


@dataclass
class Diagnostics:
    time: list = field(default_factory=list)
    energy: list = field(default_factory=list)
    q_volumetric: list = field(default_factory=list)
    q_channels: list = field(default_factory=list)
    q_inflow: list = field(default_factory=list)
    q_outflow: list = field(default_factory=list)
    q_walls: list = field(default_factory=list)
    max_div: list = field(default_factory=list)
    residual: list = field(default_factory=list)  # max |dT/dt|
    # resíduos RMS de taxa de variação (para o monitor de convergência)
    res_u: list = field(default_factory=list)
    res_v: list = field(default_factory=list)
    res_T: list = field(default_factory=list)


def _rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(a**2))) if a.size else 0.0


class Solver:
    def __init__(
        self,
        grid: Grid,
        nu: float,
        alpha: float,
        buoyancy: float = 0.0,
        bc: BoxBC | None = None,
        cfl: float = 0.5,
        gamma_min: float = 0.0,
        eta: float = 1e-6,
    ) -> None:
        self.g = grid
        self.nu = nu
        self.alpha = alpha
        self.buoyancy = buoyancy
        self.bc = bc or BoxBC()
        self.cfl = cfl
        self.gamma_min = gamma_min
        self.eta = eta

        g = grid
        self.u = g.zeros_u()
        self.v = g.zeros_v()
        self.p = g.zeros_p()
        self.T = g.zeros_p()
        self.t = 0.0

        # --- termos opcionais (todos com forma (nx, ny) das células internas)
        self.solid = np.zeros((g.nx, g.ny), bool)  # velocidade penalizada a zero
        self.insulated = np.zeros((g.nx, g.ny), bool)  # fora do domínio térmico
        self.q = np.zeros((g.nx, g.ny))  # fonte volumétrica de calor
        self.s = np.zeros((g.nx, g.ny))  # fonte(+)/sumidouro(-) de massa
        self.T_in = 0.0  # temperatura do fluido injetado onde s > 0
        self.H = np.zeros((g.nx, g.ny))  # coef. de troca com canais
        self.T_ch = 0.0  # temperatura dos canais
        # alvo de velocidade em células penalizadas (ex.: bocais de injeção)
        self.chi_u_extra = np.zeros((g.nx - 1, g.ny))
        self.chi_v_extra = np.zeros((g.nx, g.ny - 1))
        self.u_target = np.zeros((g.nx - 1, g.ny))
        self.v_target = np.zeros((g.nx, g.ny - 1))
        # arrasto de Darcy (meio poroso), implícito: du/dt = -D u
        self.drag_u = np.zeros((g.nx - 1, g.ny))
        self.drag_v = np.zeros((g.nx, g.ny - 1))
        # fator temporal da fonte de calor: q_efetivo = q * q_time(t)
        self.q_time = None

        self.poisson: PoissonSolver | None = None
        self.diag = Diagnostics()
        self._ready = False

    # ------------------------------------------------------------------ setup
    def finalize(self) -> None:
        """Calcula máscaras de faces a partir de ``solid``/``insulated``."""
        g = self.g
        solid = self.solid
        # Faces internas de u (i = 1..nx-1) e v (j = 1..ny-1) penalizadas se
        # qualquer célula vizinha for sólida.
        self.chi_u = (solid[:-1, :] | solid[1:, :]).astype(float)
        self.chi_v = (solid[:, :-1] | solid[:, 1:]).astype(float)
        # Faces fechadas (paredes em escada): fluxo de massa exatamente nulo
        self.open_u = self.chi_u == 0
        self.open_v = self.chi_v == 0
        self.poisson = PoissonSolver(g, self.open_u, self.open_v)
        # Máscaras de faces para a energia (inclui faces de contorno da caixa)
        ins = self.insulated
        mx = np.ones((g.nx + 1, g.ny))
        mx[1:-1, :] = ~(ins[:-1, :] | ins[1:, :])
        mx[0, :] = ~ins[0, :]
        mx[-1, :] = ~ins[-1, :]
        my = np.ones((g.nx, g.ny + 1))
        my[:, 1:-1] = ~(ins[:, :-1] | ins[:, 1:])
        my[:, 0] = ~ins[:, 0]
        my[:, -1] = ~ins[:, -1]
        self.mx, self.my = mx, my
        if abs(self.s.sum()) > 1e-10 * max(1.0, np.abs(self.s).sum()):
            raise ValueError("A soma das fontes de massa deve ser zero.")
        self._ready = True

    # -------------------------------------------------------------- contornos
    def apply_velocity_bc(self) -> None:
        u, v, bc = self.u, self.v, self.bc
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = -u[:, 1]
        u[:, -1] = u[:, -2] if bc.free_slip_top else 2.0 * bc.u_top - u[:, -2]
        v[:, 0] = 0.0
        v[:, -1] = 0.0
        v[0, :] = -v[1, :]
        v[-1, :] = -v[-2, :]

    def apply_temperature_bc(self) -> None:
        T, bc = self.T, self.bc
        T[0, :] = T[1, :] if bc.T_left is None else 2 * bc.T_left - T[1, :]
        T[-1, :] = T[-2, :] if bc.T_right is None else 2 * bc.T_right - T[-2, :]
        T[:, 0] = T[:, 1] if bc.T_bottom is None else 2 * bc.T_bottom - T[:, 1]
        T[:, -1] = T[:, -2] if bc.T_top is None else 2 * bc.T_top - T[:, -2]

    # ---------------------------------------------------------- passo de tempo
    def compute_dt(self) -> float:
        g = self.g
        umax = max(np.abs(self.u).max(), 1e-12)
        vmax = max(np.abs(self.v).max(), 1e-12)
        dt_adv = self.cfl * min(g.dx / umax, g.dy / vmax)
        k = max(self.nu, self.alpha)
        dt_diff = 0.8 * 0.5 / (k * (1 / g.dx**2 + 1 / g.dy**2))
        return min(dt_adv, dt_diff)

    def _gamma(self, dt: float) -> float:
        g = self.g
        c = max(np.abs(self.u).max() * dt / g.dx, np.abs(self.v).max() * dt / g.dy)
        return float(min(1.0, max(self.gamma_min, 1.2 * c)))

    def step(self, dt: float | None = None) -> float:
        if not self._ready:
            self.finalize()
        g = self.g
        nx, ny, dx, dy = g.nx, g.ny, g.dx, g.dy
        if dt is None:
            dt = self.compute_dt()
        gam = self._gamma(dt)
        self.apply_velocity_bc()
        self.apply_temperature_bc()
        u, v, T = self.u, self.v, self.T
        nu = self.nu

        # ---------------------------------------------------- momento em x
        uc = u[1:nx, 1:ny + 1]
        ue, uw = u[2:nx + 1, 1:ny + 1], u[0:nx - 1, 1:ny + 1]
        un, us = u[1:nx, 2:ny + 2], u[1:nx, 0:ny]
        lap_u = (ue - 2 * uc + uw) / dx**2 + (un - 2 * uc + us) / dy**2
        a_e, a_w = 0.5 * (uc + ue), 0.5 * (uw + uc)
        du2dx = (a_e**2 - a_w**2) / dx + gam / dx * (
            np.abs(a_e) * 0.5 * (uc - ue) - np.abs(a_w) * 0.5 * (uw - uc)
        )
        vn = 0.5 * (v[1:nx, 1:ny + 1] + v[2:nx + 1, 1:ny + 1])
        vs = 0.5 * (v[1:nx, 0:ny] + v[2:nx + 1, 0:ny])
        duvdy = (vn * 0.5 * (uc + un) - vs * 0.5 * (us + uc)) / dy + gam / dy * (
            np.abs(vn) * 0.5 * (uc - un) - np.abs(vs) * 0.5 * (us - uc)
        )
        F = uc + dt * (nu * lap_u - du2dx - duvdy)

        # ---------------------------------------------------- momento em y
        vc = v[1:nx + 1, 1:ny]
        ve, vw = v[2:nx + 2, 1:ny], v[0:nx, 1:ny]
        vN, vS = v[1:nx + 1, 2:ny + 1], v[1:nx + 1, 0:ny - 1]
        lap_v = (ve - 2 * vc + vw) / dx**2 + (vN - 2 * vc + vS) / dy**2
        b_n, b_s = 0.5 * (vc + vN), 0.5 * (vS + vc)
        dv2dy = (b_n**2 - b_s**2) / dy + gam / dy * (
            np.abs(b_n) * 0.5 * (vc - vN) - np.abs(b_s) * 0.5 * (vS - vc)
        )
        ue_ = 0.5 * (u[1:nx + 1, 1:ny] + u[1:nx + 1, 2:ny + 1])
        uw_ = 0.5 * (u[0:nx, 1:ny] + u[0:nx, 2:ny + 1])
        duvdx = (ue_ * 0.5 * (vc + ve) - uw_ * 0.5 * (vw + vc)) / dx + gam / dx * (
            np.abs(ue_) * 0.5 * (vc - ve) - np.abs(uw_) * 0.5 * (vw - vc)
        )
        Tface = 0.5 * (T[1:nx + 1, 1:ny] + T[1:nx + 1, 2:ny + 1])
        G = vc + dt * (nu * lap_v - dv2dy - duvdx + self.buoyancy * Tface)

        # ------------------------------------- penalização de Brinkman implícita
        k = dt / self.eta
        cu = np.maximum(self.chi_u, self.chi_u_extra)
        cv = np.maximum(self.chi_v, self.chi_v_extra)
        F = (F + k * self.chi_u_extra * self.u_target) / (1.0 + k * cu + dt * self.drag_u)
        G = (G + k * self.chi_v_extra * self.v_target) / (1.0 + k * cv + dt * self.drag_v)

        # ------------------------------------------------------------ energia
        Tn = self._energy_step(dt, gam)

        u_old = u[1:nx, 1:ny + 1].copy()
        v_old = v[1:nx + 1, 1:ny].copy()

        # ------------------------------------------------------------ projeção
        u[1:nx, 1:ny + 1] = F * self.open_u
        v[1:nx + 1, 1:ny] = G * self.open_v
        self.apply_velocity_bc()
        div = (u[1:, 1:-1] - u[:-1, 1:-1]) / dx + (v[1:-1, 1:] - v[1:-1, :-1]) / dy
        phi = self.poisson.solve((div - self.s) / dt)
        p = self.p
        p[1:-1, 1:-1] = phi
        p[0, :], p[-1, :], p[:, 0], p[:, -1] = p[1, :], p[-2, :], p[:, 1], p[:, -2]
        u[1:nx, 1:ny + 1] -= dt * (p[2:nx + 1, 1:ny + 1] - p[1:nx, 1:ny + 1]) / dx
        v[1:nx + 1, 1:ny] -= dt * (p[1:nx + 1, 2:ny + 1] - p[1:nx + 1, 1:ny]) / dy
        u[1:nx, 1:ny + 1] *= self.open_u
        v[1:nx + 1, 1:ny] *= self.open_v
        self.apply_velocity_bc()

        res = np.abs(Tn - T[1:-1, 1:-1]).max() / dt
        ok = ~self.insulated
        d_ = self.diag
        # faces com velocidade imposta (bocais) ficam fora do resíduo
        mu = self.open_u & (self.chi_u_extra == 0)
        mv = self.open_v & (self.chi_v_extra == 0)
        d_.res_u.append(_rms((u[1:nx, 1:ny + 1] - u_old)[mu]) / dt)
        d_.res_v.append(_rms((v[1:nx + 1, 1:ny] - v_old)[mv]) / dt)
        d_.res_T.append(_rms((Tn - T[1:-1, 1:-1])[ok]) / dt)
        T[1:-1, 1:-1] = Tn
        self.t += dt
        d = self.diag
        d.time.append(self.t)
        d.energy.append(T[1:-1, 1:-1][~self.insulated].sum() * g.cell_area)
        d.max_div.append(float(np.abs(self.divergence() - self.s)[~self.solid].max()))
        d.residual.append(float(res))
        return dt

    def _energy_step(self, dt: float, gam: float) -> np.ndarray:
        g = self.g
        nx, ny, dx, dy = g.nx, g.ny, g.dx, g.dy
        u, v, T, a = self.u, self.v, self.T, self.alpha
        # Fluxos nas faces x (i = 0..nx) e y (j = 0..ny)
        TL, TR = T[0:nx + 1, 1:ny + 1], T[1:nx + 2, 1:ny + 1]
        uf = u[:, 1:ny + 1]
        Fx = self.mx * (
            uf * (0.5 * (TL + TR) + gam * np.sign(uf) * 0.5 * (TL - TR))
            - a * (TR - TL) / dx
        )
        TB, TT = T[1:nx + 1, 0:ny + 1], T[1:nx + 1, 1:ny + 2]
        vf = v[1:nx + 1, :]
        Fy = self.my * (
            vf * (0.5 * (TB + TT) + gam * np.sign(vf) * 0.5 * (TB - TT))
            - a * (TT - TB) / dy
        )
        Tc = T[1:-1, 1:-1]
        divF = (Fx[1:, :] - Fx[:-1, :]) / dx + (Fy[:, 1:] - Fy[:, :-1]) / dy
        s_in = np.where(self.s > 0, self.s, 0.0)
        s_out = np.where(self.s < 0, -self.s, 0.0)
        src_in = s_in * self.T_in
        src_out = -s_out * Tc
        q = self.q if self.q_time is None else self.q * self.q_time(self.t)
        Tstar = Tc + dt * (-divF + q + src_in + src_out)
        # Troca com canais, implícita: dT/dt = H (T_ch - T)
        Tn = (Tstar + dt * self.H * self.T_ch) / (1.0 + dt * self.H)

        A = g.cell_area
        ok = ~self.insulated
        d = self.diag
        d.q_volumetric.append(float((q * ok).sum() * A))
        d.q_channels.append(float(((Tn - Tstar) / dt * ok).sum() * A))
        d.q_inflow.append(float((src_in * ok).sum() * A))
        d.q_outflow.append(float((src_out * ok).sum() * A))
        # fluxo líquido entrando pelas paredes da caixa
        qw = (Fx[0, :].sum() - Fx[-1, :].sum()) * dy + (Fy[:, 0].sum() - Fy[:, -1].sum()) * dx
        d.q_walls.append(float(qw))
        return Tn

    # ------------------------------------------------------------- utilidades
    def divergence(self) -> np.ndarray:
        g = self.g
        u, v = self.u, self.v
        return (u[1:, 1:-1] - u[:-1, 1:-1]) / g.dx + (v[1:-1, 1:] - v[1:-1, :-1]) / g.dy

    def cell_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """Velocidades interpoladas nos centros das células, forma (nx, ny)."""
        uc = 0.5 * (self.u[1:, 1:-1] + self.u[:-1, 1:-1])
        vc = 0.5 * (self.v[1:-1, 1:] + self.v[1:-1, :-1])
        return uc, vc

    def run(
        self,
        t_end: float,
        steady_tol: float | None = None,
        report_every: int = 0,
        max_steps: int = 10_000_000,
        callback=None,
    ) -> None:
        """Avança até ``t_end``. ``callback(solver)`` é chamado após cada passo."""
        n = 0
        while self.t < t_end - 1e-12 and n < max_steps:
            dt = min(self.compute_dt(), t_end - self.t)
            self.step(dt)
            n += 1
            if callback is not None:
                callback(self)
            if report_every and n % report_every == 0:
                print(
                    f"passo {n:7d}  t = {self.t:9.4f}  dt = {dt:.2e}  "
                    f"res(T) = {self.diag.residual[-1]:.2e}  "
                    f"max|div u - s| = {self.diag.max_div[-1]:.1e}"
                )
            if steady_tol is not None and n > 50:
                du = getattr(self, "_u_old", None)
                if n % 50 == 0:
                    if du is not None:
                        ch = max(
                            np.abs(self.u - du).max(), np.abs(self.T - self._T_old).max()
                        ) / (self.t - self._t_old)
                        if ch < steady_tol:
                            break
                    self._u_old, self._T_old, self._t_old = self.u.copy(), self.T.copy(), self.t
