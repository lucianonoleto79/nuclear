"""Solver 2D de volumes finitos SIMPLEC com energia e Boussinesq.

Mesma formulação do solver de volumes finitos do projeto fvm-cfd
(``fvm-cfd/python/cavity.py``), generalizada para os problemas nucleares.

Equações (forma adimensional genérica; quem escolhe as escalas são os casos),
escritas para um volume de controle V de superfície S:

    d/dt ∫_V u dV + ∮_S u (u·n) dS = -∮_S p n dS + ∮_S nu grad(u)·n dS
                                     + ∫_V [ b T e_y - D u + s_in (u_in - u) ] dV
    ∮_S u·n dS = ∫_V s dV                         (s: fonte(+)/sumidouro(-) de massa)
    d/dt ∫_V T dV + ∮_S T (u·n) dS = ∮_S alpha grad(T)·n dS
                                     + ∫_V [ q + s_in T_in - s_out T + H (T_ch - T) ] dV

Discretização (Patankar, 1980; Versteeg & Malalasekera, 2007):

* malha cartesiana uniforme DESENCONTRADA gerada por ``mesh2d``: p e T nos
  centros dos volumes, u nas faces verticais e v nas horizontais (Harlow & Welch);
* cada equação vira  aP phi_P = sum(a_nb phi_nb) + b  em cada volume;
* convecção: upwind implícito + correção adiada (Khosla & Rubin, 1974) para
  diferenças centrais no momento (parâmetro gamma) e para o esquema TVD de
  van Leer na energia (limitado, sem oscilações);
* difusão: diferenças centrais; parede a meia célula do nó => coeficiente 2D;
* tempo: Euler implícito (aP += V/dt, b += V/dt phi^n) ou regime permanente;
* acoplamento pressão-velocidade: SIMPLEC (Van Doormaal & Raithby, 1984), com
  sub-relaxação alpha_u no momento, d = A_f / (aP/alpha_u - sum a_nb) e equação
  de correção de pressão p' com o desbalanço de massa (incluindo as fontes s);
* sólidos (exterior do tanque, canais): faces de velocidade vizinhas a uma
  célula sólida são fixadas em zero (d = 0 => fluxo de massa nulo);
* bocais: fontes de massa com quantidade de movimento (s_in, u_in);
* sistemas lineares: solver esparso direto (SuperLU via scipy), como no fvm-cfd.

Arranjo dos arrays (índice [i, j], i em x, j em y), igual ao de cavity.py:
    p, T : (nx,   ny)
    u    : (nx+1, ny)     u[0] e u[nx] nas paredes esquerda/direita
    v    : (nx,   ny+1)   v[:, 0] e v[:, ny] nas paredes inferior/superior
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage

from .grid import Grid

SIDES = ("esquerda", "direita", "inferior", "superior")


# ============================================================== condições de contorno
@dataclass(frozen=True)
class Parede:
    """Não deslizamento; ``ut`` = velocidade tangencial da parede (tampa móvel).

    Nas paredes inferior/superior ``ut`` é a velocidade em x; nas laterais, em y.
    """

    ut: float = 0.0


@dataclass(frozen=True)
class Simetria:
    """Deslizamento livre (superfície livre plana): velocidade normal nula e
    tensão tangencial nula (d u_t / d n = 0)."""


@dataclass(frozen=True)
class Temperatura:
    """Temperatura prescrita (Dirichlet)."""

    T: float


@dataclass(frozen=True)
class Adiabatica:
    """Fluxo de calor nulo (Neumann homogêneo)."""


def five_point_matrix(aP, aE, aW, aN, aS):
    """Matriz esparsa de  aP phi_P - aE phi_E - aW phi_W - aN phi_N - aS phi_S,
    com incógnitas ordenadas k = i*nj + j (vizinho N = k+1, vizinho E = k+nj).
    Coeficientes que apontam para fora do domínio devem ser nulos.
    (Copiada de fvm-cfd/python/cavity.py.)"""
    ni, nj = aP.shape
    n = ni * nj
    diags = [aP.ravel(), -aE.ravel()[:-nj], -aW.ravel()[nj:], -aN.ravel()[:-1], -aS.ravel()[1:]]
    return sp.diags(diags, [0, nj, -nj, 1, -1], shape=(n, n), format="csc")


def _solve(aP, aE, aW, aN, aS, b):
    """Solução direta (SuperLU), como em fvm-cfd/python/cavity.py."""
    return spla.spsolve(five_point_matrix(aP, aE, aW, aN, aS), b.ravel()).reshape(aP.shape)


class LinearSolvers:
    """Sistemas lineares das equações discretizadas.

    * ``'direto'``: SuperLU em todas as equações (como o cavity.py do fvm-cfd).
    * ``'iterativo'`` (padrão): momento e energia por BiCGSTAB com pré-condicionador de
      Jacobi (matrizes de diagonal dominante); correção de pressão p' por gradiente
      conjugado pré-condicionado com a fatoração LU de uma matriz p' recente, refeita
      a cada passo de tempo (ou a cada ``refresh`` iterações no regime permanente).
      Como a matriz de p' muda pouco entre iterações, o CG converge em poucas
      iterações e o custo cai várias vezes na malha 128 x 128.
    """

    def __init__(self, mode: str = "iterativo", rtol: float = 1e-10, refresh: int = 25):
        if mode not in ("direto", "iterativo"):
            raise ValueError("linear deve ser 'direto' ou 'iterativo'")
        self.mode, self.rtol, self.refresh = mode, rtol, refresh
        self._lu = None
        self._age = 0
        self.stale = True

    def momentum(self, aP, aE, aW, aN, aS, b, x0, rtol=None):
        if self.mode == "direto":
            return _solve(aP, aE, aW, aN, aS, b)
        A = five_point_matrix(aP, aE, aW, aN, aS)
        dinv = 1.0 / aP.ravel()
        M = spla.LinearOperator(A.shape, matvec=lambda r: dinv * r)
        x, info = spla.bicgstab(A, b.ravel(), x0=x0.ravel(), rtol=rtol or self.rtol, atol=0.0, M=M,
                                 maxiter=2000)
        if info != 0:
            x = spla.spsolve(A, b.ravel())
        return x.reshape(aP.shape)

    def pressure(self, aP, aE, aW, aN, aS, b):
        if self.mode == "direto":
            return _solve(aP, aE, aW, aN, aS, b)
        A = five_point_matrix(aP, aE, aW, aN, aS)
        if self._lu is None or self.stale or self._age >= self.refresh:
            self._lu = spla.splu(A.tocsc())
            self._age, self.stale = 0, False
            return self._lu.solve(b.ravel()).reshape(aP.shape)
        self._age += 1
        M = spla.LinearOperator(A.shape, matvec=self._lu.solve)
        x, info = spla.cg(A, b.ravel(), rtol=self.rtol, atol=0.0, M=M, maxiter=500)
        if info != 0:
            self._lu = spla.splu(A.tocsc())
            self._age = 0
            x = self._lu.solve(b.ravel())
        return x.reshape(aP.shape)


def _van_leer(r):
    return (r + np.abs(r)) / (1.0 + np.abs(r))


def _tvd_correction(phi: np.ndarray, F: np.ndarray, axis: int) -> np.ndarray:
    """Fluxo de correção adiada F (phi_f^TVD - phi_f^UDS) nas faces internas ao longo de ``axis``.

    ``F`` tem a forma das faces internas (n-1 na direção ``axis``). Fora do domínio o
    valor é repetido (gradiente nulo), o que reduz o esquema a upwind na borda.
    """
    pad = [(0, 0), (0, 0)]
    pad[axis] = (1, 1)
    q = np.pad(phi, pad, mode="edge")
    n = phi.shape[axis]
    tk = lambda a, s, e: np.take(a, np.arange(s, e), axis=axis)  # noqa: E731
    L, R = tk(phi, 0, n - 1), tk(phi, 1, n)
    LL, RR = tk(q, 0, n - 1), tk(q, 3, n + 2)
    pos = F >= 0
    U = np.where(pos, L, R)
    D = np.where(pos, R, L)
    UU = np.where(pos, LL, RR)
    den = D - U
    safe = np.where(np.abs(den) > 1e-30, den, 1.0)
    r = np.where(np.abs(den) > 1e-30, (U - UU) / safe, 0.0)
    return F * 0.5 * _van_leer(r) * den


@dataclass
class Diagnostics:
    """Grandezas por PASSO DE TEMPO (no modo permanente, por iteração)."""

    time: list = field(default_factory=list)
    energy: list = field(default_factory=list)
    q_volumetric: list = field(default_factory=list)
    q_channels: list = field(default_factory=list)
    q_inflow: list = field(default_factory=list)
    q_outflow: list = field(default_factory=list)
    q_walls: list = field(default_factory=list)
    max_div: list = field(default_factory=list)
    outer_iterations: list = field(default_factory=list)
    # resíduos normalizados da última iteração externa de cada passo
    res_u: list = field(default_factory=list)
    res_v: list = field(default_factory=list)
    res_m: list = field(default_factory=list)
    res_T: list = field(default_factory=list)


class SimplecSolver:
    """Volumes finitos SIMPLEC em malha desencontrada (ver docstring do módulo)."""

    def __init__(
        self,
        grid: Grid,
        nu: float,
        alpha: float = 0.0,
        buoyancy: float = 0.0,
        contornos: dict | None = None,
        termicos: dict | None = None,
        dt: float | None = None,
        cfl: float | None = None,
        alpha_u: float = 0.8,
        alpha_p: float = 1.0,
        alpha_T: float = 1.0,
        gamma: float = 1.0,
        energy_scheme: str = "vanleer",
        n_outer: int = 30,
        tol_outer: float = 1e-4,
        u_ref: float = 1.0,
        T_ref: float = 1.0,
        energy: bool | None = None,
        linear: str = "iterativo",
    ) -> None:
        self.g = grid
        self.nu, self.alpha, self.buoyancy = nu, alpha, buoyancy
        self.bc = {k: Parede() for k in SIDES}
        self.bc.update(contornos or {})
        self.tbc = {k: Adiabatica() for k in SIDES}
        self.tbc.update(termicos or {})
        for k in list(self.bc) + list(self.tbc):
            if k not in SIDES:
                raise ValueError(f"lado desconhecido: {k}; use {SIDES}")
        self.dt, self.cfl = dt, cfl
        self.alpha_u, self.alpha_p, self.alpha_T, self.gamma = alpha_u, alpha_p, alpha_T, gamma
        if energy_scheme not in ("vanleer", "cds", "upwind"):
            raise ValueError("energy_scheme deve ser 'vanleer', 'cds' ou 'upwind'")
        self.energy_scheme = energy_scheme
        self.n_outer, self.tol_outer = n_outer, tol_outer
        self.u_ref, self.T_ref = u_ref, T_ref
        self._energy_flag = energy
        self.lin = LinearSolvers(linear)

        g = grid
        nx, ny = g.nx, g.ny
        self.u, self.v = g.zeros_u(), g.zeros_v()
        self.p, self.T = g.zeros_p(), g.zeros_p()
        self.dU, self.dV = g.zeros_u(), g.zeros_v()
        self.t = 0.0
        self.iter = 0  # iterações externas (SIMPLEC) acumuladas
        self.nstep = 0  # passos de tempo
        self.converged = False

        # --- termos opcionais, forma (nx, ny)
        self.solid = np.zeros((nx, ny), bool)  # velocidade nula (sólido)
        self.insulated = np.zeros((nx, ny), bool)  # fora do domínio térmico
        self.q = np.zeros((nx, ny))  # fonte volumétrica de calor
        self.q_time = None  # fator temporal: q_efetivo = q * q_time(t)
        self.s = np.zeros((nx, ny))  # fonte(+)/sumidouro(-) de massa
        self.T_in = 0.0  # temperatura do fluido injetado (s > 0)
        self.u_in = np.zeros((nx, ny))  # velocidade do fluido injetado (s > 0)
        self.v_in = np.zeros((nx, ny))
        self.H = np.zeros((nx, ny))  # troca de calor com canais
        self.T_ch = 0.0
        # arrasto de Darcy (meio poroso) nas faces internas: -D u
        self.drag_u = np.zeros((nx - 1, ny))
        self.drag_v = np.zeros((nx, ny - 1))

        self.diag = Diagnostics()
        # histórico por iteração externa: (iter, passo, t, res_u, res_v, res_m, res_T)
        self.history: list[tuple] = []
        self.last: dict = {}
        self._ready = False

    # ================================================================ preparação
    def finalize(self) -> None:
        g = self.g
        solid, ins = self.solid, self.insulated
        # faces de velocidade fixadas em zero: vizinhas a uma célula sólida
        self.fixed_u = solid[:-1, :] | solid[1:, :]
        self.fixed_v = solid[:, :-1] | solid[:, 1:]
        # máscaras térmicas de face (0 = adiabática e impermeável), incluindo as bordas
        mx = np.ones((g.nx + 1, g.ny))
        mx[1:-1] = ~(ins[:-1] | ins[1:])
        mx[0], mx[-1] = ~ins[0], ~ins[-1]
        my = np.ones((g.nx, g.ny + 1))
        my[:, 1:-1] = ~(ins[:, :-1] | ins[:, 1:])
        my[:, 0], my[:, -1] = ~ins[:, 0], ~ins[:, -1]
        self.mx, self.my = mx, my
        # regiões de fluido conexas: uma célula de referência de pressão em cada
        lab, n = ndimage.label(~solid)
        self.regions = lab
        self.pin = []
        for k in range(1, n + 1):
            m = lab == k
            if abs(self.s[m].sum()) > 1e-10 * max(1.0, np.abs(self.s).sum()):
                raise ValueError("A soma das fontes de massa deve ser zero em cada região de fluido.")
            self.pin.append(np.unravel_index(np.argmax(m), m.shape))
        if self._energy_flag is None:
            self._energy_flag = bool(
                self.alpha > 0 and (self.buoyancy != 0 or np.any(self.q)
                                    or any(isinstance(b, Temperatura) for b in self.tbc.values()))
            )
        self.solve_energy = self._energy_flag
        self._ready = True

    # ================================================================ momento x
    def _faces_source(self, sv: np.ndarray, axis: int) -> np.ndarray:
        return 0.5 * (sv[:-1, :] + sv[1:, :]) if axis == 0 else 0.5 * (sv[:, :-1] + sv[:, 1:])

    def solve_u(self, dt: float | None) -> float:
        g = self.g
        u, v, p = self.u, self.v, self.p
        dx, dy, gam = g.dx, g.dy, self.gamma
        V = dx * dy
        De, Dn = self.nu * dy / dx, self.nu * dx / dy
        bot, top = self.bc["inferior"], self.bc["superior"]

        uP, uE, uW = u[1:-1], u[2:], u[:-2]  # faces interiores (nx-1, ny)
        Fe = 0.5 * (uP + uE) * dy
        Fw = 0.5 * (uW + uP) * dy
        Fn = 0.5 * (v[:-1, 1:] + v[1:, 1:]) * dx
        Fs = 0.5 * (v[:-1, :-1] + v[1:, :-1]) * dx
        uN = np.empty_like(uP)
        uS = np.empty_like(uP)
        uN[:, :-1], uS[:, 1:] = uP[:, 1:], uP[:, :-1]
        uN[:, -1] = top.ut if isinstance(top, Parede) else 0.0
        uS[:, 0] = bot.ut if isinstance(bot, Parede) else 0.0
        # difusão: vizinho N/S que é parede (sólido ou borda) fica a dy/2 => 2 Dn
        DN = np.where(np.pad(self.fixed_u[:, 1:], ((0, 0), (0, 1))), 2 * Dn, Dn)
        DS = np.where(np.pad(self.fixed_u[:, :-1], ((0, 0), (1, 0))), 2 * Dn, Dn)
        DN[:, -1] = 2 * Dn if isinstance(top, Parede) else 0.0
        DS[:, 0] = 2 * Dn if isinstance(bot, Parede) else 0.0

        aE = De + np.maximum(-Fe, 0)
        aW = De + np.maximum(Fw, 0)
        aN = DN + np.maximum(-Fn, 0)
        aS = DS + np.maximum(Fs, 0)
        s_in = np.maximum(self.s, 0)
        sout_f = self._faces_source(np.maximum(-self.s, 0), 0)
        ap0 = aE + aW + aN + aS + np.maximum(Fe - Fw + Fn - Fs + sout_f * V, 0) + self.drag_u * V
        b = (p[:-1] - p[1:]) * dy + self._faces_source(s_in * self.u_in, 0) * V
        if dt is not None:
            ap0 = ap0 + V / dt
            b = b + V / dt * self._u_old[1:-1]
        # correção adiada: F (phi_CDS - phi_UDS) em cada face
        dc = (Fe * (0.5 * (uP + uE) - np.where(Fe > 0, uP, uE))
              - Fw * (0.5 * (uW + uP) - np.where(Fw > 0, uW, uP))
              + Fn * (0.5 * (uP + uN) - np.where(Fn > 0, uP, uN))
              - Fs * (0.5 * (uS + uP) - np.where(Fs > 0, uS, uP)))
        b = b - gam * dc
        return self._finish_momentum(ap0, aE, aW, aN, aS, b, uP, uE, uW, uN, uS,
                                     self.fixed_u, axis=0, area=dy, target=u[1:-1], dstore=self.dU[1:-1])

    # ================================================================ momento y
    def solve_v(self, dt: float | None) -> float:
        g = self.g
        u, v, p = self.u, self.v, self.p
        dx, dy, gam = g.dx, g.dy, self.gamma
        V = dx * dy
        De, Dn = self.nu * dy / dx, self.nu * dx / dy
        lft, rgt = self.bc["esquerda"], self.bc["direita"]

        vP, vN, vS = v[:, 1:-1], v[:, 2:], v[:, :-2]  # faces interiores (nx, ny-1)
        Fn = 0.5 * (vP + vN) * dx
        Fs = 0.5 * (vS + vP) * dx
        Fe = 0.5 * (u[1:, :-1] + u[1:, 1:]) * dy
        Fw = 0.5 * (u[:-1, :-1] + u[:-1, 1:]) * dy
        vE = np.empty_like(vP)
        vW = np.empty_like(vP)
        vE[:-1], vW[1:] = vP[1:], vP[:-1]
        vE[-1] = rgt.ut if isinstance(rgt, Parede) else 0.0
        vW[0] = lft.ut if isinstance(lft, Parede) else 0.0
        DE = np.where(np.pad(self.fixed_v[1:], ((0, 1), (0, 0))), 2 * De, De)
        DW = np.where(np.pad(self.fixed_v[:-1], ((1, 0), (0, 0))), 2 * De, De)
        DE[-1] = 2 * De if isinstance(rgt, Parede) else 0.0
        DW[0] = 2 * De if isinstance(lft, Parede) else 0.0

        aE = DE + np.maximum(-Fe, 0)
        aW = DW + np.maximum(Fw, 0)
        aN = Dn + np.maximum(-Fn, 0)
        aS = Dn + np.maximum(Fs, 0)
        s_in = np.maximum(self.s, 0)
        sout_f = self._faces_source(np.maximum(-self.s, 0), 1)
        ap0 = aE + aW + aN + aS + np.maximum(Fe - Fw + Fn - Fs + sout_f * V, 0) + self.drag_v * V
        b = (p[:, :-1] - p[:, 1:]) * dx + self._faces_source(s_in * self.v_in, 1) * V
        if self.buoyancy:
            b = b + self.buoyancy * 0.5 * (self.T[:, :-1] + self.T[:, 1:]) * V
        if dt is not None:
            ap0 = ap0 + V / dt
            b = b + V / dt * self._v_old[:, 1:-1]
        dc = (Fe * (0.5 * (vP + vE) - np.where(Fe > 0, vP, vE))
              - Fw * (0.5 * (vW + vP) - np.where(Fw > 0, vW, vP))
              + Fn * (0.5 * (vP + vN) - np.where(Fn > 0, vP, vN))
              - Fs * (0.5 * (vS + vP) - np.where(Fs > 0, vS, vP)))
        b = b - gam * dc
        return self._finish_momentum(ap0, aE, aW, aN, aS, b, vP, vE, vW, vN, vS,
                                     self.fixed_v, axis=1, area=dx, target=v[:, 1:-1], dstore=self.dV[:, 1:-1])

    def _finish_momentum(self, ap0, aE, aW, aN, aS, b, P, E, W, N, S, fixed, axis, area, target, dstore):
        """Resíduo, sub-relaxação, coeficiente d do SIMPLEC e solução do sistema."""
        act = ~fixed
        r = ap0 * P - (aE * E + aW * W + aN * N + aS * S) - b
        res = np.abs(r[act]).sum() / max(np.abs(ap0[act]).sum() * self.u_ref, 1e-30)
        # sub-relaxação (Patankar) + SIMPLEC
        aPr = ap0 / self.alpha_u
        b = b + (1 - self.alpha_u) * aPr * P
        sum_nb = aE + aW + aN + aS
        d = area / np.maximum(aPr - sum_nb, 1e-3 * aPr)
        # valores conhecidos fora das incógnitas (paredes da caixa) vão para b
        if axis == 0:
            b[-1] += aE[-1] * E[-1]
            b[0] += aW[0] * W[0]
            b[:, -1] += aN[:, -1] * N[:, -1]
            b[:, 0] += aS[:, 0] * S[:, 0]
        else:
            b[:, -1] += aN[:, -1] * N[:, -1]
            b[:, 0] += aS[:, 0] * S[:, 0]
            b[-1] += aE[-1] * E[-1]
            b[0] += aW[0] * W[0]
        aE, aW, aN, aS = aE.copy(), aW.copy(), aN.copy(), aS.copy()
        aE[-1] = aW[0] = 0.0
        aN[:, -1] = aS[:, 0] = 0.0
        # faces fixas (sólido): linha identidade com valor zero, d = 0
        aPr = np.where(fixed, 1.0, aPr)
        b = np.where(fixed, 0.0, b)
        for c in (aE, aW, aN, aS):
            c[fixed] = 0.0
        d = np.where(fixed, 0.0, d)
        dstore[...] = d
        target[...] = self.lin.momentum(aPr, aE, aW, aN, aS, b, P)
        return float(res)

    # ================================================================ pressão
    def correct_pressure(self) -> float:
        g = self.g
        u, v, dx, dy = self.u, self.v, g.dx, g.dy
        aE = self.dU[1:] * dy  # d = 0 nas paredes e faces fixas => coeficiente nulo
        aW = self.dU[:-1] * dy
        aN = self.dV[:, 1:] * dx
        aS = self.dV[:, :-1] * dx
        aP = aE + aW + aN + aS
        b = (u[:-1] - u[1:]) * dy + (v[:, :-1] - v[:, 1:]) * dx + self.s * dx * dy
        fluid = ~self.solid
        mass = np.abs(b[fluid]).sum()
        # uma célula de referência por região (Neumann puro); sólidos: identidade
        aP, b = aP.copy(), b.copy()
        aE, aW, aN, aS = aE.copy(), aW.copy(), aN.copy(), aS.copy()
        fix = self.solid.copy()
        for ij in self.pin:
            fix[ij] = True
        aP[fix] = 1.0
        b[fix] = 0.0
        for c in (aE, aW, aN, aS):
            c[fix] = 0.0
        # matriz simétrica: vizinhos da célula de referência (p' = 0) também perdem o acoplamento
        for i, j in self.pin:
            if i > 0:
                aE[i - 1, j] = 0.0
            if i < g.nx - 1:
                aW[i + 1, j] = 0.0
            if j > 0:
                aN[i, j - 1] = 0.0
            if j < g.ny - 1:
                aS[i, j + 1] = 0.0
        pc = self.lin.pressure(aP, aE, aW, aN, aS, b)
        u[1:-1] += self.dU[1:-1] * (pc[:-1] - pc[1:])
        v[:, 1:-1] += self.dV[:, 1:-1] * (pc[:, :-1] - pc[:, 1:])
        self.p += self.alpha_p * pc
        for k in range(1, self.regions.max() + 1):
            m = self.regions == k
            self.p[m] -= self.p[m].mean()
        self.p[self.solid] = 0.0
        return float(mass / (self.u_ref * max(g.lx, g.ly)))

    # ================================================================ energia
    def _energy_terms(self):
        """Coeficientes da equação da energia (convecção upwind + difusão central)."""
        g = self.g
        dx, dy = g.dx, g.dy
        Fx = self.u * dy * self.mx  # (nx+1, ny), positivo para +x
        Fy = self.v * dx * self.my  # (nx, ny+1)
        Dx = self.alpha * dy / dx * self.mx
        Dy = self.alpha * dx / dy * self.my
        # bordas: Dirichlet => nó de parede a meia célula (2D); adiabática => 0
        Tw = {}
        for side, sl, D in (("esquerda", (0,), Dx), ("direita", (-1,), Dx),
                            ("inferior", (slice(None), 0), Dy), ("superior", (slice(None), -1), Dy)):
            bc = self.tbc[side]
            if isinstance(bc, Temperatura):
                D[sl] *= 2.0
                Tw[side] = bc.T
            else:
                D[sl] = 0.0
                Tw[side] = 0.0
        aE = np.zeros_like(self.T)
        aW, aN, aS = aE.copy(), aE.copy(), aE.copy()
        aE[:-1] = Dx[1:-1] + np.maximum(-Fx[1:-1], 0)
        aW[1:] = Dx[1:-1] + np.maximum(Fx[1:-1], 0)
        aN[:, :-1] = Dy[:, 1:-1] + np.maximum(-Fy[:, 1:-1], 0)
        aS[:, 1:] = Dy[:, 1:-1] + np.maximum(Fy[:, 1:-1], 0)
        # aP convectivo = soma dos fluxos que saem (forma conservativa exata)
        aPc = (np.maximum(Fx[1:], 0) + np.maximum(-Fx[:-1], 0)
               + np.maximum(Fy[:, 1:], 0) + np.maximum(-Fy[:, :-1], 0))
        aP = (Dx[1:] + Dx[:-1] + Dy[:, 1:] + Dy[:, :-1]) + aPc
        return Fx, Fy, Dx, Dy, Tw, aE, aW, aN, aS, aP

    def solve_T(self, dt: float | None) -> float:
        g = self.g
        V = g.cell_area
        T = self.T
        Fx, Fy, Dx, Dy, Tw, aE, aW, aN, aS, aP = self._energy_terms()
        q = self.q if self.q_time is None else self.q * self.q_time(self.t + (dt or 0.0))
        s_in, s_out = np.maximum(self.s, 0), np.maximum(-self.s, 0)
        aP = aP + (s_out + self.H) * V
        b = (q + s_in * self.T_in + self.H * self.T_ch) * V
        b = b.copy()
        # paredes de temperatura prescrita
        b[0] += Dx[0] * Tw["esquerda"]
        b[-1] += Dx[-1] * Tw["direita"]
        b[:, 0] += Dy[:, 0] * Tw["inferior"]
        b[:, -1] += Dy[:, -1] * Tw["superior"]
        if dt is not None:
            aP = aP + V / dt
            b = b + V / dt * self._T_old
        # correção adiada (fluxos de face => conservação exata)
        if self.energy_scheme != "upwind":
            if self.energy_scheme == "vanleer":
                cx = _tvd_correction(T, Fx[1:-1], 0)
                cy = _tvd_correction(T, Fy[:, 1:-1], 1)
            else:
                TL, TR = T[:-1], T[1:]
                fx = Fx[1:-1]
                cx = fx * (0.5 * (TL + TR) - np.where(fx > 0, TL, TR))
                TB, TT = T[:, :-1], T[:, 1:]
                fy = Fy[:, 1:-1]
                cy = fy * (0.5 * (TB + TT) - np.where(fy > 0, TB, TT))
            div = np.zeros_like(T)
            div[:-1] += cx
            div[1:] -= cx
            div[:, :-1] += cy
            div[:, 1:] -= cy
            b = b - div
        act = ~self.insulated
        TE = np.zeros_like(T); TE[:-1] = T[1:]
        TW_ = np.zeros_like(T); TW_[1:] = T[:-1]
        TN = np.zeros_like(T); TN[:, :-1] = T[:, 1:]
        TS = np.zeros_like(T); TS[:, 1:] = T[:, :-1]
        r = aP * T - (aE * TE + aW * TW_ + aN * TN + aS * TS) - b
        res = np.abs(r[act]).sum() / max(np.abs(aP[act]).sum() * self.T_ref, 1e-30)
        aPr = aP / self.alpha_T
        b = b + (1 - self.alpha_T) * aPr * T
        ins = self.insulated
        aPr = np.where(ins, 1.0, aPr)
        b = np.where(ins, T, b)
        for c in (aE, aW, aN, aS):
            c[ins] = 0.0
        # tolerância apertada: o balanço global de energia fecha no arredondamento
        self.T = self.lin.momentum(aPr, aE, aW, aN, aS, b, T, rtol=1e-13)
        self._energy_cache = (Dx, Dy, Tw, q)
        return float(res)

    # ================================================================ laço externo
    def iterate(self, dt: float | None = None) -> dict:
        """Uma iteração externa SIMPLEC: u*, v*, p', correção, T."""
        if not self._ready:
            self.finalize()
        ru = self.solve_u(dt)
        rv = self.solve_v(dt)
        rm = self.correct_pressure()
        rT = self.solve_T(dt) if self.solve_energy else 0.0
        self.iter += 1
        self.last = {"x-mom": ru, "y-mom": rv, "continuidade": rm, "energia": rT}
        self.history.append((self.iter, self.nstep, self.t + (dt or 0.0), ru, rv, rm, rT))
        return self.last

    def _store_old(self) -> None:
        self._u_old, self._v_old, self._T_old = self.u.copy(), self.v.copy(), self.T.copy()

    def compute_dt(self) -> float:
        if self.cfl is None:
            if self.dt is None:
                raise ValueError("defina dt ou cfl para o modo transiente")
            return self.dt
        g = self.g
        umax = max(np.abs(self.u).max(), np.abs(self.v).max(), 1e-3 * self.u_ref)
        dt = self.cfl * min(g.dx, g.dy) / umax
        return min(dt, self.dt) if self.dt is not None else dt

    def step(self, dt: float | None = None, callback=None) -> float:
        """Um passo de tempo (Euler implícito) com iterações externas até tol_outer."""
        if not self._ready:
            self.finalize()
        dt = self.compute_dt() if dt is None else dt
        self._store_old()
        self.lin.stale = True  # nova fatoração de p' a cada passo de tempo
        k = 0
        for k in range(1, self.n_outer + 1):
            res = self.iterate(dt)
            if callback is not None:
                callback(self)
            if max(res.values()) < self.tol_outer:
                break
        self.t += dt
        self.nstep += 1
        self._record(dt, k)
        return dt

    def _record(self, dt: float | None, n_it: int) -> None:
        g = self.g
        V = g.cell_area
        d = self.diag
        T = self.T
        ok = ~self.insulated
        d.time.append(self.t)
        d.energy.append(float(T[ok].sum() * V))
        d.max_div.append(float(np.abs(self.divergence() - self.s)[~self.solid].max()))
        d.outer_iterations.append(n_it)
        for key, lst in (("x-mom", d.res_u), ("y-mom", d.res_v), ("continuidade", d.res_m),
                         ("energia", d.res_T)):
            lst.append(self.last.get(key, 0.0))
        if not self.solve_energy:
            for lst in (d.q_volumetric, d.q_channels, d.q_inflow, d.q_outflow, d.q_walls):
                lst.append(0.0)
            return
        Dx, Dy, Tw, q = self._energy_cache
        s_in, s_out = np.maximum(self.s, 0), np.maximum(-self.s, 0)
        d.q_volumetric.append(float((q * ok).sum() * V))
        d.q_channels.append(float((self.H * (self.T_ch - T) * ok).sum() * V))
        d.q_inflow.append(float((s_in * self.T_in * ok).sum() * V))
        d.q_outflow.append(float((-s_out * T * ok).sum() * V))
        qw = ((Dx[0] * (Tw["esquerda"] - T[0])).sum() + (Dx[-1] * (Tw["direita"] - T[-1])).sum()
              + (Dy[:, 0] * (Tw["inferior"] - T[:, 0])).sum() + (Dy[:, -1] * (Tw["superior"] - T[:, -1])).sum())
        d.q_walls.append(float(qw))

    # ================================================================ execução
    def run(self, t_end: float, max_steps: int = 10_000_000, callback=None, step_callback=None) -> None:
        """Transiente até ``t_end``. ``callback(solver)`` a cada iteração externa,
        ``step_callback(solver)`` a cada passo de tempo."""
        n = 0
        while self.t < t_end - 1e-12 and n < max_steps:
            dt = min(self.compute_dt(), t_end - self.t)
            self.step(dt, callback)
            n += 1
            if step_callback is not None:
                step_callback(self)

    def run_steady(self, max_iter: int = 20000, tol: float = 1e-6, callback=None) -> bool:
        """Regime permanente: itera o SIMPLEC (sem termo transiente) até max(resíduos) < tol."""
        if not self._ready:
            self.finalize()
        self.converged = False
        t0 = time.time()
        for _ in range(max_iter):
            res = self.iterate(None)
            if callback is not None:
                callback(self)
            if self.iter > 10 and max(res.values()) < tol:
                self.converged = True
                break
        self.wall_time = time.time() - t0
        self._record(None, self.iter)
        return self.converged

    # ================================================================ utilidades
    def divergence(self) -> np.ndarray:
        g = self.g
        return (self.u[1:] - self.u[:-1]) / g.dx + (self.v[:, 1:] - self.v[:, :-1]) / g.dy

    def cell_velocity(self) -> tuple[np.ndarray, np.ndarray]:
        """Velocidades interpoladas nos centros dos volumes, forma (nx, ny)."""
        return 0.5 * (self.u[1:] + self.u[:-1]), 0.5 * (self.v[:, 1:] + self.v[:, :-1])

    def stream_function(self) -> np.ndarray:
        """psi nos nós (nx+1, ny+1), psi = 0 na parede esquerda/inferior; dpsi/dy = u."""
        g = self.g
        psi = np.zeros((g.nx + 1, g.ny + 1))
        psi[:, 1:] = np.cumsum(self.u * g.dy, axis=1)
        return psi

    def get_state(self) -> dict:
        return {"u": self.u, "v": self.v, "p": self.p, "T": self.T, "t": self.t}

    def set_state(self, d) -> None:
        for k in ("u", "v", "p", "T"):
            if np.shape(d[k]) != getattr(self, k).shape:
                raise ValueError(f"estado com malha diferente em {k}: {np.shape(d[k])} != {getattr(self, k).shape}")
            getattr(self, k)[...] = d[k]
        self.t = float(d["t"]) if "t" in d else self.t

    # ================================================================ checkpoint
    _CK_FIELDS = ("u", "v", "p", "T", "dU", "dV")

    def checkpoint(self) -> dict:
        """Tudo o que muda durante a simulação, para retomar exatamente do mesmo ponto.

        Deve ser chamado entre passos de tempo (o passo seguinte recomeça de u, v, p, T)."""
        from dataclasses import asdict

        return {"campos": {k: getattr(self, k).copy() for k in self._CK_FIELDS},
                "t": self.t, "iter": self.iter, "nstep": self.nstep,
                "diag": asdict(self.diag), "history": list(self.history)}

    def restore(self, ck: dict) -> None:
        for k in self._CK_FIELDS:
            a = ck["campos"][k]
            if a.shape != getattr(self, k).shape:
                raise ValueError(f"checkpoint com malha diferente em {k}: {a.shape} != {getattr(self, k).shape}")
            getattr(self, k)[...] = a
        self.t, self.iter, self.nstep = float(ck["t"]), int(ck["iter"]), int(ck["nstep"])
        self.diag = Diagnostics(**{k: list(v) for k, v in ck["diag"].items()})
        self.history = list(ck["history"])
        if self.history:
            h = self.history[-1]
            self.last = dict(zip(("x-mom", "y-mom", "continuidade", "energia"), h[3:]))
        if not self._ready:
            self.finalize()

    def describe(self) -> str:
        mode = "permanente" if (self.dt is None and self.cfl is None) else (
            "transiente, Euler implícito, " + (f"CFL = {self.cfl:g}" if self.cfl else f"dt = {self.dt:g}"))
        return (f"SIMPLEC (volumes finitos, malha desencontrada {self.g.nx}x{self.g.ny}); {mode}; "
                f"nu = {self.nu:.4g}, alpha = {self.alpha:.4g}, empuxo = {self.buoyancy:.4g}; "
                f"alpha_u = {self.alpha_u:g}, alpha_p = {self.alpha_p:g}, alpha_T = {self.alpha_T:g}, "
                f"gamma(CDS) = {self.gamma:g}, energia: {self.energy_scheme}")
