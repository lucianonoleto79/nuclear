"""Figuras de domínio com as condições de contorno (01_dominio.png de cada caso).

Cada figura tem o desenho do domínio (à esquerda), com as fronteiras numeradas, e
um quadro (à direita) com a condição de contorno de cada fronteira, as fontes e os
parâmetros adimensionais.
"""
from __future__ import annotations

import textwrap

import numpy as np


def _tag(ax, x, y, k, color="k"):
    ax.text(x, y, str(k), ha="center", va="center", fontsize=9, fontweight="bold", color="w",
            bbox=dict(boxstyle="circle,pad=0.25", fc=color, ec="none"), zorder=10)


def _panel(ax, items, params):
    ax.axis("off")
    y = 1.0
    ax.text(0, y, "Condições de contorno e fontes", fontsize=11, fontweight="bold", va="top")
    y -= 0.06
    for k, color, head, body in items:
        ax.text(0.0, y, str(k), fontsize=9, fontweight="bold", color="w", va="top",
                bbox=dict(boxstyle="circle,pad=0.25", fc=color, ec="none"))
        ax.text(0.07, y, head, fontsize=9, fontweight="bold", va="top")
        lines = textwrap.wrap(body, 62)
        ax.text(0.07, y - 0.035, "\n".join(lines), fontsize=8, va="top", color="0.2")
        y -= 0.05 + 0.032 * len(lines)
    y -= 0.02
    ax.text(0, y, "Parâmetros e método", fontsize=11, fontweight="bold", va="top")
    ax.text(0, y - 0.05, "\n".join(params), fontsize=8, va="top", family="monospace", color="0.15")


def _figure(figsize=(14, 7)):
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05])
    return fig, fig.add_subplot(gs[0]), fig.add_subplot(gs[1])


def _save(fig, fname, title):
    import matplotlib.pyplot as plt

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _gravity(ax, x, y, L):
    ax.annotate("", (x, y - L), (x, y), arrowprops=dict(arrowstyle="-|>", lw=1.8, color="k"))
    ax.text(x + 0.03 * L / 0.3, y - 0.5 * L, " g", fontsize=11, va="center")


# ===================================================================== cavidades
def plot_domain_lid(fname, re: float, n: int) -> None:
    from matplotlib.patches import FancyArrowPatch, Rectangle

    fig, ax, axp = _figure((13.5, 6.3))
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="#e8f1fa", ec="0.2", lw=3))
    ax.plot([0, 1], [1, 1], color="#c0392b", lw=5)
    for x in np.linspace(0.15, 0.85, 5):
        ax.add_patch(FancyArrowPatch((x - 0.07, 1.05), (x + 0.07, 1.05), arrowstyle="-|>",
                                     mutation_scale=14, color="#c0392b"))
    _tag(ax, 0.5, 1.12, 1, "#c0392b")
    _tag(ax, -0.06, 0.5, 2)
    _tag(ax, 1.06, 0.5, 2)
    _tag(ax, 0.5, -0.06, 2)
    ax.text(0.5, 0.5, f"Re = U L / ν = {re:g}\nfluido incompressível\nρ = 1, L = 1, U = 1",
            ha="center", va="center", fontsize=12, color="#2b5d8a")
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.15, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    items = [
        (1, "#c0392b", "Tampa (y = 1): Parede(ut = 1)", "u = 1, v = 0. Nó de u a dy/2 da parede: coeficiente "
         "de difusão 2ν dx/dy e valor conhecido levado ao termo fonte b."),
        (2, "k", "Paredes laterais e fundo: Parede()", "u = v = 0 (não deslizamento). Velocidade normal nula "
         "=> d = 0 na face, fluxo de massa nulo na equação de p'."),
    ]
    params = [
        f"malha: {n} x {n} volumes (mesh2d.structured_rect)",
        "pressão: dp'/dn = 0 nas paredes; nível de p fixado",
        "         numa célula (domínio fechado)",
        "condição inicial: fluido em repouso",
        "regime permanente: SIMPLEC até max(resíduos) < 1e-6",
        "convecção: upwind + correção adiada CDS (gamma = 1)",
        "alpha_u = 0,8   alpha_p = 1,0 (SIMPLEC)",
        "referência: Ghia, Ghia & Shin (1982)",
    ]
    _panel(axp, items, params)
    _save(fig, fname, f"Domínio e condições de contorno — cavidade com tampa deslizante, Re = {re:g}")


def plot_domain_heated(fname, ra: float, pr: float, n: int) -> None:
    from matplotlib.patches import Rectangle

    fig, ax, axp = _figure((13.5, 6.3))
    ax.add_patch(Rectangle((0, 0), 1, 1, fc="#f4f0f7", ec="0.2", lw=3))
    ax.plot([0, 0], [0, 1], color="#c0392b", lw=6)
    ax.plot([1, 1], [0, 1], color="#2471a3", lw=6)
    ax.plot([0, 1], [1, 1], color="0.5", lw=4, ls="--")
    ax.plot([0, 1], [0, 0], color="0.5", lw=4, ls="--")
    _tag(ax, -0.07, 0.5, 1, "#c0392b")
    _tag(ax, 1.07, 0.5, 2, "#2471a3")
    _tag(ax, 0.5, 1.07, 3, "0.4")
    _tag(ax, 0.5, -0.07, 3, "0.4")
    _gravity(ax, 0.85, 0.75, 0.3)
    ax.text(0.45, 0.5, f"Ra = {ra:.0e}\nPr = {pr:g}\nBoussinesq", ha="center", va="center", fontsize=12,
            color="#4a235a")
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.15, 1.15)
    ax.set_aspect("equal")
    ax.axis("off")
    items = [
        (1, "#c0392b", "Parede quente (x = 0)", "u = v = 0; Temperatura(T = +0,5): nó de T a dx/2 => "
         "coeficiente 2 alpha dy/dx com T da parede em b."),
        (2, "#2471a3", "Parede fria (x = 1)", "u = v = 0; Temperatura(T = -0,5)."),
        (3, "0.4", "Topo e fundo", "u = v = 0; Adiabatica(): fluxo de calor nulo (coeficiente de face 0)."),
    ]
    params = [
        f"malha: {n} x {n} volumes (mesh2d.structured_rect)",
        "escalas: L, alpha/L, T em [-0,5; 0,5]",
        "  => nu = Pr, alpha = 1, empuxo b = Ra Pr",
        "empuxo: b T (média de T nos volumes vizinhos) na face de v",
        "energia: upwind + correção adiada TVD (van Leer)",
        "regime permanente: SIMPLEC até max(resíduos) < 1e-6",
        "referência: de Vahl Davis (1983), Nu médio",
    ]
    _panel(axp, items, params)
    _save(fig, fname, f"Domínio e condições de contorno — cavidade aquecida, Ra = {ra:.0e}")


# ===================================================================== moderador
def plot_domain_moderator(fname, grid, geo, cfg) -> None:
    from matplotlib.patches import Rectangle

    fig, ax, axp = _figure((15, 7.2))
    ax.add_patch(Rectangle((grid.x0, grid.y0), grid.lx, grid.ly, fc="0.92", ec="gray", ls="--"))
    geo.plot_domain(ax)
    R = geo.radius
    _tag(ax, -0.72 * R, 0.72 * R, 1)
    c = geo.channels[len(geo.channels) // 2]
    _tag(ax, c.x + 0.09, c.y + 0.09, 2, "0.35")
    for nz in geo.inlets:
        _tag(ax, nz.region.x, nz.region.y - 0.14, 3, "b")
    _tag(ax, geo.outlet.x + 0.16, geo.outlet.y, 4, "g")
    _tag(ax, 0.0, 0.0, 5, "tab:orange")
    _tag(ax, grid.x0 + 0.05, grid.y0 + 0.05, 6, "gray")
    ax.set_xlim(grid.x0, grid.x0 + grid.lx)
    ax.set_ylim(grid.y0, grid.y0 + grid.ly)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=7, framealpha=0.9)
    q_in = cfg.nozzle_width
    items = [
        (1, "k", "Parede do tanque (r = R)", "não deslizamento: faces de u e v vizinhas a células sólidas "
         "fixadas em zero (parede em escada, d = 0); adiabática: faces térmicas fechadas."),
        (2, "0.35", f"Canais de refrigerante ({len(geo.channels)})", "sólidos (u = v = 0) que conduzem calor; "
         f"recebem {100 * cfg.channel_fraction:g}% da potência como fonte uniforme."),
        (3, "b", "Bocais de injeção (2)", f"fonte de massa Q = {q_in:g} por bocal (U_j = 1 x largura) com "
         f"quantidade de movimento na direção do jato ({cfg.jet_angle_deg:g}° da horizontal); T_in = 0."),
        (4, "g", "Saída (fundo)", f"sumidouro de massa -{2 * q_in:g}; o fluido sai levando a T local "
         "(termo -s_out T no aP da energia)."),
        (5, "tab:orange", "Núcleo (r < Rc)", f"{100 * (1 - cfg.channel_fraction):g}% da potência no "
         "moderador, perfil J0(2,405 r/Rc); potência total P = vazão (T* de saída = 1)."),
        (6, "gray", "Exterior do tanque", "células inativas: velocidade nula e fora do domínio térmico."),
    ]
    params = [
        f"Re = {cfg.re:g}   Pr = {cfg.pr:g}   Ri = {cfg.ri:g}",
        f"caixa {grid.lx:.3g} x {grid.ly:.3g}, malha {grid.nx} x {grid.ny} (mesh2d)",
        "g = -e_y; empuxo b = Ri na face de v",
        "transiente: Euler implícito, CFL = %g, dt <= %g" % (cfg.cfl, cfg.dt_max),
        f"SIMPLEC: até {cfg.n_outer} iterações externas/passo, tol {cfg.tol_outer:g}",
        "p: uma célula de referência; dp'/dn = 0 nas paredes",
        "condição inicial: repouso, T* = 0",
    ]
    _panel(axp, items, params)
    _save(fig, fname, f"Domínio e condições de contorno — tanque moderador 2D (PHWR genérico): {geo.describe()}")


# ===================================================================== piscina
def plot_domain_pool(fname, grid, geo, cfg) -> None:
    from matplotlib.patches import Rectangle

    fig, ax, axp = _figure((13, 8))
    ax.add_patch(Rectangle((0, 0), geo.width, geo.height, fill=False, ec="k", lw=3))
    geo.plot_domain(ax)
    _tag(ax, -0.06, 1.0, 1)
    _tag(ax, geo.width + 0.06, 1.0, 1)
    _tag(ax, 0.5, -0.07, 1)
    _tag(ax, 0.5, geo.height + 0.07, 2, "b")
    c = geo.core
    _tag(ax, c.x1 + 0.07, 0.5 * (c.y0 + c.y1), 3, "tab:orange")
    loop = cfg.scenario != "perda_resfriamento"
    if geo.suction is not None:
        _tag(ax, geo.suction.x0 - 0.07, 0.5 * (geo.suction.y0 + geo.suction.y1), 4, "g" if loop else "0.6")
    if geo.inlet is not None:
        _tag(ax, geo.inlet.x1 + 0.08, geo.inlet.y1 + 0.06, 5, "b" if loop else "0.6")
    ax.set_xlim(-0.15, geo.width + 0.15)
    ax.set_ylim(-0.15, geo.height + 0.15)
    ax.set_aspect("equal")
    ax.legend(loc="center", fontsize=7, framealpha=0.9, bbox_to_anchor=(0.5, 0.62))
    Q = 1.0 / cfg.loop_dt
    h_in = geo.inlet.y1 - geo.inlet.y0 if geo.inlet is not None else 1.0
    items = [
        (1, "k", "Paredes laterais e fundo", "Parede(): u = v = 0; Adiabatica()."),
        (2, "b", "Superfície livre (topo)", "Simetria(): v = 0 e tensão tangencial nula (du/dy = 0); "
         "Adiabatica()."),
        (3, "tab:orange", "Núcleo (meio poroso)", f"arrasto de Darcy -(nu/K) u, Da = {cfg.darcy:g} "
         "(implícito no aP); fonte de calor uniforme de potência 1 x fator do cenário."),
        (4, "g" if loop else "0.6", "Tomada do circuito", f"sumidouro de massa -Q, Q = {Q:g} (leva a T local)"
         + ("" if loop else " — DESLIGADA neste cenário")),
        (5, "b" if loop else "0.6", "Retorno do circuito", f"fonte de massa +Q a T_in = 0 com quantidade de "
         f"movimento horizontal, u_in = Q/h = {Q / h_in:.3g}" + ("" if loop else " — DESLIGADO neste cenário")),
    ]
    params = [
        f"cenário: {cfg.scenario}",
        f"Re = {cfg.re:g}   Pr = {cfg.pr:g}   empuxo b = 1 (escala de pluma)",
        f"malha {grid.nx} x {grid.ny} (mesh2d), dx = dy = {grid.dx:.4g}",
        "potência: " + ("nominal constante" if cfg.scenario == "operacao" else
                        f"decaimento Way-Wigner, t0 = {cfg.t0_s:g} s, {cfg.t_ref_s:g} s por t*"),
        "transiente: Euler implícito, CFL = %g, dt <= %g" % (cfg.cfl, cfg.dt_max),
        "condição inicial: repouso, T* = 0 (ou estado lido)",
    ]
    _panel(axp, items, params)
    _save(fig, fname, f"Domínio e condições de contorno — piscina de reator tipo TRIGA ({cfg.scenario})")
