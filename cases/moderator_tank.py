"""Proposta 1: tanque moderador de PHWR em 2D (laminar, Boussinesq).

Exemplos:
    python cases/moderator_tank.py --ri 1.0
    python cases/moderator_tank.py --sweep            # Ri = 0,1 / 1 / 10
    python cases/moderator_tank.py --grid-study       # malhas 96 / 128 / 160

ATENÇÃO: Re e Ra reais de um moderador de PHWR são várias ordens de grandeza
maiores e o escoamento é turbulento e 3D. Este caso é qualitativo: mostra os
regimes (jatos x empuxo), a posição de pontos quentes e o balanço de energia.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nuclear_cfd.moderator import ModeratorConfig, build_moderator, summary  # noqa: E402


def simulate(cfg: ModeratorConfig, t_end: float, verbose: bool = True):
    case = build_moderator(cfg)
    s = case.solver
    hist_t, hist_tmax, hist_tout = [], [], []
    w = np.where(case.outlet, -s.s, 0.0)
    chunk = t_end / 200
    while s.t < t_end - 1e-9:
        s.run(min(s.t + chunk, t_end))
        T = s.T[1:-1, 1:-1]
        hist_t.append(s.t)
        hist_tmax.append(T[case.fluid].max())
        hist_tout.append((T * w).sum() / w.sum())
        if verbose and len(hist_t) % 20 == 0:
            print(f"  t = {s.t:7.1f}  T*max = {hist_tmax[-1]:.3f}  T*saida = {hist_tout[-1]:.3f}")
    return case, np.array(hist_t), np.array(hist_tmax), np.array(hist_tout)


def plot(case, ht, htmax, htout, fname: pathlib.Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = case.solver
    g = s.g
    x, y = g.xc[:, 0], g.yc[0, :]
    T = np.ma.masked_where(~case.fluid, s.T[1:-1, 1:-1])
    uc, vc = s.cell_velocity()
    uc = np.where(case.fluid, uc, np.nan)
    vc = np.where(case.fluid, vc, np.nan)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    vmax = float(np.percentile(T.compressed(), 99.5))
    cf = ax.pcolormesh(
        g.x0 + np.arange(g.nx + 1) * g.dx, g.y0 + np.arange(g.ny + 1) * g.dy, T.T,
        cmap="inferno", vmin=0, vmax=vmax, shading="flat",
    )
    ax.streamplot(x, y, uc.T, vc.T, color="w", linewidth=0.5, density=1.4, arrowsize=0.6)
    ch = np.ma.masked_where(~case.channels, np.ones_like(T.data))
    ax.pcolormesh(
        g.x0 + np.arange(g.nx + 1) * g.dx, g.y0 + np.arange(g.ny + 1) * g.dy, ch.T,
        cmap="Greys", vmin=0, vmax=2, shading="flat",
    )
    for m, c in ((case.inlet, "cyan"), (case.outlet, "lime")):
        ax.contour(x, y, m.T.astype(float), [0.5], colors=c, linewidths=1.2)
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), "k", lw=1)
    ax.set_aspect("equal")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_title(title)
    fig.colorbar(cf, ax=ax, label="T* = (T - T_in) / dT_ref")

    ax2.plot(ht, htmax, label="T* máxima no moderador")
    ax2.plot(ht, htout, label="T* de mistura na saída")
    ax2.axhline(1.0, color="gray", ls="--", lw=0.8, label="T* saída em regime (=1)")
    ax2.set_xlabel("t* = t U_j / R")
    ax2.legend()
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ri", type=float, default=1.0)
    ap.add_argument("--re", type=float, default=200.0)
    ap.add_argument("--pr", type=float, default=3.0)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--t-end", type=float, default=150.0)
    ap.add_argument("--sweep", action="store_true", help="roda Ri = 0,1, 1 e 10")
    ap.add_argument("--grid-study", action="store_true", help="roda malhas 96, 128, 160")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)

    if a.sweep:
        runs = [dict(ri=ri, n=a.n) for ri in (0.1, 1.0, 10.0)]
    elif a.grid_study:
        runs = [dict(ri=a.ri, n=n) for n in (96, 128, 160)]
    else:
        runs = [dict(ri=a.ri, n=a.n)]

    results = []
    for r in runs:
        cfg = ModeratorConfig(n=r["n"], re=a.re, pr=a.pr, ri=r["ri"])
        print(f"Re = {cfg.re:g}, Pr = {cfg.pr:g}, Ri = {cfg.ri:g}, malha {cfg.n}x{cfg.n}")
        case, ht, htmax, htout = simulate(cfg, a.t_end)
        res = summary(case)
        # médias na janela final (o escoamento pode ser não-estacionário)
        k = max(1, len(ht) // 5)
        res.update(
            Ri=cfg.ri, n=cfg.n, Re=cfg.re, Pr=cfg.pr,
            T_max_media_janela_final=float(htmax[-k:].mean()),
            T_max_oscilacao_janela_final=float(htmax[-k:].max() - htmax[-k:].min()),
            T_saida_media_janela_final=float(htout[-k:].mean()),
        )
        results.append(res)
        for key, val in res.items():
            print(f"    {key}: {val:.4g}" if isinstance(val, float) else f"    {key}: {val}")
        fname = out / f"moderator_Ri{cfg.ri:g}_n{cfg.n}.png"
        plot(case, ht, htmax, htout, fname,
             f"Moderador 2D: Re={cfg.re:g}, Pr={cfg.pr:g}, Ri={cfg.ri:g}, t*={case.solver.t:.0f}")
        print(f"    figura: {fname}")
    (out / "moderator_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
