"""Proposta 2: piscina de reator de pesquisa (tipo TRIGA) em 2D.

Fluxo: (1) domínio e malha com métricas -> (2) aprovação do usuário ->
(3) simulação com log de resíduos e curva de convergência -> (4) resultados.

Exemplos:
    python cases/pool_triga.py --mesh-only
    python cases/pool_triga.py --scenario operacao --t-end 300 --save-state results/pool_operacao.npz
    python cases/pool_triga.py --scenario perda_resfriamento --initial results/pool_operacao.npz --t-end 600
    python cases/pool_triga.py --scenario desligamento --t-ref-s 5 --t-end 600 --yes

ATENÇÃO: Re real da pluma de uma piscina de reator é ordens de grandeza maior e o
escoamento é turbulento e 3D. Este caso é qualitativo (pluma, estratificação,
transiente de decaimento).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from nuclear_cfd.mesh import approve_mesh, build_cut_cells, plot_mesh_report  # noqa: E402
from nuclear_cfd.monitor import ConvergenceMonitor  # noqa: E402
from nuclear_cfd.pool import (  # noqa: E402
    SCENARIOS, PoolConfig, build_pool, energy_imbalance, load_state, pool_state, save_state,
)


def mesh_step(cfg: PoolConfig, out: pathlib.Path, show: bool):
    def build(n: int):
        cfg.nx = n
        case = build_pool(cfg)
        rep = build_cut_cells(case.solver.g, case.geometry)
        plot_mesh_report(rep, out, prefix=f"pool_mesh_n{n}", show=show)
        return rep

    return build


def simulate(case, t_end: float, n_snap: int = 200, monitor=None, n_profiles: int = 6):
    s = case.solver
    hist, profiles = [], []
    prof_times = set(np.linspace(0, n_snap, n_profiles).round().astype(int).tolist())
    chunk = t_end / n_snap
    for k in range(n_snap + 1):
        if k:
            s.run(min(s.t + chunk, t_end), callback=monitor)
        hist.append(pool_state(case))
        if k in prof_times:
            profiles.append((s.t, s.T[1:-1, 1:-1].mean(axis=0).copy()))
    if monitor is not None:
        monitor.close()
    return hist, profiles


def plot_results(case, hist, profiles, fname, title):
    import matplotlib.pyplot as plt

    s = case.solver
    g = s.g
    x, y = g.xc[:, 0], g.yc[0, :]
    T = s.T[1:-1, 1:-1]
    uc, vc = s.cell_velocity()
    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.1, 0.9])
    ax = fig.add_subplot(gs[:, 0])
    cf = ax.pcolormesh(np.arange(g.nx + 1) * g.dx, np.arange(g.ny + 1) * g.dy, T.T, cmap="inferno",
                       shading="flat")
    ax.streamplot(x, y, uc.T, vc.T, color="w", linewidth=0.5, density=1.2, arrowsize=0.6)
    c = case.geometry.core
    ax.add_patch(plt.Rectangle((c.x0, c.y0), c.x1 - c.x0, c.y1 - c.y0, fill=False, ec="c", lw=1.2))
    ax.set_aspect("equal")
    ax.set_title("T* e linhas de corrente")
    fig.colorbar(cf, ax=ax, label="T*", shrink=0.8)

    t = np.array([h["t"] for h in hist])
    ax2 = fig.add_subplot(gs[0, 1])
    for key, lab in (("T_max", "T* máx"), ("T_topo", "T* topo (10% sup.)"), ("T_media", "T* média"),
                     ("T_fundo", "T* fundo (10% inf.)")):
        ax2.plot(t, [h[key] for h in hist], label=lab)
    ax2.set_xlabel("t*")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.set_title("Históricos de temperatura")
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.plot(t, [h["fracao_potencia"] for h in hist], "k")
    ax3.set_xlabel("t*")
    ax3.set_ylabel("P / P nominal")
    ax3.grid(alpha=0.3)
    ax3.set_title("Potência no núcleo")

    ax4 = fig.add_subplot(gs[:, 2])
    for tp, prof in profiles:
        ax4.plot(prof, y, label=f"t* = {tp:.0f}")
    ax4.axhspan(c.y0, c.y1, color="orange", alpha=0.2, label="núcleo")
    ax4.set_xlabel("T* médio na horizontal")
    ax4.set_ylabel("altura y/W")
    ax4.legend(fontsize=8)
    ax4.grid(alpha=0.3)
    ax4.set_title("Estratificação")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="perda_resfriamento", choices=SCENARIOS)
    ap.add_argument("--n", type=int, default=64, help="células na largura (altura proporcional)")
    ap.add_argument("--re", type=float, default=500.0, help="Reynolds da pluma, U W / nu")
    ap.add_argument("--pr", type=float, default=6.0)
    ap.add_argument("--darcy", type=float, default=1e-3, help="número de Darcy do núcleo, K/W^2")
    ap.add_argument("--loop-dt", type=float, default=1.0,
                    help="aquecimento adimensional no circuito à potência nominal")
    ap.add_argument("--t-end", type=float, default=600.0)
    ap.add_argument("--t0-s", type=float, default=10.0, help="tempo desde o desligamento no início (s)")
    ap.add_argument("--t-ref-s", type=float, default=30.0, help="segundos físicos por unidade de t*")
    ap.add_argument("--t-op-s", type=float, default=1.0e7, help="tempo de operação antes do desligamento (s)")
    ap.add_argument("--initial", help="arquivo .npz com o estado inicial (ex.: fim da operação)")
    ap.add_argument("--save-state", help="grava o estado final em .npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--yes", action="store_true", help="aprova domínio e malha sem perguntar")
    ap.add_argument("--mesh-only", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--log-every", type=int, default=500)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    if not a.live:
        import matplotlib
        matplotlib.use("Agg")

    cfg = PoolConfig(nx=a.n, re=a.re, pr=a.pr, darcy=a.darcy, scenario=a.scenario, loop_dt=a.loop_dt,
                     t0_s=a.t0_s, t_ref_s=a.t_ref_s, t_op_s=a.t_op_s)
    print("=" * 60)
    print("ETAPA 1: domínio e malha")
    print("=" * 60)
    n_ok, _ = approve_mesh(mesh_step(cfg, out, a.live), a.n, auto_yes=a.yes or a.mesh_only)
    if a.mesh_only:
        return
    if n_ok is None:
        sys.exit(1)
    cfg.nx = n_ok

    case = build_pool(cfg)
    if a.initial:
        load_state(case, a.initial)
        print(f"Estado inicial lido de {a.initial}")
    name = f"pool_{cfg.scenario}_n{cfg.nx}"
    print("=" * 60)
    print(f"ETAPA 2: simulação  cenário = {cfg.scenario}, Re = {cfg.re:g}, Pr = {cfg.pr:g}, "
          f"malha {cfg.nx}x{case.solver.g.ny}")
    print("=" * 60)
    mon = ConvergenceMonitor(name, out, every=a.log_every, plot_every=5 * a.log_every, live=a.live)
    hist, profiles = simulate(case, a.t_end, monitor=mon)

    print("ETAPA 3: resultados")
    final = hist[-1] | {"desbalanco_energia_max/potencia": energy_imbalance(case),
                        "cenario": cfg.scenario, "Re": cfg.re, "Pr": cfg.pr, "nx": cfg.nx}
    for k, v in final.items():
        print(f"    {k}: {v:.4g}" if isinstance(v, float) else f"    {k}: {v}")
    fname = out / f"{name}.png"
    plot_results(case, hist, profiles, fname,
                 f"Piscina 2D — {cfg.scenario}, Re = {cfg.re:g}, Pr = {cfg.pr:g}, t* = {case.solver.t:.0f}")
    print(f"    figura: {fname}")
    (out / f"{name}.json").write_text(json.dumps({"final": final, "historico": hist}, indent=1))
    if a.save_state:
        save_state(case, a.save_state)
        print(f"    estado salvo em {a.save_state}")


if __name__ == "__main__":
    main()
