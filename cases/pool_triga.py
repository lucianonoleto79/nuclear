"""Proposta 2: piscina de reator de pesquisa (tipo TRIGA) em 2D, solver SIMPLEC.

Fluxo (saída em results/pool_<cenário>_n<n>/): (1) domínio e condições de contorno ->
(2) malha mesh2d com estatísticas e métricas -> (3) aprovação do usuário ->
(4) simulação com log e curva de convergência -> (5) resultados.

Exemplos:
    python cases/pool_triga.py --mesh-only
    python cases/pool_triga.py --scenario operacao --t-end 150 --yes
    python cases/pool_triga.py --scenario perda_resfriamento --initial results/pool_operacao_n64/estado.npz --t-end 150 --yes
    python cases/pool_triga.py --scenario desligamento --initial results/pool_operacao_n64/estado.npz --t-end 150 --yes

Pausar e retomar: a simulação grava results/<caso>/checkpoint.pkl ao fim de cada um
dos 200 blocos de tempo. Para pausar, crie o arquivo results/<caso>/PARAR (o caso grava
o checkpoint e sai) ou interrompa (Ctrl+C / desligar): perde-se no máximo o bloco em
andamento. Para retomar:  python cases/pool_triga.py --scenario operacao --resume
(os demais parâmetros são lidos do checkpoint).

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

from nuclear_cfd.casefiles import CaseDir, SimulationPaused, banner, utf8_console  # noqa: E402
from nuclear_cfd.figures import plot_domain_pool  # noqa: E402
from nuclear_cfd.mesh import approve_mesh, build_cut_cells, mesh2d_report, plot_mesh_report  # noqa: E402
from nuclear_cfd.monitor import ConvergenceMonitor  # noqa: E402
from nuclear_cfd.pool import (  # noqa: E402
    SCENARIOS, PoolConfig, build_pool, energy_imbalance, load_state, pool_state, save_state,
)


def mesh_step(cfg: PoolConfig, cd: CaseDir, show: bool):
    def build(n: int):
        cfg.nx = n
        case = build_pool(cfg)
        g = case.solver.g
        plot_domain_pool(cd.dominio, g, case.geometry, cfg)
        print(f"  figura: {cd.dominio}")
        print("Malha do gerador mesh2d:")
        mesh2d_report(g, cd)
        rep = build_cut_cells(g, case.geometry)
        plot_mesh_report(rep, cd.malha, cd.geometria, show=show)
        rep.figures = [cd.dominio, cd.malha, cd.qualidade, cd.geometria]
        return rep

    return build


def simulate(case, t_end: float, n_snap: int = 200, monitor=None, n_profiles: int = 6,
             cd: CaseDir | None = None, resume: dict | None = None, ck_extra: dict | None = None):
    """Transiente em ``n_snap`` blocos. Com ``cd``, grava o checkpoint no fim de cada bloco
    e pausa (``SimulationPaused``) se existir o arquivo PARAR."""
    s = case.solver
    hist, profiles = [], []
    k0 = 0
    if resume is not None:
        s.restore(resume["solver"])
        hist, profiles, k0 = list(resume["historico"]), list(resume["perfis"]), resume["bloco"] + 1
        if monitor is not None:
            monitor.resume(s, resume.get("tempo_s", 0.0))
    prof_times = set(np.linspace(0, n_snap, n_profiles).round().astype(int).tolist())
    t_start = resume["t_inicio"] if resume is not None else s.t
    chunk = (t_end - t_start) / n_snap
    for k in range(k0, n_snap + 1):
        if k:
            s.run(min(t_start + k * chunk, t_end), callback=monitor)
        hist.append(pool_state(case))
        if k in prof_times:
            profiles.append((s.t, s.T.mean(axis=0).copy()))
        if k and k % 20 == 0:
            h = hist[-1]
            print(f"  t* = {s.t:7.1f}  passos = {s.nstep:6d}  iterações = {s.iter:7d}  "
                  f"T*max = {h['T_max']:.3f}  T*média = {h['T_media']:.3f}  estratificação = {h['estratificacao']:.3f}")
        if cd is not None and k < n_snap:
            cd.write_checkpoint({"solver": s.checkpoint(), "historico": hist, "perfis": profiles, "bloco": k,
                                 "t_inicio": t_start, "tempo_s": monitor.elapsed() if monitor else 0.0}
                                | (ck_extra or {}))
            if cd.stop_requested():
                cd.parar.unlink()
                if monitor is not None:
                    monitor.pause()
                print(f"PAUSADO em t* = {s.t:.4g} (passo {s.nstep}, iteração {s.iter}); "
                      f"checkpoint: {cd.checkpoint}")
                raise SimulationPaused
    if monitor is not None:
        monitor.close()
    return hist, profiles


def plot_results(case, hist, profiles, fname, title):
    import matplotlib.pyplot as plt

    s = case.solver
    g = s.g
    x, y = g.xc[:, 0], g.yc[0, :]
    T = s.T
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
    utf8_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="perda_resfriamento", choices=SCENARIOS)
    ap.add_argument("--n", type=int, default=64, help="células na largura (altura proporcional)")
    ap.add_argument("--re", type=float, default=500.0, help="Reynolds da pluma, U W / nu")
    ap.add_argument("--pr", type=float, default=6.0)
    ap.add_argument("--darcy", type=float, default=1e-3, help="número de Darcy do núcleo, K/W^2")
    ap.add_argument("--loop-dt", type=float, default=4.0,
                    help="aquecimento adimensional no circuito à potência nominal (vazão Q = 1/loop-dt)")
    ap.add_argument("--t-end", type=float, default=150.0)
    ap.add_argument("--cfl", type=float, default=2.0, help="Courant do passo implícito")
    ap.add_argument("--t0-s", type=float, default=10.0, help="tempo desde o desligamento no início (s)")
    ap.add_argument("--t-ref-s", type=float, default=30.0, help="segundos físicos por unidade de t*")
    ap.add_argument("--t-op-s", type=float, default=1.0e7, help="tempo de operação antes do desligamento (s)")
    ap.add_argument("--initial", help="arquivo .npz com o estado inicial (ex.: fim da operação)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--yes", action="store_true", help="aprova domínio e malha sem perguntar")
    ap.add_argument("--mesh-only", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true",
                    help="retoma do checkpoint.pkl da pasta do caso (pausa ou interrupção)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    if not a.live:
        import matplotlib
        matplotlib.use("Agg")

    cd = CaseDir(out, f"pool_{a.scenario}_n{a.n}")
    ck = None
    if a.resume:
        if cd.checkpoint.exists():
            ck = cd.read_checkpoint()
            keep = {"resume", "out", "live", "log_every", "yes"}
            for k, v in ck["argumentos"].items():
                if k not in keep:
                    setattr(a, k, v)
        else:
            print(f"Sem checkpoint em {cd.path}: começando do início.")
    args = {k: v for k, v in vars(a).items()}
    cfg = PoolConfig(nx=a.n, re=a.re, pr=a.pr, darcy=a.darcy, scenario=a.scenario, loop_dt=a.loop_dt,
                     t0_s=a.t0_s, t_ref_s=a.t_ref_s, t_op_s=a.t_op_s, cfl=a.cfl)
    with cd.logging("a" if ck is not None else "w"):
        if ck is None:
            banner("ETAPAS 1 e 2: domínio, condições de contorno e malha")
            n_ok, _ = approve_mesh(mesh_step(cfg, cd, a.live), a.n, auto_yes=a.yes or a.mesh_only)
            if a.mesh_only:
                return
            if n_ok is None:
                sys.exit(1)
            cfg.nx = n_ok

        case = build_pool(cfg)
        if a.initial and ck is None:
            load_state(case, a.initial)
            print(f"Estado inicial lido de {a.initial}")
        if ck is not None:
            banner(f"ETAPA 3 (RETOMADA de {ck['gravado_em']}): cenário = {cfg.scenario}, Re = {cfg.re:g}, "
                   f"Pr = {cfg.pr:g}, malha {cfg.nx}x{case.solver.g.ny}, "
                   f"t* = {ck['solver']['t']:.4g}..{a.t_end:g}")
        else:
            banner(f"ETAPA 3: simulação  cenário = {cfg.scenario}, Re = {cfg.re:g}, Pr = {cfg.pr:g}, "
                   f"malha {cfg.nx}x{case.solver.g.ny}, t* = 0..{a.t_end:g}")
        mon = ConvergenceMonitor(cd.residuos, cd.convergencia, f"piscina ({cfg.scenario}), {cfg.nx}x{case.solver.g.ny}",
                                 tol=cfg.tol_outer, every=a.log_every, live=a.live)
        resume_cmd = f"python cases/pool_triga.py --scenario {cfg.scenario} --n {cfg.nx} --resume"
        try:
            hist, profiles = simulate(case, a.t_end, monitor=mon, cd=cd, resume=ck,
                                      ck_extra={"argumentos": args})
        except SimulationPaused:
            print(f"Para retomar: {resume_cmd}")
            sys.exit(3)
        except KeyboardInterrupt:
            print(f"INTERROMPIDO. Retome do último checkpoint com: {resume_cmd}")
            sys.exit(130)

        print("ETAPA 4: resultados")
        s = case.solver
        final = hist[-1] | {"desbalanco_energia_max/potencia": energy_imbalance(case),
                            "cenario": cfg.scenario, "Re": cfg.re, "Pr": cfg.pr, "nx": cfg.nx,
                            "loop_dt": cfg.loop_dt, "passos": s.nstep, "iteracoes": s.iter,
                            "iteracoes_por_passo": float(np.mean(s.diag.outer_iterations)),
                            "estado_inicial": a.initial}
        for k, v in final.items():
            print(f"    {k}: {v:.4g}" if isinstance(v, float) else f"    {k}: {v}")
        plot_results(case, hist, profiles, cd.resultado,
                     f"Piscina 2D — {cfg.scenario}, Re = {cfg.re:g}, Pr = {cfg.pr:g}, t* = {s.t:.0f}")
        cd.save_json({"final": final, "historico": hist})
        save_state(case, cd.estado)
        print(f"    estado final salvo em {cd.estado}")
        cd.finish_run()
        cd.announce()


if __name__ == "__main__":
    main()
