"""Proposta 1: tanque moderador de PHWR em 2D (laminar, Boussinesq), solver SIMPLEC.

Fluxo de execução (saída em results/moderator_Ri<Ri>_n<n>/):
    1. domínio e condições de contorno (01_dominio.png);
    2. malha do gerador mesh2d com estatísticas e métricas (02b) e a representação
       da parede curva por cut-cells (02_malha.png, 02c);
    3. pede a APROVAÇÃO do usuário ([s]im / [N]ão / [r]emalhar);
    4. simula (SIMPLEC transiente), com log (simulacao.log) e curva de
       convergência (03_convergencia.png);
    5. grava as figuras e números de resultado (04_resultados.png, resultados.json).

Exemplos:
    python cases/moderator_tank.py --ri 1.0
    python cases/moderator_tank.py --mesh-only --n 96   # só a malha
    python cases/moderator_tank.py --ri 1 --live        # curva ao vivo (com tela)
    python cases/moderator_tank.py --sweep --yes        # Ri = 0,1 / 1 / 10, sem perguntar
    python cases/moderator_tank.py --grid-study --yes   # malhas 96 / 128 / 160

Pausar e retomar: a simulação grava results/<caso>/checkpoint.pkl ao fim de cada um
dos 200 blocos de tempo. Para pausar, crie o arquivo results/<caso>/PARAR (o caso grava
o checkpoint e sai) ou simplesmente interrompa (Ctrl+C / desligar): perde-se no máximo
o bloco em andamento. Para retomar, repita o comando com --resume:
    python cases/moderator_tank.py --ri 1 --resume
(parâmetros como Re, Pr, CFL e t_final são lidos do checkpoint).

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

from nuclear_cfd.casefiles import CaseDir, SimulationPaused, banner, utf8_console  # noqa: E402
from nuclear_cfd.figures import plot_domain_moderator  # noqa: E402
from nuclear_cfd.mesh import approve_mesh, build_cut_cells, mesh2d_report, plot_mesh_report  # noqa: E402
from nuclear_cfd.moderator import ModeratorConfig, build_moderator, summary  # noqa: E402
from nuclear_cfd.monitor import ConvergenceMonitor  # noqa: E402


def case_name(cfg: ModeratorConfig) -> str:
    return f"moderator_Ri{cfg.ri:g}_n{cfg.n}"


def mesh_step(cfg: ModeratorConfig, out: pathlib.Path, show: bool):
    """Gera domínio e malha com resolução ``n`` e as figuras/estatísticas na pasta do caso."""

    def build(n: int):
        cfg.n = n
        cd = CaseDir(out, case_name(cfg))
        case = build_moderator(cfg)
        g = case.solver.g
        plot_domain_moderator(cd.dominio, g, case.geometry, cfg)
        print(f"  figura: {cd.dominio}")
        print("Malha do gerador mesh2d:")
        mesh2d_report(g, cd, active=case.fluid, active_label="volumes de moderador (fluido)")
        rep = build_cut_cells(g, case.geometry)
        plot_mesh_report(rep, cd.malha, cd.geometria, show=show)
        rep.figures = [cd.dominio, cd.malha, cd.qualidade, cd.geometria]
        return rep

    return build


def simulate(cfg: ModeratorConfig, t_end: float, verbose: bool = True, monitor=None,
             cd: CaseDir | None = None, resume: dict | None = None, ck_extra: dict | None = None):
    """Transiente em 200 blocos de tempo. Com ``cd``, grava o checkpoint no fim de cada
    bloco e pausa (``SimulationPaused``) se existir o arquivo PARAR; ``resume`` é um
    checkpoint lido com ``CaseDir.read_checkpoint``."""
    case = build_moderator(cfg)
    s = case.solver
    hist_t, hist_tmax, hist_tout = [], [], []
    if resume is not None:
        s.restore(resume["solver"])
        hist_t, hist_tmax, hist_tout = (list(h) for h in resume["historico"])
        if monitor is not None:
            monitor.resume(s, resume.get("tempo_s", 0.0))
    w = np.where(case.outlet, -s.s, 0.0)
    chunk = t_end / 200
    while s.t < t_end - 1e-9:
        s.run(min(s.t + chunk, t_end), callback=monitor)
        T = s.T
        hist_t.append(s.t)
        hist_tmax.append(T[case.fluid].max())
        hist_tout.append((T * w).sum() / w.sum())
        if verbose and len(hist_t) % 20 == 0:
            print(f"  t* = {s.t:7.1f}  passos = {s.nstep:6d}  iterações = {s.iter:7d}  "
                  f"T*max = {hist_tmax[-1]:.3f}  T*saída = {hist_tout[-1]:.3f}")
        if cd is not None and s.t < t_end - 1e-9:
            cd.write_checkpoint({"solver": s.checkpoint(), "historico": (hist_t, hist_tmax, hist_tout),
                                 "tempo_s": monitor.elapsed() if monitor else 0.0} | (ck_extra or {}))
            if cd.stop_requested():
                cd.parar.unlink()
                if monitor is not None:
                    monitor.pause()
                print(f"PAUSADO em t* = {s.t:.4g} (passo {s.nstep}, iteração {s.iter}); "
                      f"checkpoint: {cd.checkpoint}")
                raise SimulationPaused
    if monitor is not None:
        monitor.close()
    return case, np.array(hist_t), np.array(hist_tmax), np.array(hist_tout)


def plot(case, ht, htmax, htout, fname: pathlib.Path, title: str) -> None:
    import matplotlib.pyplot as plt

    s = case.solver
    g = s.g
    x, y = g.xc[:, 0], g.yc[0, :]
    T = np.ma.masked_where(~case.fluid, s.T)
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
    utf8_console()
    ap = argparse.ArgumentParser()
    ap.add_argument("--ri", type=float, default=1.0)
    ap.add_argument("--re", type=float, default=200.0)
    ap.add_argument("--pr", type=float, default=3.0)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--t-end", type=float, default=None, help="t* final (padrão 150)")
    ap.add_argument("--cfl", type=float, default=2.0, help="Courant do passo implícito")
    ap.add_argument("--sweep", action="store_true", help="roda Ri = 0,1, 1 e 10")
    ap.add_argument("--grid-study", action="store_true", help="roda malhas 96, 128, 160")
    ap.add_argument("--out", default="results")
    ap.add_argument("--yes", action="store_true", help="aprova domínio e malha sem perguntar")
    ap.add_argument("--mesh-only", action="store_true", help="gera só o domínio, a malha e o relatório")
    ap.add_argument("--live", action="store_true", help="mostra figuras e curva de convergência em janela")
    ap.add_argument("--log-every", type=int, default=10, help="iterações entre linhas do log de resíduos")
    ap.add_argument("--resume", action="store_true",
                    help="retoma do checkpoint.pkl da pasta do caso (pausa ou interrupção)")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(exist_ok=True)
    if not a.live:
        import matplotlib
        matplotlib.use("Agg")

    if a.sweep:
        ris, ns = (0.1, 1.0, 10.0), None
    elif a.grid_study:
        ris, ns = (a.ri,), (96, 128, 160)
    else:
        ris, ns = (a.ri,), None

    # 1-3) domínio, malha, métricas e aprovação do usuário
    base = ModeratorConfig(n=a.n, re=a.re, pr=a.pr, ri=ris[0], cfl=a.cfl)
    first = CaseDir(out, case_name(base))
    if a.resume and first.checkpoint.exists():
        n_ok = a.n  # malha já aprovada na execução original
    else:
        if a.resume:
            print(f"Sem checkpoint em {first.path}: começando do início.")
        with first.logging():
            banner("ETAPAS 1 e 2: domínio, condições de contorno e malha")
            n_ok, _ = approve_mesh(mesh_step(base, out, a.live), a.n, auto_yes=a.yes or a.mesh_only)
    if a.mesh_only:
        return
    if n_ok is None:
        sys.exit(1)
    runs = [dict(ri=ri, n=n_ok) for ri in ris] if ns is None else [dict(ri=ris[0], n=n) for n in ns]

    results = []
    for r in runs:
        cfg = ModeratorConfig(n=r["n"], re=a.re, pr=a.pr, ri=r["ri"], cfl=a.cfl)
        cd = CaseDir(out, case_name(cfg))
        t_end = a.t_end if a.t_end is not None else 150.0
        ck = None
        if a.resume and cd.checkpoint.exists():
            ck = cd.read_checkpoint()
            p = ck["parametros"]
            cfg = ModeratorConfig(n=p["n"], re=p["re"], pr=p["pr"], ri=p["ri"], cfl=p["cfl"])
            t_end = a.t_end if a.t_end is not None else p["t_end"]
            mode = "a"
        else:
            mode = "a" if cd.path == first.path and base.n == cfg.n else "w"
        with cd.logging(mode):
            if mode == "w":
                banner("ETAPAS 1 e 2: domínio, condições de contorno e malha")
                mesh_step(cfg, out, False)(cfg.n)
            if ck is not None:
                banner(f"ETAPA 3 (RETOMADA de {ck['gravado_em']}): Re = {cfg.re:g}, Pr = {cfg.pr:g}, "
                       f"Ri = {cfg.ri:g}, malha {cfg.n}x{cfg.n}, t* = {ck['solver']['t']:.4g}..{t_end:g}")
            else:
                banner(f"ETAPA 3: simulação  Re = {cfg.re:g}, Pr = {cfg.pr:g}, Ri = {cfg.ri:g}, "
                       f"malha {cfg.n}x{cfg.n}, t* = 0..{t_end:g}")
            mon = ConvergenceMonitor(cd.residuos, cd.convergencia,
                                     f"moderador Ri = {cfg.ri:g}, {cfg.n}²", tol=cfg.tol_outer,
                                     every=a.log_every, live=a.live)
            params = dict(n=cfg.n, re=cfg.re, pr=cfg.pr, ri=cfg.ri, cfl=cfg.cfl, t_end=t_end)
            try:
                case, ht, htmax, htout = simulate(cfg, t_end, monitor=mon, cd=cd, resume=ck,
                                                  ck_extra={"parametros": params})
            except SimulationPaused:
                print(f"Para retomar: python cases/moderator_tank.py --ri {cfg.ri:g} --n {cfg.n} --resume")
                sys.exit(3)
            except KeyboardInterrupt:
                print(f"INTERROMPIDO. Retome do último checkpoint com: "
                      f"python cases/moderator_tank.py --ri {cfg.ri:g} --n {cfg.n} --resume")
                sys.exit(130)
            print("ETAPA 4: resultados")
            res = summary(case)
            # médias na janela final (o escoamento pode ser não-estacionário)
            k = max(1, len(ht) // 5)
            res.update(
                Ri=cfg.ri, n=cfg.n, Re=cfg.re, Pr=cfg.pr,
                passos=case.solver.nstep, iteracoes=case.solver.iter,
                iteracoes_por_passo=float(np.mean(case.solver.diag.outer_iterations)),
                T_max_media_janela_final=float(htmax[-k:].mean()),
                T_max_oscilacao_janela_final=float(htmax[-k:].max() - htmax[-k:].min()),
                T_saida_media_janela_final=float(htout[-k:].mean()),
            )
            results.append(res)
            for key, val in res.items():
                print(f"    {key}: {val:.4g}" if isinstance(val, float) else f"    {key}: {val}")
            plot(case, ht, htmax, htout, cd.resultado,
                 f"Moderador 2D: Re={cfg.re:g}, Pr={cfg.pr:g}, Ri={cfg.ri:g}, t*={case.solver.t:.0f}")
            cd.save_json(res | {"historico": {"t": ht, "T_max": htmax, "T_saida": htout}})
            cd.finish_run()
            cd.announce()
    # tabela agregada (usada pelo tutorial): acumula execuções com Ri/malha diferentes
    agg = out / "moderator_results.json"
    old = json.loads(agg.read_text()) if agg.exists() else []
    keys = {(r["Ri"], r["n"]) for r in results}
    old = [r for r in old if (r.get("Ri"), r.get("n")) not in keys and "passos" in r]
    new = old + [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()} for r in results]
    agg.write_text(json.dumps(sorted(new, key=lambda r: (r["n"], r["Ri"])), indent=2))


if __name__ == "__main__":
    main()
