"""Monitor de convergência do SIMPLEC: log de resíduos e curva de convergência.

Resíduos (calculados pelo solver a cada iteração externa, antes de resolver o sistema,
na forma normalizada do fvm-cfd):

* ``x-mom``, ``y-mom``: sum|aP u_P - sum a_nb u_nb - b| / (sum|aP| U_ref) nas faces ativas;
* ``continuidade``: sum|desbalanço de massa| / (U_ref L_ref), o lado direito da
  equação de p' (massa que a correção ainda precisa acertar);
* ``energia``: sum|aP T_P - sum a_nb T_nb - b| / (sum|aP| dT_ref).

No regime permanente cada linha é uma iteração SIMPLEC e o caso converge quando
todos os resíduos ficam abaixo da tolerância. No transiente há várias iterações
externas por passo de tempo; o painel (b) mostra o resíduo no fim de cada passo.

Saídas (na pasta do caso): ``03_residuos.csv`` (todas as iterações), linhas no console
(e no ``simulacao.log``) a cada ``every`` iterações (padrão 10) e ``03_convergencia.png``,
redesenhada durante a simulação a cada ``plot_seconds`` segundos (e a cada ``plot_every``
iterações, se dado). O CSV é descarregado no disco junto com cada linha do log, de modo
que a curva pode ser acompanhada enquanto o caso roda.
"""
from __future__ import annotations

import csv
import pathlib
import time

import numpy as np

NAMES = ("x-mom", "y-mom", "continuidade", "energia")


class ConvergenceMonitor:
    def __init__(
        self,
        csv_path: str | pathlib.Path,
        png_path: str | pathlib.Path,
        title: str = "",
        tol: float | None = None,
        every: int = 10,
        plot_every: int | None = None,
        plot_seconds: float = 30.0,
        live: bool = False,
        stream=print,
    ) -> None:
        self.csv_path, self.png_path = pathlib.Path(csv_path), pathlib.Path(png_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.title, self.tol = title, tol
        self.every, self.plot_every, self.plot_seconds = every, plot_every, plot_seconds
        self._last_plot = time.time()
        self.stream = stream
        self.it: list[int] = []
        self.step: list[int] = []
        self.t: list[float] = []
        self.res: dict[str, list[float]] = {k: [] for k in NAMES}
        self._t0 = time.time()
        self._csv = open(self.csv_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._csv)
        self._w.writerow(["iter", "passo", "t", *NAMES])
        self.live = live and self._interactive_backend()
        self._fig = None
        self._ax3 = None
        self._solver = None
        self._energy = True
        if live and not self.live:
            self.stream(f"  [monitor] sem backend gráfico: a curva será gravada em {self.png_path}")

    # ------------------------------------------------------------------ retomada
    def elapsed(self) -> float:
        return time.time() - self._t0

    def resume(self, solver, elapsed: float = 0.0) -> None:
        """Continua uma simulação retomada: recarrega os resíduos do histórico do solver,
        regrava o CSV até o ponto do checkpoint e mantém o relógio acumulado."""
        self._solver = solver
        self._energy = solver.solve_energy
        self._t0 = time.time() - elapsed
        self._csv.seek(0)
        self._csv.truncate()
        self._w.writerow(["iter", "passo", "t", *NAMES])
        for n, step, t, *r in solver.history:
            self.it.append(n)
            self.step.append(step + 1)
            self.t.append(t)
            for k, v in zip(NAMES, r):
                self.res[k].append(float(v))
            self._w.writerow([n, step + 1, f"{t:.6g}", *(f"{v:.4e}" for v in r)])
        self._csv.flush()
        self.stream(f"  [monitor] retomado na iteração {solver.iter} (passo {solver.nstep}, "
                    f"t = {solver.t:.6g}); tempo acumulado {elapsed:.0f} s")
        self._header(solver)

    def pause(self) -> None:
        """Pausa: grava CSV e figura (em andamento) e fecha o arquivo."""
        self._csv.close()
        if self.it:
            self.plot()
        self.stream(f"  [monitor] pausado na iteração {self.it[-1] if self.it else 0} "
                    f"({time.time() - self._t0:.1f} s acumulados)")

    @staticmethod
    def _interactive_backend() -> bool:
        import matplotlib

        return matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template")

    # ------------------------------------------------------------------ iteração
    def __call__(self, solver) -> None:
        if self._solver is None:
            self._solver = solver
            self._energy = solver.solve_energy
            self._header(solver)
        r = solver.last
        n = solver.iter
        self.it.append(n)
        self.step.append(solver.nstep + 1)
        t = solver.history[-1][2]
        self.t.append(t)
        for k in NAMES:
            self.res[k].append(float(r.get(k, 0.0)))
        self._w.writerow([n, solver.nstep + 1, f"{t:.6g}", *(f"{r.get(k, 0.0):.4e}" for k in NAMES)])
        if n == 1 or n % self.every == 0:
            self._line(n, solver.nstep + 1, t, r)
            self._csv.flush()
            if time.time() - self._last_plot > self.plot_seconds:
                self.plot()
        if self.plot_every and n % self.plot_every == 0:
            self.plot()

    def _header(self, solver) -> None:
        names = NAMES if self._energy else NAMES[:3]
        self.stream("  " + solver.describe())
        if self.tol:
            self.stream(f"  tolerância: {self.tol:.1e}")
        self.stream(f"  {'iter':>8} {'passo':>7} {'t':>9} " + " ".join(f"{k:>12}" for k in names)
                    + f" {'tempo(s)':>9}")

    def _line(self, n, step, t, r) -> None:
        names = NAMES if self._energy else NAMES[:3]
        self.stream(f"  {n:8d} {step:7d} {t:9.4g} " + " ".join(f"{r.get(k, 0.0):12.4e}" for k in names)
                    + f" {time.time() - self._t0:9.1f}")

    # ------------------------------------------------------------------ gráfico
    def plot(self, final: bool = False) -> None:
        import matplotlib.pyplot as plt

        transient = bool(self.step) and self.step[-1] > 1
        if self._fig is not None and transient and self._ax3 is None:
            plt.close(self._fig)
            self._fig = None
        if self._fig is None:
            if transient:
                self._fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
            else:
                self._fig, axs = plt.subplots(figsize=(7.5, 4.6))
                axs = [axs]
            self._axs = list(np.atleast_1d(axs))
            self._ax3 = self._axs[1].twinx() if transient else None
        for ax in self._axs:
            ax.clear()
        if self._ax3 is not None:
            self._ax3.clear()
        names = NAMES if self._energy else NAMES[:3]
        colors = dict(zip(NAMES, ("C0", "C1", "C2", "C3")))
        it = np.array(self.it)
        stride = max(1, len(it) // 6000)
        ax = self._axs[0]
        for k in names:
            y = np.array(self.res[k])
            y = np.where(y > 1e-14, y, np.nan)  # 1ª iteração: resíduo nulo antes de haver escoamento
            ax.semilogy(it[::stride], y[::stride], lw=0.7, color=colors[k], label=k, alpha=0.85)
        if self.tol:
            ax.axhline(self.tol, color="k", ls="--", lw=0.8, label=f"tolerância {self.tol:.0e}")
        ax.set_xlabel("iteração SIMPLEC (externa)")
        ax.set_ylabel("resíduo normalizado")
        ax.set_title("(a) resíduos em todas as iterações" if transient else "resíduos por iteração")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, loc="upper right")
        if transient and self._solver is not None:
            d = self._solver.diag
            ax2 = self._axs[1]
            tt = np.array(d.time)
            for k, lst in zip(NAMES, (d.res_u, d.res_v, d.res_m, d.res_T)):
                if k in names and len(lst):
                    ax2.semilogy(tt, np.maximum(lst, 1e-12), lw=0.9, color=colors[k], label=k)
            ax3 = self._ax3
            ax3.plot(tt, d.outer_iterations, color="0.6", lw=0.6, alpha=0.7)
            ax3.yaxis.tick_right()  # clear() devolve rótulo e marcas do eixo gêmeo para a esquerda
            ax3.yaxis.set_label_position("right")
            ax3.set_ylabel("iterações externas no passo", color="0.4")
            ax2.set_xlabel("tempo t*")
            ax2.set_ylabel("resíduo na última iteração do passo")
            ax2.set_title("(b) por passo de tempo")
            ax2.grid(alpha=0.3, which="both")
            ax2.legend(fontsize=8, loc="upper right")
        self._fig.suptitle(f"Convergência — {self.title}" + ("" if final else " (em andamento)"))
        self._fig.tight_layout()
        self._fig.savefig(self.png_path, dpi=130)
        self._last_plot = time.time()
        if self.live:
            plt.pause(0.001)

    def close(self) -> None:
        self._csv.close()
        if self.it:
            n = self.it[-1]
            self._line(n, self.step[-1], self.t[-1], {k: self.res[k][-1] for k in NAMES})
            self.plot(final=True)
        self.stream(f"  [monitor] {len(self.it)} iterações em {time.time() - self._t0:.1f} s")
        self.stream(f"  [monitor] resíduos: {self.csv_path}")
        self.stream(f"  [monitor] curva de convergência: {self.png_path}")
        if self._fig is not None and not self.live:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
