"""Monitor de convergência: log de resíduos e curva de convergência ao vivo.

Resíduos (por passo n, em estilo "scaled residuals" do Fluent):

* ``x-mom``, ``y-mom``, ``energia``: RMS da taxa de variação
  ``(phi^{n+1} - phi^n) / dt`` nas faces/células ativas. Em regime permanente
  tendem a zero; num escoamento periódico/oscilatório estabilizam num patamar.
* Cada resíduo é normalizado pelo maior valor dos ``n_norm`` primeiros passos
  (como o Fluent faz com as 5 primeiras iterações).
* ``continuidade``: max |div u - s| após a projeção (não normalizado). Mostra que
  a massa é conservada até o erro de arredondamento a cada passo.

Saídas: linha tabular no console a cada ``every`` passos, CSV com todos os
passos registrados e um PNG da curva (regravado periodicamente). Com
``live=True`` e um backend gráfico, a curva aparece numa janela que é
atualizada durante a simulação.
"""
from __future__ import annotations

import csv
import pathlib
import time

import numpy as np

NAMES = ("x-mom", "y-mom", "energia")


class ConvergenceMonitor:
    def __init__(
        self,
        name: str,
        out_dir: str | pathlib.Path = "results",
        every: int = 200,
        plot_every: int = 1000,
        live: bool = False,
        n_norm: int = 5,
        stream=print,
    ) -> None:
        self.out = pathlib.Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out / f"{name}_residuals.csv"
        self.png_path = self.out / f"{name}_convergence.png"
        self.every, self.plot_every = every, plot_every
        self.n_norm = n_norm
        self.stream = stream
        self.name = name
        self.it: list[int] = []
        self.t: list[float] = []
        self.res: dict[str, list[float]] = {k: [] for k in NAMES}
        self.cont: list[float] = []
        self._scale = np.zeros(3)
        self._n = 0
        self._t0 = time.time()
        self._csv = open(self.csv_path, "w", newline="")
        self._w = csv.writer(self._csv)
        self._w.writerow(["iter", "t", *NAMES, "continuidade_max", "dt"])
        self.live = live and self._interactive_backend()
        self._fig = None
        if live and not self.live:
            self.stream("  [monitor] sem backend gráfico: a curva será gravada em " + str(self.png_path))

    @staticmethod
    def _interactive_backend() -> bool:
        import matplotlib

        return matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template")

    # ------------------------------------------------------------------ passo
    def __call__(self, solver) -> None:
        d = solver.diag
        self._n += 1
        raw = np.array([d.res_u[-1], d.res_v[-1], d.res_T[-1]])
        if self._n <= self.n_norm:
            self._scale = np.maximum(self._scale, raw)
        scaled = raw / np.where(self._scale > 0, self._scale, 1.0)
        dt = d.time[-1] - (d.time[-2] if len(d.time) > 1 else 0.0)
        self.it.append(self._n)
        self.t.append(solver.t)
        for k, v in zip(NAMES, scaled):
            self.res[k].append(float(v))
        self.cont.append(float(d.max_div[-1]))
        self._w.writerow([self._n, f"{solver.t:.6g}", *(f"{v:.4e}" for v in scaled),
                          f"{d.max_div[-1]:.3e}", f"{dt:.3e}"])
        if self._n == 1 or self._n % self.every == 0:
            self._log_line(solver, scaled, dt)
        if self._n % self.plot_every == 0:
            self.plot()

    def _log_line(self, solver, scaled, dt) -> None:
        if self._n == 1:
            self.stream(
                f"  {'iter':>8} {'t':>9} {'x-mom':>10} {'y-mom':>10} {'energia':>10} "
                f"{'contin.':>9} {'dt':>9} {'tempo(s)':>8}"
            )
        self.stream(
            f"  {self._n:8d} {solver.t:9.3f} {scaled[0]:10.3e} {scaled[1]:10.3e} "
            f"{scaled[2]:10.3e} {self.cont[-1]:9.1e} {dt:9.2e} {time.time() - self._t0:8.1f}"
        )

    # ------------------------------------------------------------------ gráfico
    def plot(self, final: bool = False) -> None:
        import matplotlib.pyplot as plt

        if self._fig is None:
            self._fig, self._ax = plt.subplots(figsize=(7, 4.2))
        ax = self._ax
        ax.clear()
        it = np.array(self.it)
        stride = max(1, len(it) // 4000)  # limita o número de pontos desenhados
        for k in NAMES:
            ax.semilogy(it[::stride], np.array(self.res[k])[::stride], lw=1, label=k)
        ax.semilogy(it[::stride], np.maximum(np.array(self.cont)[::stride], 1e-17), lw=1,
                    color="gray", ls=":", label="continuidade (max|div u - s|)")
        ax.set_xlabel("iteração (passo de tempo)")
        ax.set_ylabel("resíduo escalado")
        ax.set_title(f"Convergência — {self.name}" + ("" if final else " (em andamento)"))
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8, loc="upper right")
        self._fig.tight_layout()
        self._fig.savefig(self.png_path, dpi=130)
        if self.live:
            plt.pause(0.001)

    def close(self) -> None:
        self._csv.close()
        self.plot(final=True)
        self.stream(f"  [monitor] resíduos: {self.csv_path}   curva: {self.png_path}")
        if self._fig is not None and not self.live:
            import matplotlib.pyplot as plt

            plt.close(self._fig)
