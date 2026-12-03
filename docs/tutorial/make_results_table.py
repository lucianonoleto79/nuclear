"""Gera docs/tutorial/resultados.tex a partir de results/moderator_results.json."""
import json
import pathlib

root = pathlib.Path(__file__).resolve().parents[2]
data = json.loads((root / "results" / "moderator_results.json").read_text())


def f(x, nd=3):
    return f"{x:.{nd}f}".replace(".", "{,}")


rows = []
for r in data:
    rows.append(
        f"{f(r['Ri'], 1)} & {r['t']:.0f} & {f(r['T_max_media_janela_final'])} & "
        f"{f(r['T_max_oscilacao_janela_final'])} & {f(r['T_saida_media_janela_final'])} & "
        f"{f(r['T_media_moderador'])} & {r['desbalanco_energia_max/potencia']:.1e} \\\\"
    )
tex = r"""\begin{table}[H]\centering\small
\begin{tabular}{@{}rrrrrrr@{}}\toprule
Ri & $t^*_{\text{final}}$ & $T^*_{\max}$ & oscilação de $T^*_{\max}$ & $T^*_{\text{saída}}$ & $\bar T^*$ & desbalanço/$P$ \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Resultados do moderador (malha $128^2$, Re = 200, Pr = 3; médias nos
últimos 20\% de cada simulação). Ri = 0,1 converge para regime permanente antes de
$t^*=150$; Ri = 1 e 10 precisam de $t^*\approx600$ por causa da camada quente
estratificada no topo. $T^*_{\max}$: maior temperatura no moderador; oscilação:
amplitude pico a pico na janela final; desbalanço: maior erro do balanço global de
energia por passo, relativo à potência.}
\end{table}
"""
(pathlib.Path(__file__).parent / "resultados.tex").write_text(tex)
print(tex)
