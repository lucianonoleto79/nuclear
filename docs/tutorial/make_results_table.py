"""Gera as tabelas e os trechos de log do tutorial a partir de results/.

* verificacao.tex  — cavidades (results/lid_*/ e results/heated_*/resultados.json)
* resultados.tex   — moderador (results/moderator_results.json)
* piscina.tex      — piscina TRIGA (results/pool_*/resultados.json)
* log_lid.txt, log_moderador.txt — trechos de simulacao.log

Uso:  python make_results_table.py && pdflatex tutorial.tex && pdflatex tutorial.tex
"""
import json
import pathlib
import re

here = pathlib.Path(__file__).parent
root = here.parents[1]
res = root / "results"


def f(x, nd=3):
    return f"{x:.{nd}f}".replace(".", "{,}")


def e(x):
    m, k = f"{x:.1e}".split("e")
    return f"${m.replace('.', '{,}')}\\times10^{{{int(k)}}}$"


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ verificação
rows = []
for p in sorted(res.glob("lid_Re*_n*/resultados.json"), key=lambda p: (load(p)["Re"], load(p)["n"])):
    r = load(p)
    rows.append(f"Cavidade com tampa, Re = {r['Re']} (Ghia et~al.) & ${r['n']}^2$ & {r['iteracoes']} & "
                f"erro máx.\\ em $u$: {f(r['erro_max_u_vs_Ghia'])} & {e(r['max_div'])} \\\\")
for p in sorted(res.glob("heated_Ra*_n*/resultados.json"), key=lambda p: load(p)["Ra"]):
    r = load(p)
    ra = int(round(__import__("math").log10(r["Ra"])))
    ref = f" (ref.\\ {f(r['Nu_ref'])}, {r['erro_Nu_%']:+.1f}\\%)".replace(".", "{,}") if r.get("Nu_ref") else ""
    rows.append(f"Cavidade aquecida, Ra = $10^{ra}$ (de Vahl Davis) & ${r['n']}^2$ & {r['iteracoes']} & "
                f"Nu = {f(r['Nu'])}{ref} & {e(r['max_div'])} \\\\")
mod = res / "moderator_results.json"
mods = load(mod) if mod.exists() else []
if mods:
    worst = max(m["desbalanco_energia_max/potencia"] for m in mods)
    rows.append(f"Moderador: balanço de energia & ${mods[0]['n']}^2$ & --- & desbalanço $\\le$ {e(worst)} da potência & "
                f"{e(max(m['max_div'] for m in mods))} \\\\")
tex = r"""\begin{table}[H]\centering\small
\begin{tabular}{@{}llrll@{}}\toprule
Teste & Malha & Iterações & Resultado & $\max|\nabla\cdot\mathbf{u}-s|$ \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Verificação do solver SIMPLEC. Cavidades em regime permanente com
tolerância $10^{-6}$ em todos os resíduos; ``iterações'' são iterações SIMPLEC.}
\end{table}
"""
(here / "verificacao.tex").write_text(tex, encoding="utf-8")
print(tex)

# ------------------------------------------------------------------ moderador
rows = []
for r in sorted(mods, key=lambda r: r["Ri"]):
    rows.append(
        f"{f(r['Ri'], 1)} & {r['t']:.0f} & {f(r['T_max_media_janela_final'])} & "
        f"{f(r['T_max_oscilacao_janela_final'])} & {f(r['T_saida_media_janela_final'])} & "
        f"{f(r['T_media_moderador'])} & {f(r['iteracoes_por_passo'], 1)} & "
        f"{e(r['desbalanco_energia_max/potencia'])} \\\\"
    )
tex = r"""\begin{table}[H]\centering\small
\begin{tabular}{@{}rrrrrrrr@{}}\toprule
Ri & $t^*_{\text{final}}$ & $T^*_{\max}$ & oscilação & $T^*_{\text{saída}}$ & $\bar T^*$ & it./passo & desbalanço/$P$ \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Resultados do moderador com o solver SIMPLEC (malha $128^2$, Re = 200,
Pr = 3; médias nos últimos 20\% de cada simulação). $T^*_{\max}$: maior
temperatura no moderador; oscilação: amplitude pico a pico de $T^*_{\max}$ na
janela final; it./passo: iterações SIMPLEC médias por passo de tempo;
desbalanço: maior erro do balanço global de energia por passo, relativo à
potência.}
\end{table}
"""
(here / "resultados.tex").write_text(tex, encoding="utf-8")
print(tex)

# ------------------------------------------------------------------ piscina
rows = []
for sc in ("operacao", "desligamento", "perda_resfriamento"):
    for p in sorted(res.glob(f"pool_{sc}_n*/resultados.json")):
        r = load(p)["final"]
        rows.append(f"\\texttt{{{sc.replace('_', chr(92) + '_')}}} & {r['t']:.0f} & {f(r['fracao_potencia'], 4)} & "
                    f"{f(r['T_max'])} & {f(r['T_media'])} & {f(r['estratificacao'])} & {f(r['vel_max'])} & "
                    f"{f(r['iteracoes_por_passo'], 1)} & {e(r['desbalanco_energia_max/potencia'])} \\\\")
tex = r"""\begin{table}[H]\centering\small
\begin{tabular}{@{}lrrrrrrrr@{}}\toprule
Cenário & $t^*$ & $P/P_0$ & $T^*_{\max}$ & $\bar T^*$ & estratif. & $|\mathbf{u}|_{\max}$ & it./passo & desbalanço/$P_0$ \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Piscina tipo TRIGA (malha $64\times128$, Re = 500, Pr = 6). Valores no
fim de cada simulação. Desligamento e perda de resfriamento partem do estado final
da operação. Estratificação: $T^*$ médio nos 10\% superiores menos nos 10\%
inferiores.}
\end{table}
"""
(here / "piscina.tex").write_text(tex, encoding="utf-8")
print(tex)


# ------------------------------------------------------------------ trechos de log
def ascii_safe(s):
    return (s.replace("²", "2").replace("—", "-").replace("–", "-").replace("×", "x")
            .replace("≤", "<=").replace("°", " graus"))


def extract(log, n_head, n_tail):
    lines = log.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, ln in enumerate(lines) if "SIMPLEC (volumes finitos" in ln) - 3
    i1 = next(i for i, ln in enumerate(lines) if "[monitor] curva" in ln)
    block = lines[i0:i1 + 1]
    if len(block) > n_head + n_tail:
        block = block[:n_head] + ["  ..."] + block[-n_tail:]
    return "\n".join(ascii_safe(re.sub(r"[A-Z]:\\\S*\\results\\", "results/", ln)).replace("\\", "/")
                     for ln in block) + "\n"


lid = res / "lid_Re100_n64" / "simulacao.log"
if lid.exists():
    (here / "log_lid.txt").write_text(extract(lid, 12, 12), encoding="utf-8")
m1 = res / "moderator_Ri1_n128" / "simulacao.log"
if m1.exists():
    (here / "log_moderador.txt").write_text(extract(m1, 14, 10), encoding="utf-8")
