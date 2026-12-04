# nuclear — CFD 2D didático para termo-hidráulica nuclear

Código CFD 2D em Python puro (NumPy/SciPy) inspirado nos trabalhos de
**Damian E. Ramajo** (CIMEC, CONICET-UNL, Argentina) e colaboradores
(S. F. Corzo, N. M. Nigro, D. Godino) sobre simulação termo-hidráulica de
reatores com CFD. O primeiro caso implementado é uma versão 2D, laminar e
qualitativa do **tanque moderador de um PHWR** (reator de água pesada
pressurizada).

> **Nota sobre a pesquisa:** não encontrei publicação com o título exato
> "CFD Tool Applications in Nuclear Engineering"; pode ser o nome de uma linha
> de pesquisa ou projeto. As referências abaixo foram encontradas em buscas
> (repositório CONICET e anais de conferências); confira os dados completos
> (volume, páginas, DOI) nas fontes antes de citar.

## Trabalhos que inspiraram o código

* Corzo, Ramajo & Nigro — CFD do tanque moderador de um PHWR, com aquecimento
  por condução/convecção a partir dos canais de refrigerante e por termalização
  de nêutrons; validação da aproximação de Boussinesq em Rayleigh alto
  (*Applied Thermal Engineering*, 2015 e 2016).
  Registro: <https://ri.conicet.gov.ar/handle/11336/38227>
* Modelagem 3D do circuito primário no vaso de pressão de um PHWR (Atucha II)
  (*Nuclear Engineering and Design*, 2013).
* Gerador de vapor RD-14M: CFD x RELAP (*Annals of Nuclear Energy*, 2017);
  acoplamento 0D/3D em OpenFOAM (*Nuclear Engineering and Technology*, 2023);
  reator de piscina TRIGA IPR-R1; gerador de vapor helicoidal do CAREM-25.
* Outros autores: Borreani et al. (Univ. de Gênova) — modelo CFD 2D de circuito
  de circulação natural; relatório OECD/NEA CSNI (2024) sobre CFD em segurança
  nuclear.

## Propostas de simulação 2D

1. **Tanque moderador de PHWR** — *implementado* (`cases/moderator_tank.py`).
2. Piscina de reator de pesquisa (tipo TRIGA): pluma térmica do núcleo,
   estratificação e transiente de calor de decaimento — *implementado*
   (`cases/pool_triga.py`, ver abaixo).
3. Circuito retangular de circulação natural: inversões de fluxo, comparação
   com modelo 1D (lembra o acoplamento 0D/3D e a circulação natural do CAREM).
4. Vareta de combustível em r–z: condução conjugada pastilha/gap/revestimento
   com convecção no canal.

## O solver (`nuclear_cfd/`): volumes finitos SIMPLEC

O solver é um **método de volumes finitos tradicional** com a mesma formulação do
projeto `fvm-cfd` (`fvm-cfd/python/cavity.py`): mesmos coeficientes, correção adiada,
sub-relaxação e correção de pressão SIMPLEC. A ele foram acrescentados a energia, o
empuxo e as fontes dos problemas nucleares. A malha vem do mesmo gerador do
`fvm-cfd` (`mesh2d.py`).

| arquivo | conteúdo |
|---|---|
| `mesh2d.py` | gerador de malha e métricas (qualidade ortogonal, dissimetria), copiado do `fvm-cfd` |
| `grid.py` | vista da malha do `mesh2d` usada pelo solver (arranjo desencontrado, sem células fantasma) |
| `solver.py` | `SimplecSolver`: momento, correção de pressão p′, energia, Boussinesq, Darcy, fontes de massa/calor, sólidos, contornos `Parede`/`Simetria`/`Temperatura`/`Adiabatica` |
| `geometry.py` | geometria exata do tanque e da piscina, independente da malha |
| `mesh.py` | relatório da malha (`mesh2d`), cut-cells, figuras de malha e aprovação pelo usuário |
| `figures.py` | figuras do domínio com as condições de contorno |
| `monitor.py` | log de resíduos (console, `simulacao.log`, CSV) e curva de convergência |
| `casefiles.py` | pasta padronizada de cada caso (`results/<caso>/`) |
| `moderator.py`, `pool.py` | montagem dos casos do moderador e da piscina |
| `reference_data.py` | dados de Ghia et al. (1982) e de Vahl Davis (1983) |

Equações (adimensionais):

```
∂u/∂t + u·∇u = -∇p + ν ∇²u + b T ê_y - D u + s_in (u_in - u)
∇·u = s                    (s: fonte/sumidouro de massa nos bocais)
∂T/∂t + ∇·(uT) = ∇·(α ∇T) + q + s_in T_in - s_out T + H (T_ch - T)
```

Método (detalhes e dedução no tutorial):

* **malha** cartesiana uniforme desencontrada gerada por `mesh2d.structured_rect`:
  p e T nos centros, u e v nas faces;
* **discretização** em cada volume de controle: `aP φP = Σ a_nb φ_nb + b`;
* **convecção**: upwind implícito mais correção adiada (Khosla–Rubin), com
  diferenças centrais no momento (γ = 1) e TVD van Leer na energia;
* **difusão**: diferenças centrais; nó a meia célula da parede, coeficiente 2D;
* **acoplamento p–v**: SIMPLEC (Van Doormaal & Raithby).
  `d = A/(aP/α_u − Σa_nb)`, equação de p′ com o desbalanço de massa (inclui as
  fontes s), α_u = 0,8 e α_p = 1;
* **tempo**: Euler implícito com iterações externas por passo (CFL = 2) ou regime
  permanente direto;
* **sólidos e paredes curvas**: em escada; as faces vizinhas a células sólidas são
  fixadas em zero (d = 0). Os bocais são fontes de massa com quantidade de
  movimento;
* **sistemas lineares**: BiCGSTAB-Jacobi (momento, energia) e gradiente conjugado
  com pré-condicionador LU (p′), ou SuperLU direto (`linear="direto"`, como o
  `cavity.py`);
* **conservação**: energia em forma de fluxos de face, com o balanço global
  fechando em cerca de 1e-12 da potência; a continuidade fica exata após cada
  correção de p′.

### Saídas de cada caso

Todo script de `cases/` grava em `results/<caso>/`:

| arquivo | conteúdo |
|---|---|
| `01_dominio.png` | domínio, fronteiras numeradas e quadro com as condições de contorno e fontes |
| `02_malha.png` | malha completa e detalhe (arranjo desencontrado ou cut-cells) |
| `02b_qualidade_malha.png`, `malha.json` | estatísticas e métricas da malha do `mesh2d` |
| `02c_qualidade_geometria.png` | métricas das cut-cells (casos com parede curva) |
| `03_convergencia.png`, `03_residuos.csv` | curva de convergência e resíduos de todas as iterações |
| `04_resultados.png`, `resultados.json` | resultados |
| `simulacao.log` | log completo (relatório da malha, tabela de resíduos, resumo) |

## Verificação

| caso | malha | iterações | tempo | resultado | max ∇·u |
|---|---|---|---|---|---|
| cavidade com tampa, Re = 100 | 64² | 514 | 22 s | erro máx. em u vs Ghia: 0.0033 | 7e-15 |
| cavidade com tampa, Re = 400 | 128² | 1320 | 308 s | erro máx. em u vs Ghia: 0.0028 | 1e-14 |
| cavidade aquecida, Ra = 1e3 | 64² | 607 | 87 s | Nu = 1.117 (ref. 1.118, -0.1 %) | 4e-14 |
| cavidade aquecida, Ra = 1e4 | 64² | 365 | 58 s | Nu = 2.251 (ref. 2.243, +0.3 %) | 2e-13 |
| cavidade aquecida, Ra = 1e5 | 64² | 219 | 50 s | Nu = 4.575 (ref. 4.519, +1.2 %) | 8e-13 |
| cavidade aquecida, Ra = 1e6 | 128² | 763 | 2094 s | Nu = 8.913 (ref. 8.800, +1.3 %) | 4e-12 |

Regime permanente, tolerância 1e-6 em todos os resíduos normalizados. Com a
formulação antiga (projeção explícita), o erro em Re = 400 era 0,028; o SIMPLEC
reduz esse erro em uma ordem de grandeza.

Testes automáticos (`python -m pytest -q tests`) cobrem:

* laplaciano de volumes finitos (2ª ordem);
* cavidade com tampa contra Ghia, com os solvers lineares direto e iterativo;
* condução pura;
* Nusselt em Ra = 1e4;
* transiente que converge ao permanente;
* contorno de simetria;
* conservação de massa e energia no moderador e na piscina;
* gerador de malha, monitor/log e figuras de domínio;
* pausa e retomada pelo checkpoint (mesmo resultado da execução contínua).

Os valores de referência de Ghia e de Vahl Davis em `reference_data.py`
foram transcritos de memória; confira-os nos artigos originais.

## Caso: tanque moderador 2D

Seção circular (raio R) com:

* rede quadrada de canais de refrigerante (sólidos que conduzem calor e
  geram uma fração da potência, padrão 10%);
* calor de termalização no moderador com perfil radial J0 de Bessel;
* dois bocais laterais que injetam água fria em jatos verticais para cima e
  uma saída no fundo;
* empuxo por Boussinesq.

Parâmetros: `Re = U_j R / ν`, `Pr`, `Ri = g β ΔT_ref R / U_j²`, com
`ΔT_ref = P / (ρ c_p Q)` (aquecimento médio entrada→saída, logo a temperatura
de mistura na saída tende a `T* = 1`). `Ri` pequeno: jatos dominam; `Ri`
grande: empuxo domina.

### Fluxo de execução

1. **Domínio e malha**: o script grava em `results/moderator_Ri<Ri>_n<N>/`:
   * `01_dominio.png`: domínio com as condições de contorno;
   * `02_malha.png`: malha e cut-cells;
   * `02b_qualidade_malha.png`: métricas da malha do `mesh2d`;
   * `02c_qualidade_geometria.png`: métricas das cut-cells.

   Também imprime as estatísticas e os avisos de qualidade.
2. **Aprovação**: o script pergunta `Aprovar domínio e malha e iniciar a
   simulação? [s/N/r = remalhar]`.
   * `s` inicia a simulação;
   * `N` ou Enter cancela;
   * `r` pede outra resolução e remalha.

   Para rodadas automáticas, use `--yes`.
3. **Simulação** (SIMPLEC transiente): imprime e grava no `simulacao.log` a
   tabela de resíduos (x-mom, y-mom, continuidade, energia) e grava
   `03_residuos.csv` e a curva `03_convergencia.png`. A curva é atualizada
   durante a simulação ou mostrada ao vivo com `--live`.
4. **Resultados**: campo de temperatura, linhas de corrente e históricos.

### Malha e métricas de qualidade

A malha computacional vem do `mesh2d` (quadrados perfeitos: qualidade ortogonal 1
e dissimetria 0, relatório em `malha.json`). O solver usa paredes em escada. O
gerador também recorta
cada célula pela geometria exata (cut-cells, com `shapely`) e calcula as
métricas nessas células. As definições foram adaptadas da documentação do
Ansys Fluent:

* **qualidade ortogonal**: o mínimo, sobre as arestas, do cosseno entre a
  normal da aresta e os vetores centróide→aresta e centróide→vizinha.
  O valor ideal é 1; o mínimo recomendado é maior que 0,01.
* **dissimetria equiangular**: `max((θmax-θe)/(180-θe), (θe-θmin)/θe)`. O valor
  ideal é 0. A busca não trouxe a equação literal do Fluent; esta é a fórmula
  padrão.
* **razão de aspecto**: a razão entre a maior e a menor distância normal do
  centróide às arestas. O valor ideal é 1.
* **fração de área** de cada cut-cell e **erro de área da escada** em relação
  à geometria exata.

As células internas são quadrados perfeitos. As células com dissimetria igual
a 1 são as poucas cut-cells côncavas em volta dos canais.

### Resultados

Malha 128×128, Re = 200, Pr = 3, solver SIMPLEC transiente (CFL = 2). Os valores
são médias nos últimos 20% de cada simulação; a tabela completa está em
`results/moderator_results.json`.

| Ri | t* final | T*máx | oscilação de T*máx | T* saída | T* médio | it./passo | desbalanço de energia / P |
|---|---|---|---|---|---|---|---|
| 0,1 | 150 | 3,39 | 0,025 | 0,995 | 0,78 | 1,2 | 1,5e-11 |
| 1 | 600 | 11,79 | 0,34 (ainda subindo) | 0,984 | 6,00 | 1,7 | 4,5e-9 |
| 10 | 600 | 11,07 | 0,38 (ainda subindo) | 0,983 | 5,28 | 1,8 | 1,8e-7 |

* **Ri = 0,1 (jatos dominam):** os jatos sobem pela parede, se encontram no
  topo e descem pelo centro até a saída no fundo. O escoamento fica
  praticamente estacionário (T* de saída ≈ 1 em t* ≈ 40) e o fluido mais quente
  fica numa coluna central logo acima da saída.
* **Ri = 1 e 10 (o empuxo domina):** a água fria injetada desce junto à parede e
  vai direto para a saída. Acima da cota dos bocais forma-se uma camada quente
  estavelmente estratificada (T* ≈ 11–12), que só perde calor por difusão. O
  transiente térmico é longo (T*máx ainda sobe em t* = 600) e a T*máx fica cerca
  de 3,5 vezes maior que em Ri = 0,1.
* Em todos os casos a T* de saída tende a 1, como exige o balanço de energia, e a
  divergência discreta é da ordem de 1e-13.

**Diferença em relação à versão anterior.** Com o solver antigo os picos eram
T*máx ≈ 1,7 (Ri = 0,1) e ≈ 7,8 (Ri = 1 e 10). A diferença vem do modelo dos
bocais, não da discretização. A versão antiga impunha |u| = 1 em toda a região
do bocal (Brinkman); a nova injeta exatamente a vazão e a quantidade de
movimento do jato, e os jatos ficam mais fracos (|u| de 0,4 a 0,8 no bocal).
Testes com Ri = 0,1: upwind puro dá T*máx = 3,33 (contra 3,39 com CDS/van Leer),
e a malha 96² dá 3,13 (contra 3,39 em 128²).

Figuras e logs: `results/moderator_Ri{0.1,1,10}_n128/` (`04_resultados.png`,
`03_convergencia.png`, `simulacao.log`).

**Limitações (importante):** os valores reais de Re e Ra de um moderador de
PHWR são ordens de grandeza maiores e o escoamento é turbulento e 3D; a
geometria aqui é genérica. Os resultados servem para entender os mecanismos
(competição jatos × empuxo, pontos quentes, balanço de energia) e não para
licenciamento ou projeto. Próximos passos naturais: modelo de turbulência
(comprimento de mistura/Smagorinsky ou k-ε), estudo de malha completo e as
propostas 3–4.

## Como rodar

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q tests
```

```bash
python cases/lid_driven_cavity.py --re 100 --n 64
```

```bash
python cases/heated_cavity.py --ra 1e5 --n 64
```

```bash
python cases/moderator_tank.py --mesh-only --n 128
```

```bash
python cases/moderator_tank.py --ri 1 --t-end 600 --yes
```

```bash
python cases/moderator_tank.py --sweep --yes
```

```bash
python cases/moderator_tank.py --grid-study --ri 1 --yes
```

Cada caso grava sua pasta `results/<caso>/` (ver "Saídas de cada caso") e
escreve uma linha de resíduos no `simulacao.log` a cada 10 iterações
(`--log-every N` muda isso). A `03_convergencia.png` é redesenhada a cada 30 s
durante a simulação. Para ver as curvas de todos os casos num painel só,
inclusive dos que ainda estão rodando:

```bash
python cases/convergence_overview.py
```

O painel é gravado em `results/convergencia_todos.png`.

### Pausar e retomar

Os casos transientes (moderador e piscina) gravam `results/<caso>/checkpoint.pkl`
ao fim de cada um dos 200 blocos de tempo da simulação. Para pausar, crie o
arquivo `results/<caso>/PARAR`: o caso grava o checkpoint e sai. Também é possível
interromper com Ctrl+C ou desligar o computador; perde-se no máximo o bloco em
andamento. Para retomar, repita o comando com `--resume`. Os parâmetros (Re, Pr,
CFL, t* final, cenário) são lidos do checkpoint:

```bash
python cases/moderator_tank.py --ri 1 --resume
```

```bash
python cases/pool_triga.py --scenario operacao --resume
```

A simulação retomada continua o mesmo log, CSV e curva de convergência e chega
exatamente ao mesmo resultado de uma execução sem pausa (há um teste para isso).
O checkpoint é apagado quando o caso termina.

## Proposta 2: piscina tipo TRIGA

Corte vertical 2D de uma piscina com núcleo poroso aquecido (arrasto de Darcy),
superfície livre sem atrito e circuito de resfriamento opcional. Escala de
pluma térmica plana: `U = (g β P'/(ρ c_p))^(1/3)`, `ΔT_ref = P'/(ρ c_p U W)`,
parâmetros `Re = U W/ν` e `Pr`. Calor de decaimento pela correlação de
Way-Wigner (aproximada). `nuclear_cfd.pool.physical_scales` converte dados
físicos nessas escalas, com propriedades da água aproximadas.

Cenários: `operacao`, `desligamento` e `perda_resfriamento`. Os dois últimos
partem do estado final da operação (`estado.npz`, gravado na pasta do caso):

```bash
python cases/pool_triga.py --scenario operacao --yes
```

```bash
python cases/pool_triga.py --scenario desligamento --initial results/pool_operacao_n64/estado.npz --yes
```

```bash
python cases/pool_triga.py --scenario perda_resfriamento --initial results/pool_operacao_n64/estado.npz --yes
```

Resultados (malha 64×128, Re = 500, Pr = 6, valores em t* = 150):

| cenário | P/P₀ | T*máx | T* médio | estratificação | \|u\|máx | it./passo | desbalanço / P₀ |
|---|---|---|---|---|---|---|---|
| operação | 1 | 11,8 (oscila entre ~8 e 18) | 4,40 | 0,43 | 3,8 | 10,5 | 5,4e-10 |
| desligamento | 0,009 | 1,06 | 0,29 | −0,35 | 2,4 | 5,8 | 1,2e-11 |
| perda de resfriamento | 0,009 | 5,61 | 5,29 | 0,35 | 0,32 | 4,6 | 5,1e-10 |

* **Operação:** pluma instável que se desprende em bolsões quentes; a piscina se
  equilibra em T* ≈ 4,4, coerente com o aquecimento ΔT* = 4 do circuito.
* **Desligamento:** o circuito continua ligado e a piscina esfria; o retorno frio
  enche a parte de cima e a estratificação se inverte.
* **Perda de resfriamento:** o calor de decaimento se acumula (T* médio de 4,4
  para 5,3), os picos desaparecem e a piscina fica quase uniforme; só a camada
  abaixo do núcleo continua mais fria.

Figuras e logs: `results/pool_{operacao,desligamento,perda_resfriamento}_n64/`.

## Tutorial

O tutorial em LaTeX está em `docs/tutorial/tutorial.tex`, com o PDF compilado em
`docs/tutorial/tutorial.pdf`. Para recompilar depois de rodar a varredura:

```bash
cd docs/tutorial && python make_results_table.py && pdflatex tutorial.tex && pdflatex tutorial.tex
```
