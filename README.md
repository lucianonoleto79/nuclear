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
   estratificação e transiente de calor de decaimento — *implementado, ainda
   não testado de ponta a ponta* (`cases/pool_triga.py`, ver abaixo).
3. Circuito retangular de circulação natural: inversões de fluxo, comparação
   com modelo 1D (lembra o acoplamento 0D/3D e a circulação natural do CAREM).
4. Vareta de combustível em r–z: condução conjugada pastilha/gap/revestimento
   com convecção no canal.

## O solver (`nuclear_cfd/`)

| arquivo | conteúdo |
|---|---|
| `grid.py` | malha cartesiana uniforme deslocada (MAC) com células fantasma |
| `poisson.py` | Poisson da pressão (Neumann), matriz esparsa fatorada uma vez (LU) |
| `solver.py` | passo fracionado de Chorin, energia conservativa, Boussinesq, penalização de Brinkman, fontes de massa e calor, diagnósticos de balanço |
| `geometry.py` | geometria exata do tanque (círculos), independente da malha |
| `mesh.py` | gerador de cut-cells, métricas de qualidade, estatísticas, figuras e aprovação |
| `monitor.py` | log de resíduos (console + CSV) e curva de convergência |
| `moderator.py` | montagem do caso do tanque moderador |
| `reference_data.py` | dados de Ghia et al. (1982) e de Vahl Davis (1983) |

Equações (adimensionais):

```
du/dt + (u·∇)u = -∇p + ν ∇²u + b T ê_y - (χ/η)(u - u_alvo)
∇·u = s                         (s: injeção/extração de massa nos bocais)
dT/dt + ∇·(uT) = ∇·(α ∇T) + q + s_in T_in - s_out T
```

Numérica: advecção híbrida central/donor-cell (Griebel et al., 1998),
difusão explícita, dt por CFL e difusão, paredes curvas em "escada" com
faces fechadas na Poisson (massa e energia conservadas até o arredondamento)
e bocais por Brinkman implícito.
Precisão espacial: entre 1ª e 2ª ordem (o termo donor-cell adiciona difusão
numérica proporcional ao CFL).

## Verificação

| teste | resultado |
|---|---|
| Poisson, solução manufaturada | convergência de ~2ª ordem |
| projeção | `max |∇·u|` ≈ 1e-14 |
| condução pura | perfil linear exato |
| cavidade com tampa, Re = 100, 64² | erro máx. em u = 0,007 vs Ghia et al. |
| cavidade com tampa, Re = 400, 96² / 128² | erro máx. 0,038 / 0,028 (cai com a malha) |
| cavidade aquecida, Pr = 0,71, 64² | Nu = 1,118 / 2,252 / 4,580 para Ra = 1e3 / 1e4 / 1e5 (ref.: 1,118 / 2,243 / 4,519) |
| cavidade aquecida, Ra = 1e6, 128² | Nu = 8,936 (ref.: 8,800; +1,5%) |
| moderador: balanço de energia | desbalanço ≈ 1e-12 da potência |

Os valores de referência de Ghia e de Vahl Davis em `reference_data.py`
foram transcritos de memória; a boa concordância é um indício de que estão
corretos, mas confira-os nos artigos originais.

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

1. **Domínio e malha**: o script gera três figuras em `results/`
   (`mesh_n<N>_domain.png`, `mesh_n<N>_grid.png` e `mesh_n<N>_quality.png`)
   e imprime as estatísticas e os avisos de qualidade.
2. **Aprovação**: o script pergunta `Aprovar domínio e malha e iniciar a
   simulação? [s/N/r = remalhar]`.
   * `s` inicia a simulação;
   * `N` ou Enter cancela;
   * `r` pede outra resolução e remalha.

   Para rodadas automáticas, use `--yes`.
3. **Simulação**: imprime o log de resíduos e grava
   `results/<caso>_residuals.csv` e a curva `results/<caso>_convergence.png`,
   que é atualizada durante a simulação ou mostrada ao vivo com `--live`.
4. **Resultados**: campo de temperatura, linhas de corrente e históricos.

### Malha e métricas de qualidade

O solver usa a malha cartesiana com paredes em escada. O gerador também recorta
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

Malha 128×128, Re = 200, Pr = 3. Os valores são médias nos últimos 20% de cada
simulação; a tabela completa está em `results/moderator_results.json`.

| Ri | t* final | T*máx | T* saída | desbalanço de energia / P |
|---|---|---|---|---|
| 0,1 | 150 | 1,71 (estacionário) | 1,000 | 1,8e-12 |
| 1 | 600 | 7,80 (± 0,05) | 0,999 | 3,9e-10 |
| 10 | 600 | 7,85 (ainda subindo devagar) | 0,994 | 3,4e-10 |

* **Ri = 0,1 (jatos dominam):** os jatos sobem pela parede, se encontram no
  topo e descem pelo centro. O escoamento é estacionário e o fluido mais quente
  fica embaixo, no centro, perto da saída.
* **Ri = 1 e 10 (o empuxo domina):** a água fria injetada não chega ao topo.
  Forma-se uma camada quente estratificada na parte de cima do tanque, o
  escoamento oscila e o transiente térmico é longo (t* ≈ 400–600). A T*máx fica
  ~4,5× maior que em Ri = 0,1.
* Em todos os casos a T* de saída tende a 1, como exige o balanço de energia.

Figuras: `results/moderator_Ri{0.1,1,10}_n128.png`. Curvas de convergência:
`results/moderator_Ri*_n128_convergence.png`.

**Limitações (importante):** os valores reais de Re e Ra de um moderador de
PHWR são ordens de grandeza maiores e o escoamento é turbulento e 3D; a
geometria aqui é genérica. Os resultados servem para entender os mecanismos
(competição jatos × empuxo, pontos quentes, balanço de energia) e não para
licenciamento ou projeto. Próximos passos naturais: modelo de turbulência
(comprimento de mistura/Smagorinsky ou k-ε), difusão implícita, esquema TVD
para a energia e as propostas 2–4.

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
python cases/moderator_tank.py --ri 1
```

```bash
python cases/moderator_tank.py --sweep --yes
```

```bash
python cases/moderator_tank.py --grid-study --ri 1 --yes
```

Figuras, resíduos (`*_residuals.csv`) e `moderator_results.json` são gravados
em `results/`. Os casos de verificação aceitam `--monitor` para mostrar o log de
resíduos e a curva de convergência.

## Proposta 2: piscina tipo TRIGA (ainda não testada)

Corte vertical 2D de uma piscina com núcleo poroso aquecido (arrasto de Darcy),
superfície livre sem atrito e circuito de resfriamento opcional. Escala de
pluma térmica plana: `U = (g β P'/(ρ c_p))^(1/3)`, `ΔT_ref = P'/(ρ c_p U W)`,
parâmetros `Re = U W/ν` e `Pr`. Calor de decaimento pela correlação de
Way-Wigner (aproximada). `nuclear_cfd.pool.physical_scales` converte dados
físicos nessas escalas, com propriedades da água aproximadas.

Cenários: `operacao`, `desligamento` e `perda_resfriamento`. Sequência sugerida:

```bash
python cases/pool_triga.py --mesh-only
```

```bash
python cases/pool_triga.py --scenario operacao --t-end 300 --save-state results/pool_operacao.npz
```

```bash
python cases/pool_triga.py --scenario perda_resfriamento --initial results/pool_operacao.npz --t-end 600
```

**Pendências:** rodar os cenários, conferir a estabilidade e o balanço de
energia, escolher `--t-end` e `--t-ref-s`, e acrescentar testes e a seção do
tutorial.

## Tutorial

O tutorial em LaTeX está em `docs/tutorial/tutorial.tex`, com o PDF compilado em
`docs/tutorial/tutorial.pdf`. Para recompilar depois de rodar a varredura:

```bash
cd docs/tutorial && python make_results_table.py && pdflatex tutorial.tex && pdflatex tutorial.tex
```
