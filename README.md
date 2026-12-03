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
   estratificação e transiente de calor de decaimento.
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
máscara de faces (balanço de energia exato) e sólidos por Brinkman implícito.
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

RESULTADOS_MODERADOR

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
python cases/moderator_tank.py --sweep
```

```bash
python cases/moderator_tank.py --grid-study --ri 1
```

Figuras e um `moderator_results.json` são gravados em `results/`.
