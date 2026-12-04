"""Gerador/inspetor de malha: cut-cells, métricas de qualidade e aprovação.

O solver usa a malha cartesiana uniforme com paredes em "escada" (células cujo
centro cai no fluido). Este módulo constrói também a representação por
**cut-cells**: cada quadrado é recortado pela geometria exata (disco do
tanque menos os discos dos canais), o que dá polígonos irregulares junto às
paredes. É nessas células que as métricas de qualidade deixam de ser triviais.

Métricas (para cada célula poligonal 2D com vértices em ordem anti-horária):

* **Qualidade ortogonal (OQ)** — definição do Ansys Fluent adaptada a 2D:
  para cada aresta f, ``A_f`` = normal externa, ``c_f`` = vetor centróide da
  célula -> centróide da aresta, ``e_f`` = vetor centróide da célula ->
  centróide da célula vizinha (ignorado em arestas de contorno).
  ``OQ = min_f min(cos(A_f, c_f), cos(A_f, e_f))``. 1 = ótimo, 0 = péssimo.
  O guia do Fluent recomenda mínimo acima de 0,01.
* **Dissimetria equiangular** —
  ``max((θmax - θe)/(180 - θe), (θe - θmin)/θe)`` com ``θe = 180 (n-2)/n``
  (90° para quadriláteros, 60° para triângulos). 0 = ótimo, 1 = degenerado.
* **Razão de aspecto (AR)** — ``max/min`` das distâncias normais do centróide
  da célula às arestas, ``|n_f · (x_f - x_c)|`` (inspirada na definição do
  Fluent). 1 = ótimo. Também calculamos a razão maior/menor aresta.
* **Fração de área** — área da cut-cell / h². Células muito pequenas
  (< 1%) são o problema clássico de métodos cut-cell.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grid import Grid


# --------------------------------------------------------------------- métricas
def _polygon_area_centroid(p: np.ndarray) -> tuple[float, np.ndarray]:
    x, y = p[:, 0], p[:, 1]
    xs, ys = np.roll(x, -1), np.roll(y, -1)
    cr = x * ys - xs * y
    a = 0.5 * cr.sum()
    c = np.array([((x + xs) * cr).sum(), ((y + ys) * cr).sum()]) / (6.0 * a)
    return a, c


def polygon_metrics(p: np.ndarray, neighbors: list | None = None) -> dict:
    """Métricas de uma célula poligonal.

    ``p``: vértices (n, 2) em ordem anti-horária, sem repetir o primeiro.
    ``neighbors``: para cada aresta k (de p[k] a p[k+1]), o centróide da
    célula vizinha (array de 2) ou ``None`` se a aresta é de contorno.
    """
    n = len(p)
    area, c = _polygon_area_centroid(p)
    q = np.roll(p, -1, axis=0)
    edge = q - p
    length = np.hypot(edge[:, 0], edge[:, 1])
    normal = np.column_stack([edge[:, 1], -edge[:, 0]])  # externa para CCW
    nhat = normal / length[:, None]
    mid = 0.5 * (p + q)
    cf = mid - c

    def cosang(a, b):
        return np.einsum("ij,ij->i", a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

    oq = cosang(nhat, cf)
    if neighbors is not None:
        for k, nb in enumerate(neighbors):
            if nb is not None:
                ef = np.asarray(nb) - c
                oq[k] = min(oq[k], float(nhat[k] @ ef / np.linalg.norm(ef)))
    # ângulos internos
    e_in = p - np.roll(p, 1, axis=0)  # aresta que chega ao vértice
    e_out = edge  # aresta que sai do vértice
    turn = np.arctan2(
        e_in[:, 0] * e_out[:, 1] - e_in[:, 1] * e_out[:, 0], np.einsum("ij,ij->i", e_in, e_out)
    )
    theta = 180.0 - np.degrees(turn)  # ângulo interno (CCW)
    te = 180.0 * (n - 2) / n
    skew = max((theta.max() - te) / (180.0 - te), (te - theta.min()) / te)
    dn = np.abs(np.einsum("ij,ij->i", nhat, cf))
    return {
        "area": area,
        "centroid": c,
        "orthogonal_quality": float(max(0.0, oq.min())),
        "skewness": float(min(1.0, max(0.0, skew))),
        "aspect_ratio": float(dn.max() / max(dn.min(), 1e-300)),
        "edge_ratio": float(length.max() / max(length.min(), 1e-300)),
        "n_vertices": n,
    }


# --------------------------------------------------------------------- malha
@dataclass
class MeshReport:
    grid: Grid
    geometry: object  # TankGeometry, PoolGeometry, ... (ver geometry.py)
    kind: np.ndarray  # 0 = sólido, 1 = interna (quadrado inteiro), 2 = cortada
    polygons: dict  # (i, j) -> vértices (n, 2), apenas células com fluido
    metrics: dict  # nome -> array (nx, ny) com NaN fora do fluido
    stair_fluid: np.ndarray  # máscara usada pelo solver
    stats: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    figures: list = field(default_factory=list)


def _clean_ring(coords: np.ndarray, tol: float) -> np.ndarray:
    p = np.asarray(coords)[:-1]
    # remove vértices quase coincidentes
    keep = [0]
    for k in range(1, len(p)):
        if np.hypot(*(p[k] - p[keep[-1]])) > tol:
            keep.append(k)
    p = p[keep]
    if len(p) > 3 and np.hypot(*(p[-1] - p[0])) <= tol:
        p = p[:-1]
    return p


def _chordize(p: np.ndarray, tol: float) -> np.ndarray:
    """Remove vértices a menos de ``tol`` da reta entre os vizinhos.

    Assim cada trecho curvo da parede dentro de uma célula vira uma corda
    (representação plana usual de cut-cell). Remove o vértice de menor
    desvio por vez, até nenhum ficar abaixo de ``tol``.
    """
    p = p.copy()
    while len(p) > 3:
        a, b = np.roll(p, 1, axis=0), np.roll(p, -1, axis=0)
        ab = b - a
        dist = np.abs(ab[:, 0] * (p - a)[:, 1] - ab[:, 1] * (p - a)[:, 0]) / np.maximum(
            np.hypot(ab[:, 0], ab[:, 1]), 1e-300
        )
        k = int(np.argmin(dist))
        if dist[k] >= tol:
            break
        p = np.delete(p, k, axis=0)
    return p


def build_cut_cells(grid: Grid, geo, resolution: int = 64) -> MeshReport:
    import shapely
    from shapely.geometry.polygon import orient

    h = min(grid.dx, grid.dy)
    fluid_shape = geo.fluid_shape(resolution)
    shapely.prepare(fluid_shape)
    i, j = np.meshgrid(np.arange(grid.nx), np.arange(grid.ny), indexing="ij")
    x0 = grid.x0 + i * grid.dx
    y0 = grid.y0 + j * grid.dy
    boxes = shapely.box(x0, y0, x0 + grid.dx, y0 + grid.dy)
    inside = shapely.contains(fluid_shape, boxes)
    touch = shapely.intersects(fluid_shape, boxes)
    cut = touch & ~inside
    kind = np.where(inside, 1, np.where(cut, 2, 0))

    polygons = {}
    for a, b in zip(*np.nonzero(inside)):
        polygons[(a, b)] = np.array(
            [[x0[a, b], y0[a, b]], [x0[a, b] + grid.dx, y0[a, b]],
             [x0[a, b] + grid.dx, y0[a, b] + grid.dy], [x0[a, b], y0[a, b] + grid.dy]]
        )
    inter = shapely.intersection(boxes[cut], fluid_shape)
    n_multi = 0
    for (a, b), geom in zip(zip(*np.nonzero(cut)), inter):
        if geom.geom_type != "Polygon":
            polys = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
            if not polys:
                kind[a, b] = 0
                continue
            n_multi += 1
            geom = max(polys, key=lambda g: g.area)
        # arestas curvas viram cordas (representação plana típica de cut-cell)
        geom = orient(geom.simplify(0.05 * h, preserve_topology=True), 1.0)
        p = _chordize(_clean_ring(np.asarray(geom.exterior.coords), 1e-9 * h), 0.1 * h)
        if len(p) < 3 or geom.area < 1e-14 * h * h:
            kind[a, b] = 0
            continue
        polygons[(a, b)] = p

    # centróides para a vizinhança
    centroids = {k: _polygon_area_centroid(p)[1] for k, p in polygons.items()}
    names = ("orthogonal_quality", "skewness", "aspect_ratio", "edge_ratio", "area_fraction")
    metrics = {k: np.full((grid.nx, grid.ny), np.nan) for k in names}
    eps = 1e-9 * h
    for (a, b), p in polygons.items():
        bx0, by0 = x0[a, b], y0[a, b]
        bx1, by1 = bx0 + grid.dx, by0 + grid.dy
        q = np.roll(p, -1, axis=0)
        nbs = []
        for P, Q in zip(p, q):
            nb = None
            if abs(P[0] - Q[0]) < eps and abs(P[0] - bx0) < eps:
                nb = centroids.get((a - 1, b))
            elif abs(P[0] - Q[0]) < eps and abs(P[0] - bx1) < eps:
                nb = centroids.get((a + 1, b))
            elif abs(P[1] - Q[1]) < eps and abs(P[1] - by0) < eps:
                nb = centroids.get((a, b - 1))
            elif abs(P[1] - Q[1]) < eps and abs(P[1] - by1) < eps:
                nb = centroids.get((a, b + 1))
            nbs.append(nb)
        m = polygon_metrics(p, nbs)
        for k in names[:-1]:
            metrics[k][a, b] = m[k]
        metrics["area_fraction"][a, b] = m["area"] / (grid.dx * grid.dy)

    stair = geo.solver_fluid_mask(grid.xc, grid.yc)
    rep = MeshReport(grid, geo, kind, polygons, metrics, stair)
    rep.stats = _statistics(rep, n_multi)
    rep.warnings = _warnings(rep)
    return rep


def _statistics(rep: MeshReport, n_multi: int) -> dict:
    g = rep.grid
    m = rep.metrics
    ok = ~np.isnan(m["orthogonal_quality"])
    exact = rep.geometry.exact_fluid_area()
    A = g.dx * g.dy
    st = {
        "nx x ny": f"{g.nx} x {g.ny}",
        "h (dx = dy)": g.dx,
        "nós": (g.nx + 1) * (g.ny + 1),
        "células totais": g.nx * g.ny,
        "faces internas": (g.nx - 1) * g.ny + g.nx * (g.ny - 1),
        "células de fluido (solver, escada)": int(rep.stair_fluid.sum()),
        "células internas inteiras": int((rep.kind == 1).sum()),
        "cut-cells": int((rep.kind == 2).sum()),
        "cut-cells em múltiplos pedaços": n_multi,
        "cut-cells < 1% da área": int((m["area_fraction"] < 0.01).sum()),
        "área exata do moderador": exact,
        "área cut-cell": float(np.nansum(m["area_fraction"]) * A),
        "área escada (solver)": float(rep.stair_fluid.sum() * A),
        "erro de área da escada [%]": float(100 * (rep.stair_fluid.sum() * A / exact - 1)),
    }
    for k, lab in (("orthogonal_quality", "qualidade ortogonal"), ("skewness", "dissimetria"),
                   ("aspect_ratio", "razão de aspecto"), ("edge_ratio", "razão de arestas")):
        v = m[k][ok]
        st[f"{lab}: mín / média / máx"] = (float(v.min()), float(v.mean()), float(v.max()))
    st["células com OQ < 0,1"] = int((m["orthogonal_quality"][ok] < 0.1).sum())
    st["células com dissimetria > 0,9"] = int((m["skewness"][ok] > 0.9).sum())
    return st


def _warnings(rep: MeshReport) -> list[str]:
    w = []
    m = rep.metrics
    oqmin = np.nanmin(m["orthogonal_quality"])
    if oqmin <= 0.01:
        w.append(f"OQ mínima = {oqmin:.3g} <= 0,01 (limite recomendado pelo guia do Fluent)")
    n_small = int((m["area_fraction"] < 0.01).sum())
    if n_small:
        w.append(f"{n_small} cut-cells com menos de 1% da área de uma célula cheia")
    smax = np.nanmax(m["skewness"])
    if smax > 0.95:
        w.append(f"dissimetria máxima = {smax:.3f} > 0,95")
    err = rep.stats["erro de área da escada [%]"]
    if abs(err) > 2.0:
        w.append(f"erro de área da escada = {err:+.2f}% (refine a malha)")
    for label, mask_fn in rep.geometry.required_regions():
        if not (mask_fn(rep.grid.xc, rep.grid.yc) & rep.stair_fluid).any():
            w.append(f"{label}: nenhuma célula de fluido (refine a malha)")
    return w


def format_statistics(rep: MeshReport) -> str:
    lines = ["Estatísticas da malha", "-" * 60]
    for k, v in rep.stats.items():
        if isinstance(v, tuple):
            s = " / ".join(f"{x:.4g}" for x in v)
        elif isinstance(v, float):
            s = f"{v:.5g}"
        else:
            s = str(v)
        lines.append(f"  {k:<40} {s}")
    lines.append("-" * 60)
    lines.append("  (células internas: quadrados perfeitos, OQ = 1, dissimetria = 0, AR = 1)")
    return "\n".join(lines)


# --------------------------------------------------------------------- figuras
def _shape_boundaries(shape):
    """Contornos (x, y) de um polígono/multipolígono shapely."""
    geoms = getattr(shape, "geoms", [shape])
    out = []
    for gm in geoms:
        out.append(np.asarray(gm.exterior.coords).T)
        out += [np.asarray(r.coords).T for r in gm.interiors]
    return out


def plot_mesh_report(rep: MeshReport, grid_file, quality_file, show: bool = False) -> list:
    """Figuras das cut-cells: malha (completa + detalhe) e histogramas das métricas."""
    import pathlib

    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.patches import Rectangle

    grid_file, quality_file = pathlib.Path(grid_file), pathlib.Path(quality_file)
    grid_file.parent.mkdir(parents=True, exist_ok=True)
    g, geo = rep.grid, rep.geometry
    files = []

    # 1) malha ---------------------------------------------------------------
    fig2, axes = plt.subplots(1, 2, figsize=geo.grid_figsize)
    xs = g.x0 + np.arange(g.nx + 1) * g.dx
    ys = g.y0 + np.arange(g.ny + 1) * g.dy
    keys = list(rep.polygons)
    polys = [rep.polygons[k] for k in keys]
    oq = np.array([rep.metrics["orthogonal_quality"][k] for k in keys])
    cut = np.array([rep.kind[k] == 2 for k in keys])
    zoom = geo.zoom_box
    boundary = _shape_boundaries(geo.fluid_shape())
    for ax, lw, title in ((axes[0], 0.15, "(a) malha completa"), (axes[1], 0.6, "(b) detalhe junto às paredes")):
        segs = [[(x, ys[0]), (x, ys[-1])] for x in xs] + [[(xs[0], y), (xs[-1], y)] for y in ys]
        ax.add_collection(LineCollection(segs, colors="0.8", lw=lw * 0.6))
        pc = PolyCollection([p for p, c in zip(polys, cut) if c], array=oq[cut] if cut.any() else None,
                            cmap="viridis_r", clim=(0, 1), edgecolors="k", linewidths=lw)
        ax.add_collection(pc)
        ax.add_collection(PolyCollection([p for p, c in zip(polys, cut) if not c], facecolors="none",
                                         edgecolors="0.35", linewidths=lw * 0.6))
        ax.contour(g.xc[:, 0], g.yc[0, :], rep.stair_fluid.T.astype(float), [0.5], colors="r",
                   linewidths=lw * 1.5)
        for bx, by in boundary:
            ax.plot(bx, by, "b-", lw=lw)
        ax.set_aspect("equal")
        ax.set_title(title)
    axes[0].set_xlim(g.x0, g.x0 + g.lx)
    axes[0].set_ylim(g.y0, g.y0 + g.ly)
    axes[0].add_patch(Rectangle((zoom[0], zoom[2]), zoom[1] - zoom[0], zoom[3] - zoom[2],
                                fill=False, ec="m", lw=1.5))
    axes[1].set_xlim(zoom[0], zoom[1])
    axes[1].set_ylim(zoom[2], zoom[3])
    if cut.any():
        fig2.colorbar(pc, ax=axes, shrink=0.8, label="qualidade ortogonal das cut-cells")
    axes[1].plot([], [], "r-", label="parede em escada (usada pelo solver)")
    axes[1].plot([], [], "b-", label="geometria exata")
    axes[1].legend(loc="lower left", fontsize=8)
    fig2.suptitle(f"Malha cartesiana {g.nx}x{g.ny} (mesh2d.structured_rect) com cut-cells "
                  f"({rep.stats['cut-cells']} células cortadas)")
    fig2.savefig(grid_file, dpi=150)
    files.append(grid_file)

    # 2) histogramas das métricas -------------------------------------------
    fig3, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    specs = [
        ("orthogonal_quality", "qualidade ortogonal (1 = ótimo)", (0, 1)),
        ("skewness", "dissimetria equiangular (0 = ótimo)", (0, 1)),
        ("aspect_ratio", "razão de aspecto (1 = ótimo)", None),
    ]
    for ax, (k, lab, rng) in zip(axs.flat, specs):
        v = rep.metrics[k][~np.isnan(rep.metrics[k])]
        if k == "aspect_ratio":
            v = np.minimum(v, 50)
            lab += " (cortado em 50)"
        ax.hist(v, bins=40, range=rng, color="tab:blue", log=True)
        ax.set_xlabel(lab)
        ax.set_ylabel("número de células (log)")
        ax.grid(alpha=0.3)
    ax = axs.flat[3]
    ax.axis("off")
    txt = format_statistics(rep).replace("Estatísticas da malha\n", "")
    ax.text(0, 1, txt, family="monospace", fontsize=6.6, va="top")
    fig3.suptitle("Representação da geometria: métricas das cut-cells (todas as células com fluido)")
    fig3.tight_layout()
    fig3.savefig(quality_file, dpi=150)
    files.append(quality_file)

    if show:
        plt.show(block=False)
        plt.pause(0.5)
    else:
        for fg in (fig2, fig3):
            plt.close(fg)
    rep.figures = files
    return files


def plot_cartesian_mesh(grid: Grid, fname, title: str, corner: str = "superior esquerdo", k: int = 4) -> None:
    """Malha do gerador (completa) e detalhe de um canto com o arranjo desencontrado
    (mesma figura de fvm-cfd/python/cavidade.py: plot_malha)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    g = grid
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.3))
    every = max(1, max(g.nx, g.ny) // 64)
    xf, yf = g.xf, g.yf
    segs = ([[(x, yf[0]), (x, yf[-1])] for x in xf[::every]] + [[(xf[0], y), (xf[-1], y)] for y in yf[::every]])
    axs[0].add_collection(LineCollection(segs, colors="#2b5d8a", linewidths=0.35))
    axs[0].set_title(f"(a) malha uniforme {g.nx} × {g.ny} = {g.nx * g.ny} volumes"
                     + (f"\n(1 de cada {every} linhas)" if every > 1 else ""), fontsize=10)
    pad = 0.02 * max(g.lx, g.ly)
    axs[0].set_xlim(xf[0] - pad, xf[-1] + pad)
    axs[0].set_ylim(yf[0] - pad, yf[-1] + pad)
    a, hx, hy = axs[1], g.dx, g.dy
    x0, ytop = xf[0], yf[-1]
    for i in range(k + 1):
        a.plot([x0 + i * hx] * 2, [ytop - k * hy, ytop], color="#2b5d8a", lw=1)
        a.plot([x0, x0 + k * hx], [ytop - i * hy] * 2, color="#2b5d8a", lw=1)
    a.plot([x0, x0 + k * hx], [ytop, ytop], color="#c0392b", lw=4, label="parede superior")
    a.plot([x0, x0], [ytop - k * hy, ytop], color="0.2", lw=4, label="parede esquerda")
    cx = x0 + (np.arange(k) + 0.5) * hx
    cy = ytop - (np.arange(k) + 0.5) * hy
    X, Y = np.meshgrid(cx, cy)
    a.plot(X, Y, "o", color="k", ms=5, label="p, T (centro do volume)")
    Xu, Yu = np.meshgrid(x0 + np.arange(k + 1) * hx, cy)
    a.plot(Xu, Yu, ">", color="#c0392b", ms=6, label="u (faces verticais)")
    Xv, Yv = np.meshgrid(cx, ytop - np.arange(k + 1) * hy)
    a.plot(Xv, Yv, "^", color="#2e8a4e", ms=6, label="v (faces horizontais)")
    a.add_patch(plt.Rectangle((x0 + hx, ytop - 2 * hy), hx, hy, fill=False, ec="k", lw=2, ls="--"))
    a.text(x0 + 1.5 * hx, ytop - 2.15 * hy, "VC de p, T", ha="center", va="top", fontsize=7)
    a.add_patch(plt.Rectangle((x0 + 2.5 * hx, ytop - 4 * hy), hx, hy, fill=False, ec="#c0392b", lw=1.5, ls=":"))
    a.text(x0 + 3 * hx, ytop - 4.05 * hy, "VC de u", ha="center", va="top", fontsize=7, color="#c0392b")
    hs, ls = a.get_legend_handles_labels()
    keep = [ls.index(lb) for lb in dict.fromkeys(ls)]
    a.legend([hs[i] for i in keep], [ls[i] for i in keep], loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    a.set_title(f"(b) canto {corner}: arranjo desencontrado, dx = {g.dx:.4g}, dy = {g.dy:.4g}", fontsize=10)
    for ax in axs:
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=130, bbox_inches="tight")
    plt.close(fig)


def mesh2d_report(grid: Grid, case, active=None, active_label: str = "células de fluido (solver)") -> dict:
    """Estatísticas e métricas da malha do gerador mesh2d (como report_to_case do fvm-cfd):
    imprime nós, elementos, faces, qualidade ortogonal e dissimetria, grava malha.json e
    02b_qualidade_malha.png na pasta do caso."""
    import json

    from .mesh2d import format_report, plot_quality, quality_report

    mesh = grid.ensure_mesh()
    rep, q = quality_report(mesh)
    print(format_report(rep))
    rep["volumes_de_controle"] = {"nx": grid.nx, "ny": grid.ny, "dx": grid.dx, "dy": grid.dy,
                                  "incognitas_u": (grid.nx - 1) * grid.ny,
                                  "incognitas_v": grid.nx * (grid.ny - 1),
                                  "incognitas_p_T": grid.nx * grid.ny}
    print(f"  volumes de controle: {grid.nx} x {grid.ny};  dx = {grid.dx:.5g}, dy = {grid.dy:.5g}")
    print(f"  incógnitas: u {(grid.nx - 1) * grid.ny}, v {grid.nx * (grid.ny - 1)}, p e T {grid.nx * grid.ny} cada")
    if active is not None:
        n = int(np.asarray(active).sum())
        rep["elementos_ativos"] = {"descricao": active_label, "elementos": n}
        print(f"  {active_label}: {n} de {grid.nx * grid.ny}")
    case.malha_json.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_quality(mesh, rep, q, case.qualidade)
    print(f"  figuras: {case.qualidade}")
    return rep


# --------------------------------------------------------------------- aprovação
def approve_mesh(build, n: int, ask=input, auto_yes: bool = False, stream=print):
    """Laço de aprovação do domínio e da malha pelo usuário.

    ``build(n)`` gera a malha com resolução ``n``, mostra/grava as figuras e
    devolve um ``MeshReport``. Retorna ``(n, report)`` aprovados ou
    ``(None, report)`` se o usuário recusar (ou se não houver entrada: EOF).
    """
    def _ask(msg):
        try:
            return ask(msg)
        except EOFError:
            return None

    while True:
        rep = build(n)
        stream(format_statistics(rep))
        for f in rep.figures:
            stream(f"  figura: {f}")
        if rep.warnings:
            stream("AVISOS DE QUALIDADE:")
            for w in rep.warnings:
                stream(f"  ! {w}")
        else:
            stream("Nenhum aviso de qualidade.")
        if auto_yes:
            stream("Domínio e malha aprovados automaticamente (--yes).")
            return n, rep
        ans = _ask("Aprovar domínio e malha e iniciar a simulação? [s/N/r = remalhar] ")
        if ans is None:
            stream("\nSem entrada do usuário: simulação cancelada (use --yes para aprovar sem perguntar).")
            return None, rep
        ans = ans.strip().lower()
        if ans in ("s", "sim", "y", "yes"):
            stream("Domínio e malha aprovados.")
            return n, rep
        if ans == "r":
            val = _ask(f"Nova resolução n (atual {n}): ")
            try:
                n = int(val.strip())
            except (AttributeError, ValueError):
                stream("Valor inválido; mantendo a resolução atual.")
            continue
        stream("Malha não aprovada; simulação cancelada.")
        return None, rep
