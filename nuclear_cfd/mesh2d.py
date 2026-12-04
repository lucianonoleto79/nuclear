"""
Gerador de malha 2D e métricas de qualidade — copiado de fvm-cfd/python/mesh2d.py.

Este módulo é a mesma implementação do gerador do projeto fvm-cfd, reduzida às partes
que o nuclear_cfd usa (malhas cartesianas estruturadas, métricas, relatório e figuras).
As malhas O, TFI e não-estruturadas ficaram de fora: o solver SIMPLEC usa malha
cartesiana uniforme com arranjo desencontrado.

Malhas
    structured_rect   retângulo com estiramento geométrico opcional em x e y
    uniform_rect      malha cartesiana uniforme de passo h

Métricas de qualidade (definições da ANSYS Fluent/Meshing)
    Qualidade ortogonal, por célula, mínimo sobre as faces i:
        OQ = min( A_i·f_i / (|A_i||f_i|) ,  A_i·c_i / (|A_i||c_i|) )
        A_i  vetor área da face (normal externa; em 2D |A_i| = comprimento da aresta)
        f_i  centroide da célula -> centroide da face
        c_i  centroide da célula -> centroide da célula vizinha (ignorado em face de contorno)
    Dissimetria equiangular normalizada:
        S = max( (θmax - θe)/(180 - θe) ,  (θe - θmin)/θe ),  θe = 90° (quadrilátero).
    Faixas de classificação: OQ_CLASSES, SKEW_CLASSES.
"""
import numpy as np

# Faixas dos slides 16 e 17: (rótulo, limite superior EXCLUSIVO da faixa). Os slides deixam
# pequenos vãos entre faixas (ex.: OQ 0,69–0,70); aqui cada faixa vai até o início da seguinte.
OQ_CLASSES = [('Inaceitável', 0.001), ('Ruim', 0.15), ('Aceitável', 0.20),
              ('Bom', 0.70), ('Muito bom', 0.95), ('Excelente', np.inf)]
OQ_RANGES = {'Inaceitável': '0–0,001', 'Ruim': '0,001–0,14', 'Aceitável': '0,15–0,20',
             'Bom': '0,20–0,69', 'Muito bom': '0,70–0,95', 'Excelente': '0,95–1'}
SKEW_CLASSES = [('Excelente', 0.25), ('Muito bom', 0.50), ('Bom', 0.80),
                ('Aceitável', 0.95), ('Ruim', 0.98), ('Inaceitável', np.inf)]
SKEW_RANGES = {'Excelente': '0–0,25', 'Muito bom': '0,25–0,50', 'Bom': '0,50–0,80',
               'Aceitável': '0,80–0,94', 'Ruim': '0,95–0,97', 'Inaceitável': '0,98–1'}
CLASS_ORDER = ['Excelente', 'Muito bom', 'Bom', 'Aceitável', 'Ruim', 'Inaceitável']
TYPE_NAMES = {3: 'triângulos', 4: 'quadriláteros'}


# ======================================================================= estrutura
class Mesh2D:
    """Malha 2D de polígonos (triângulos e quadriláteros, podem estar misturados).

    nodes : (N, 2) coordenadas dos nós
    cells : lista de sequências de índices de nós (reordenadas para sentido anti-horário)
    """

    def __init__(self, nodes, cells, name='malha'):
        self.nodes = np.asarray(nodes, dtype=float)
        self.name = name
        cells = [np.asarray(c, dtype=int) for c in cells]
        for c in cells:
            if len(c) < 3:
                raise ValueError('célula com menos de 3 nós')
        self.cells = [c if _signed_area(self.nodes[c]) >= 0 else c[::-1] for c in cells]
        self.nsides = np.array([len(c) for c in self.cells], dtype=int)
        # conectividade agrupada por número de lados, para cálculos vetorizados
        self._groups = {k: (np.flatnonzero(self.nsides == k),
                            np.array([self.cells[i] for i in np.flatnonzero(self.nsides == k)]))
                        for k in np.unique(self.nsides)}
        self._geometry()
        self._faces()

    # ----------------------------------------------------------------- contagens
    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_cells(self):
        return len(self.cells)

    @property
    def n_faces(self):
        return len(self.face_nodes)

    def cell_types(self):
        return {TYPE_NAMES.get(int(k), f'{k}-ágonos'): int(len(ids)) for k, (ids, _) in self._groups.items()}

    # ----------------------------------------------------------------- geometria
    def _geometry(self):
        self.areas = np.empty(self.n_cells)
        self.centroids = np.empty((self.n_cells, 2))
        for ids, conn in self._groups.values():
            P = self.nodes[conn]                         # (m, k, 2)
            Q = np.roll(P, -1, axis=1)
            cr = P[..., 0] * Q[..., 1] - Q[..., 0] * P[..., 1]
            A = 0.5 * cr.sum(axis=1)
            self.areas[ids] = A
            safe = np.where(A > 0, A, 1.0)
            self.centroids[ids] = ((P + Q) * cr[..., None]).sum(axis=1) / (6 * safe[:, None])
            deg = A <= 0                                 # célula degenerada: média dos nós
            self.centroids[ids[deg]] = P[deg].mean(axis=1)

    def _faces(self):
        """Arestas únicas (faces) e as células de cada lado."""
        cell_of, local, a, b = [], [], [], []
        for ids, conn in self._groups.values():
            m, k = conn.shape
            cell_of.append(np.repeat(ids, k))
            local.append(np.tile(np.arange(k), m))
            a.append(conn.ravel())
            b.append(np.roll(conn, -1, axis=1).ravel())
        self._e_cell = np.concatenate(cell_of)           # uma entrada por (célula, aresta)
        self._e_a, self._e_b = np.concatenate(a), np.concatenate(b)
        lo, hi = np.minimum(self._e_a, self._e_b), np.maximum(self._e_a, self._e_b)
        key = lo.astype(np.int64) * self.n_nodes + hi
        uniq, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        if cnt.max() > 2:
            raise ValueError('malha não-manifold: aresta compartilhada por mais de 2 células')
        self._e_face = inv
        nf = len(uniq)
        self.face_nodes = np.c_[lo[first], hi[first]]
        self.face_cells = -np.ones((nf, 2), dtype=int)
        order = np.argsort(inv, kind='stable')
        fo = inv[order]
        start = np.r_[0, np.flatnonzero(np.diff(fo)) + 1]
        self.face_cells[fo[start], 0] = self._e_cell[order[start]]
        two = cnt[fo[start]] == 2
        self.face_cells[fo[start[two]], 1] = self._e_cell[order[start[two] + 1]]
        # vizinha do outro lado de cada (célula, aresta); -1 no contorno
        fc = self.face_cells[inv]
        self._e_other = np.where(fc[:, 0] == self._e_cell, fc[:, 1], fc[:, 0])
        self.boundary_faces = np.flatnonzero(self.face_cells[:, 1] < 0)

    # ------------------------------------------------------------- persistência
    def save(self, path):
        kmax = int(self.nsides.max())
        conn = -np.ones((self.n_cells, kmax), dtype=int)
        for i, c in enumerate(self.cells):
            conn[i, :len(c)] = c
        np.savez(path, nodes=self.nodes, cells=conn)

    @classmethod
    def load(cls, path, name='malha'):
        d = np.load(path)
        return cls(d['nodes'], [r[r >= 0] for r in d['cells']], name=name)


class StructuredMesh2D(Mesh2D):
    """Malha estruturada de quadriláteros com a topologia i x j preservada.

    kind = 'cartesiana'  eixos 1D xf (nx+1), yf (ny+1): produto tensorial (retângulos)
           'polar'       rf (nr+1) e NT divisões angulares uniformes (malha O, periódica em θ)
           'curvilinea'  só os nós X, Y (interpolação transfinita)
    É o formato que os solvers de malha desencontrada (aqui, o SimplecSolver) recebem: eles leem daqui as coordenadas e não geram malha própria.
    """

    def __init__(self, X, Y, kind, periodic_j=False, name='malha', **axes):
        ni, nj = X.shape[0] - 1, X.shape[1] - (0 if periodic_j else 1)
        super().__init__(np.c_[X.ravel(), Y.ravel()], _quads_from_grid(ni, nj, periodic_j), name=name)
        self.kind, self.X, self.Y, self.shape = kind, X, Y, (ni, nj)
        for k, v in axes.items():
            setattr(self, k, v)

    @property
    def uniform(self):
        """Cartesiana com espaçamento único h nas duas direções (células quadradas iguais)."""
        if self.kind != 'cartesiana':
            return False
        d = np.r_[np.diff(self.xf), np.diff(self.yf)]
        return bool(np.allclose(d, d[0], rtol=1e-9, atol=0))


def require_structured(mesh, kind='cartesiana', uniform=False, who='este solver'):
    """Garante que `mesh` veio do gerador como malha estruturada do tipo pedido."""
    if not isinstance(mesh, StructuredMesh2D):
        raise TypeError(f'{who} usa malha estruturada (arranjo desencontrado): gere-a com mesh2d '
                        '(structured_rect, structured_axes ou uniform_rect); malhas não-estruturadas ou trianguladas não são aceitas')
    if mesh.kind != kind:
        raise ValueError(f"{who} precisa de malha '{kind}', recebeu '{mesh.kind}'")
    if uniform and not mesh.uniform:
        raise ValueError(f'{who} precisa de malha cartesiana uniforme com células quadradas')
    return mesh


def _signed_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


# ======================================================================= qualidade
def _cos(u, v):
    nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    return np.sum(u * v, axis=1) / np.maximum(nu * nv, 1e-300)


def orthogonal_quality(mesh, variant='slide'):
    """Qualidade ortogonal por célula (slide 16). variant='ansys' acrescenta, em triângulos,
    o mínimo com (1 - dissimetria por volume equilátero), como a ANSYS faz em tetraedros."""
    P, Q = mesh.nodes[mesh._e_a], mesh.nodes[mesh._e_b]
    d = Q - P
    A = np.c_[d[:, 1], -d[:, 0]]                       # normal externa (célula anti-horária)
    C = mesh.centroids[mesh._e_cell]
    f = 0.5 * (P + Q) - C
    val = _cos(A, f)
    inner = mesh._e_other >= 0
    c = mesh.centroids[mesh._e_other[inner]] - C[inner]
    val[inner] = np.minimum(val[inner], _cos(A[inner], c))
    oq = np.full(mesh.n_cells, np.inf)
    np.minimum.at(oq, mesh._e_cell, val)
    oq = np.clip(oq, 0.0, 1.0)
    if variant == 'ansys':
        tri = mesh.nsides == 3
        oq[tri] = np.minimum(oq[tri], 1.0 - skewness_equivolume(mesh)[tri])
    elif variant != 'slide':
        raise ValueError("variant deve ser 'slide' ou 'ansys'")
    return oq


def interior_angles(P):
    """Ângulos internos (graus) de polígonos anti-horários P (m, k, 2) -> (m, k)."""
    a = np.roll(P, 1, axis=1) - P                      # para o nó anterior
    b = np.roll(P, -1, axis=1) - P                     # para o nó seguinte
    cr = b[..., 0] * a[..., 1] - b[..., 1] * a[..., 0]
    dt = np.sum(a * b, axis=-1)
    return np.degrees(np.mod(np.arctan2(cr, dt), 2 * np.pi))


def skewness(mesh):
    """Dissimetria equiangular normalizada por célula (slide 17)."""
    s = np.empty(mesh.n_cells)
    for k, (ids, conn) in mesh._groups.items():
        th = interior_angles(mesh.nodes[conn])
        te = 180.0 * (k - 2) / k                       # 60° triângulo, 90° quadrilátero
        s[ids] = np.maximum((th.max(axis=1) - te) / (180.0 - te), (te - th.min(axis=1)) / te)
    return np.clip(s, 0.0, 1.0)


def skewness_equivolume(mesh):
    """Dissimetria por volume (área) equilátero; NaN em células que não são triângulos."""
    s = np.full(mesh.n_cells, np.nan)
    if 3 in mesh._groups:
        ids, conn = mesh._groups[3]
        P = mesh.nodes[conn]
        la = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
        lb = np.linalg.norm(P[:, 2] - P[:, 1], axis=1)
        lc = np.linalg.norm(P[:, 0] - P[:, 2], axis=1)
        A = mesh.areas[ids]
        with np.errstate(divide='ignore', invalid='ignore'):
            R = la * lb * lc / (4 * A)
            Aopt = 3 * np.sqrt(3) / 4 * R ** 2
            v = (Aopt - A) / Aopt
        s[ids] = np.where(A > 0, np.clip(v, 0.0, 1.0), 1.0)
    return s


def classify(values, classes):
    """Contagem de células por faixa (tabelas dos slides). Retorna {rótulo: n} na ordem
    Excelente -> Inaceitável."""
    labels = [c[0] for c in classes]
    edges = np.array([c[1] for c in classes])
    idx = np.searchsorted(edges, np.asarray(values), side='right')
    idx = np.minimum(idx, len(classes) - 1)
    n = np.bincount(idx, minlength=len(classes))
    out = {lab: int(n[i]) for i, lab in enumerate(labels)}
    return {lab: out[lab] for lab in CLASS_ORDER}


def class_of(value, classes):
    edges = np.array([c[1] for c in classes])
    return classes[min(int(np.searchsorted(edges, value, side='right')), len(classes) - 1)][0]


def _stats(v):
    v = v[np.isfinite(v)]
    return {'min': float(v.min()), 'media': float(v.mean()), 'max': float(v.max())}


def quality_report(mesh, oq_variant='slide'):
    oq = orthogonal_quality(mesh, oq_variant)
    sk = skewness(mesh)
    ev = skewness_equivolume(mesh)
    n = mesh.n_cells
    pct = lambda d: {k: {'n': v, '%': round(100.0 * v / n, 2)} for k, v in d.items()}
    iw, jw = int(np.argmin(oq)), int(np.argmax(sk))
    rep = {
        'nome': mesh.name,
        'nos': mesh.n_nodes,
        'elementos': n,
        'tipos': mesh.cell_types(),
        'faces': mesh.n_faces,
        'faces_contorno': int(len(mesh.boundary_faces)),
        'area_total': float(mesh.areas.sum()),
        'qualidade_ortogonal': {'definicao': oq_variant, **_stats(oq),
                                'classe_minimo': class_of(oq.min(), OQ_CLASSES),
                                'faixas': pct(classify(oq, OQ_CLASSES)),
                                'pior_celula': {'indice': iw, 'centroide': mesh.centroids[iw].tolist()}},
        'dissimetria': {'definicao': 'equiangular normalizada', **_stats(sk),
                        'classe_maximo': class_of(sk.max(), SKEW_CLASSES),
                        'faixas': pct(classify(sk, SKEW_CLASSES)),
                        'pior_celula': {'indice': jw, 'centroide': mesh.centroids[jw].tolist()}},
    }
    if np.isfinite(ev).any():
        rep['dissimetria_volume_equilatero'] = {**_stats(ev),
                                                'faixas': pct(classify(ev[np.isfinite(ev)], SKEW_CLASSES))}
    return rep, {'oq': oq, 'skew': sk, 'skew_eqv': ev}


def format_report(rep):
    q, s = rep['qualidade_ortogonal'], rep['dissimetria']
    tipos = ', '.join(f'{v} {k}' for k, v in rep['tipos'].items())
    L = [f"Malha '{rep['nome']}'",
         f"  nós:        {rep['nos']}",
         f"  elementos:  {rep['elementos']}  ({tipos})",
         f"  faces:      {rep['faces']}  ({rep['faces_contorno']} no contorno)",
         f"  área total: {rep['area_total']:.6g}",
         '',
         f"  Qualidade ortogonal:  mín = {q['min']:.4f} ({q['classe_minimo']}),"
         f"  média = {q['media']:.4f}",
         f"  Dissimetria (equiangular):    máx = {s['max']:.4f} ({s['classe_maximo']}),"
         f"  média = {s['media']:.4f}"]
    if 'dissimetria_volume_equilatero' in rep:
        e = rep['dissimetria_volume_equilatero']
        L.append(f"  Dissimetria (vol. equilátero, triângulos): máx = {e['max']:.4f},  média = {e['media']:.4f}")
    L += ['', f"  {'classe':<12} {'OQ (faixa)':>12} {'células':>9} {'%':>7}   "
              f"{'dissimetria (faixa)':>20} {'células':>9} {'%':>7}"]
    for c in CLASS_ORDER:
        a, b = q['faixas'][c], s['faixas'][c]
        L.append(f"  {c:<12} {OQ_RANGES[c]:>12} {a['n']:>9} {a['%']:>6.2f}%   "
                 f"{SKEW_RANGES[c]:>20} {b['n']:>9} {b['%']:>6.2f}%")
    return '\n'.join(L)


# ======================================================================= estruturadas
def stretched(a, b, n, ratio=1.0):
    """n+1 pontos de a a b; razão geométrica `ratio` entre células consecutivas."""
    if abs(ratio - 1.0) < 1e-12:
        return np.linspace(a, b, n + 1)
    w = ratio ** np.arange(n)
    return a + (b - a) * np.r_[0.0, np.cumsum(w)] / w.sum()


def _quads_from_grid(ni, nj, periodic_j=False):
    """Conectividade de quads de uma grade de nós (ni+1) x (nj+1) indexada i*(nj1)+j."""
    nj1 = nj if periodic_j else nj + 1
    I, J = np.meshgrid(np.arange(ni), np.arange(nj), indexing='ij')
    I, J = I.ravel(), J.ravel()
    Jp = (J + 1) % nj1 if periodic_j else J + 1
    return np.c_[I * nj1 + J, (I + 1) * nj1 + J, (I + 1) * nj1 + Jp, I * nj1 + Jp]


def _split_quads(Q):
    """Cada quad em 2 triângulos, alternando a diagonal (padrão "union jack")."""
    alt = (np.arange(len(Q)) % 2).astype(bool)
    t1 = np.where(alt[:, None], Q[:, [0, 1, 2]], Q[:, [0, 1, 3]])
    t2 = np.where(alt[:, None], Q[:, [0, 2, 3]], Q[:, [1, 2, 3]])
    return np.r_[t1, t2]


def _from_grid(X, Y, triangulate=False, periodic_j=False, name='malha', kind='curvilinea', **axes):
    """Quads da grade de nós X, Y -> StructuredMesh2D; com triangulate, Mesh2D de triângulos
    (perde a estrutura i x j e não serve aos solvers de malha desencontrada)."""
    if not triangulate:
        return StructuredMesh2D(X, Y, kind, periodic_j, name=name, **axes)
    ni, nj = X.shape[0] - 1, X.shape[1] - (0 if periodic_j else 1)
    return Mesh2D(np.c_[X.ravel(), Y.ravel()], _split_quads(_quads_from_grid(ni, nj, periodic_j)), name=name)


def structured_axes(xf, yf, triangulate=False, name='cartesiana', **extra):
    """Malha cartesiana (produto tensorial) com faces xf em x e yf em y."""
    xf, yf = np.asarray(xf, dtype=float), np.asarray(yf, dtype=float)
    if np.any(np.diff(xf) <= 0) or np.any(np.diff(yf) <= 0):
        raise ValueError('as faces xf e yf devem ser estritamente crescentes')
    X, Y = np.meshgrid(xf, yf, indexing='ij')
    return _from_grid(X, Y, triangulate, name=name, kind='cartesiana', xf=xf, yf=yf, **extra)


def structured_rect(x0=0.0, x1=1.0, y0=0.0, y1=1.0, nx=20, ny=20, gx=1.0, gy=1.0,
                    triangulate=False, name='retangulo'):
    """Retângulo [x0,x1]x[y0,y1] com nx x ny quads; gx, gy = razão geométrica entre células."""
    return structured_axes(stretched(x0, x1, nx, gx), stretched(y0, y1, ny, gy), triangulate, name=name)


def uniform_rect(x0, y0, h, nx, ny, name='uniforme', **extra):
    """Malha cartesiana uniforme de passo h a partir de (x0, y0): faces x0 + i h, y0 + j h
    (mesma aritmética dos solvers de malha uniforme, para resultados idênticos)."""
    return structured_axes(x0 + np.arange(nx + 1) * h, y0 + np.arange(ny + 1) * h, name=name,
                           h=h, x0=x0, y0=y0, **extra)



# ======================================================================= figuras
def _polys(mesh):
    return [mesh.nodes[c] for c in mesh.cells]


def plot_mesh(mesh, path):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, ax = plt.subplots(figsize=(9, 6))
    lw = 0.6 if mesh.n_cells < 5000 else 0.25
    ax.add_collection(PolyCollection(_polys(mesh), facecolors='none', edgecolors='0.15', linewidths=lw))
    b = mesh.face_nodes[mesh.boundary_faces]
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(mesh.nodes[b], colors='C3', linewidths=1.4))
    ax.autoscale()
    ax.set_aspect('equal')
    tipos = ', '.join(f'{v} {k}' for k, v in mesh.cell_types().items())
    ax.set_title(f"{mesh.name}: {mesh.n_nodes} nós, {mesh.n_cells} elementos ({tipos})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_quality(mesh, rep, q, path):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, axs = plt.subplots(2, 2, figsize=(13, 9), gridspec_kw={'height_ratios': [1.4, 1]})
    polys = _polys(mesh)
    lw = 0.3 if mesh.n_cells < 5000 else 0.0
    for ax, key, title, cmap in ((axs[0, 0], 'oq', 'Qualidade ortogonal (1 = ideal)', 'RdYlGn'),
                                 (axs[0, 1], 'skew', 'Dissimetria equiangular (0 = ideal)', 'RdYlGn_r')):
        pc = PolyCollection(polys, array=q[key], cmap=cmap, edgecolors='0.3', linewidths=lw)
        pc.set_clim(0, 1)
        ax.add_collection(pc)
        ax.autoscale()
        ax.set_aspect('equal')
        ax.set_title(title)
        fig.colorbar(pc, ax=ax, shrink=0.8)
    for ax, key, classes, ranges, info, title in (
            (axs[1, 0], 'oq', OQ_CLASSES, OQ_RANGES, rep['qualidade_ortogonal'], 'Qualidade ortogonal (faixas ANSYS)'),
            (axs[1, 1], 'skew', SKEW_CLASSES, SKEW_RANGES, rep['dissimetria'], 'Dissimetria (faixas ANSYS)')):
        n = [info['faixas'][c]['%'] for c in CLASS_ORDER]
        cols = ['#1a9850', '#91cf60', '#d9ef8b', '#fee08b', '#fc8d59', '#d73027']
        bars = ax.bar(range(6), n, color=cols, edgecolor='0.3')
        ax.set_xticks(range(6), [f'{c}\n{ranges[c]}' for c in CLASS_ORDER], fontsize=8)
        ax.set_ylabel('% das células')
        ax.set_ylim(0, 110)
        for bar, v in zip(bars, n):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v:.1f}%', ha='center', fontsize=8)
        ax.set_title(f"{title}: mín {info['min']:.3f} · média {info['media']:.3f} · máx {info['max']:.3f}")
    fig.suptitle(f"{mesh.name}: {rep['nos']} nós, {rep['elementos']} elementos")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
