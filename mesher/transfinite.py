import math
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple
from mesher.geometry import BoundaryEdge, QuadBlock, dist


def graded_params(n: int, ratio: float, bias_type: str = "Progression") -> List[float]:
    """Returns n+1 normalized parameters in [0, 1] matching Gmsh Progression / Bump."""
    n = max(1, int(n))
    if abs(ratio - 1.0) < 1e-9 or n == 1:
        return [k / n for k in range(n + 1)]

    if bias_type == "Bump":
        m = n / 2.0
        if m <= 1.0:
            return [k / n for k in range(n + 1)]
        r_half = (1.0 / max(1e-8, ratio)) ** (1.0 / max(1.0, m - 1.0))
        half_n = n // 2
        odd = (n % 2 == 1)
        widths = [r_half ** i for i in range(half_n)]
        if odd:
            mid_w = r_half ** half_n
            all_w = widths + [mid_w] + list(reversed(widths))
        else:
            all_w = widths + list(reversed(widths))
        tot = sum(all_w) or 1.0
        pts = [0.0]
        acc = 0.0
        for w in all_w:
            acc += w / tot
            pts.append(acc)
        pts[-1] = 1.0
        return pts

    r = max(1e-5, float(ratio))
    log_rn = n * math.log(r)
    if log_rn > 650.0:
        return [0.0] + [math.exp((k - n) * math.log(r)) for k in range(1, n)] + [1.0]
    if log_rn < -650.0:
        return [0.0] + [1.0 - math.exp(k * math.log(r)) for k in range(1, n)] + [1.0]
    denom = 1.0 - (r ** n)
    if abs(denom) < 1e-12:
        return [k / n for k in range(n + 1)]
    return [0.0] + [(1.0 - (r ** k)) / denom for k in range(1, n)] + [1.0]


def edge_cell_stats(edge_len: float, n: int, ratio: float, bias_type: str = "Progression") -> Tuple[float, float, float]:
    """Returns (h_first, h_last, effective_growth_ratio) for an edge of length edge_len."""
    n = max(1, int(n))
    params = graded_params(n, ratio, bias_type)
    h_first = (params[1] - params[0]) * edge_len
    h_last = (params[-1] - params[-2]) * edge_len
    if n <= 1:
        return h_first, h_last, 1.0
    if bias_type == "Bump":
        h_second = (params[2] - params[1]) * edge_len
        growth = (h_second / h_first) if h_first > 1e-12 else 1.0
        return h_first, h_last, growth
    return h_first, h_last, float(ratio)


def solve_n_from_h1_growth(
    edge_len: float,
    h1: float,
    growth: float,
    bias_type: str = "Progression",
) -> Tuple[int, float]:
    """Given edge length, first cell height h1, and expansion ratio growth, returns (N, gmsh_ratio_or_coef)."""
    edge_len = max(1e-12, float(edge_len))
    h1 = max(1e-12, min(edge_len * 0.99, float(h1)))
    growth = max(1e-3, float(growth))

    if bias_type == "Bump":
        half_L = 0.5 * edge_len
        if h1 >= half_L:
            return 2, 1.0
        if abs(growth - 1.0) < 1e-5:
            m = max(1, int(round(half_L / h1)))
            return 2 * m, 1.0
        arg = 1.0 + (half_L * (growth - 1.0)) / h1
        if arg <= 1.0001:
            m = max(1, int(round(half_L / h1)))
        else:
            m = max(1, int(round(math.log(arg) / math.log(growth))))
        n = max(2, 2 * m)
        coef = 1.0 / (growth ** max(0.0, m - 1.0))
        return n, coef

    if abs(growth - 1.0) < 1e-5:
        return max(1, int(round(edge_len / h1))), 1.0
    arg = 1.0 + (edge_len * (growth - 1.0)) / h1
    if arg <= 1.0001:
        n = max(1, int(round(edge_len / h1)))
    else:
        n = max(1, int(round(math.log(arg) / math.log(growth))))
    return n, growth


def solve_ratio_from_h1_n(
    edge_len: float,
    h1: float,
    n: int,
    bias_type: str = "Progression",
) -> float:
    """Finds Gmsh Progression ratio or Bump coefficient so first cell height matches h1."""
    n = max(1, int(n))
    if n <= 1 or edge_len <= 1e-12 or h1 <= 0.0:
        return 1.0
    if n == 2 and bias_type == "Bump":
        return 1.0
    h_uni = edge_len / n
    if abs(h1 - h_uni) < 1e-5 * h_uni:
        return 1.0

    if bias_type == "Bump":
        # h_first increases monotonically with coef
        lo, hi = math.log(1e-8), math.log(100.0)
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            c = math.exp(mid)
            p = graded_params(n, c, "Bump")
            h0 = (p[1] - p[0]) * edge_len
            if h0 < h1:
                lo = mid
            else:
                hi = mid
        return math.exp(0.5 * (lo + hi))

    # Progression: h_first decreases monotonically with ratio
    lo = max(math.log(1e-4), -400.0 / n)
    hi = min(math.log(1000.0), 400.0 / n)
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        r = math.exp(mid)
        p = graded_params(n, r, "Progression")
        h0 = (p[1] - p[0]) * edge_len
        if h0 > h1:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


class MeshTopology:
    """
    Deduplicates edges across decomposed QuadBlocks into a unified block-mesh
    topology compatible with solve_all() and Gmsh export.
    """

    def __init__(self, blocks: List[QuadBlock]):
        self.blocks = blocks
        self.verts: List[Tuple[float, float]] = []
        self.edges: List[BoundaryEdge] = []
        self.edge_v: List[Tuple[int, int]] = []
        self.edge_mid: List[Tuple[float, float]] = []
        self.edge_source: List[Optional[int]] = []
        self.edge_ref_count: List[int] = []
        self.block_loops: List[List[Tuple[int, int]]] = []
        self.block_sides: List[List[List[Tuple[int, int]]]] = []
        self.block_corners: List[List[int]] = []

        all_pts = [p for b in blocks for p in b.corners]
        if all_pts:
            xs = [p[0] for p in all_pts]
            ys = [p[1] for p in all_pts]
            self.diag = max(1e-12, math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
            self.center = (0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)))
        else:
            self.diag = 100.0
            self.center = (0.0, 0.0)

        edge_lens = [
            dist(e.p_start, e.p_end)
            for b in blocks
            for e in b.edges
            if dist(e.p_start, e.p_end) > 1e-12 * self.diag
        ]
        min_edge_len = min(edge_lens) if edge_lens else self.diag
        self.tol = max(1e-12, min(1e-4 * self.diag, 0.15 * min_edge_len))
        self.mid_tol = max(1e-11, min(5e-3 * self.diag, 0.25 * min_edge_len))
        self._build()

    def _vid(self, pt: Tuple[float, float]) -> int:
        for i, q in enumerate(self.verts):
            if dist(pt, q) < self.tol:
                return i
        self.verts.append((float(pt[0]), float(pt[1])))
        return len(self.verts) - 1

    def _get_or_add_edge(self, be: BoundaryEdge) -> Tuple[int, int]:
        va = self._vid(be.p_start)
        vb = self._vid(be.p_end)
        pm = be.eval_u(0.5)
        for i, (ea, eb) in enumerate(self.edge_v):
            if va == ea and vb == eb and dist(pm, self.edge_mid[i]) < self.mid_tol:
                self.edge_ref_count[i] += 1
                return (i, 1)
            if va == eb and vb == ea and dist(pm, self.edge_mid[i]) < self.mid_tol:
                self.edge_ref_count[i] += 1
                return (i, -1)

        idx = len(self.edges)
        self.edges.append(be)
        self.edge_v.append((va, vb))
        self.edge_mid.append(pm)
        self.edge_source.append(be.source_id)
        self.edge_ref_count.append(1)
        return (idx, 1)

    def _build(self):
        for blk in self.blocks:
            loop = []
            sides = []
            corners = []
            for e in blk.edges:
                corners.append(self._vid(e.p_start))
                h = self._get_or_add_edge(e)
                loop.append(h)
                sides.append([h])
            self.block_loops.append(loop)
            self.block_sides.append(sides)
            self.block_corners.append(corners)

    def is_outer_edge(self, edge_idx: int) -> bool:
        return self.edge_ref_count[edge_idx] == 1


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.par = [1] * n

    def find(self, i: int) -> Tuple[int, int]:
        if self.p[i] == i:
            return i, 1
        root, pp = self.find(self.p[i])
        self.par[i] *= pp
        self.p[i] = root
        return root, self.par[i]

    def union(self, a: int, b: int, rel: int) -> bool:
        ra, pa = self.find(a)
        rb, pb = self.find(b)
        if ra == rb:
            return False
        self.p[rb] = ra
        self.par[rb] = pa * pb * rel
        return True


def solve_all(
    n_edges: int,
    block_sides: List[List[List[Tuple[int, int]]]],
    user_n: Dict[int, int],
    user_grad: Dict[int, float],
    user_bias_type: Optional[Dict[int, str]] = None,
) -> dict:
    """
    Propagates cell counts (N) and bias (Progression / Bump) across opposite
    sides of all 4-sided blocks using Union-Find + linear constraint propagation.
    """
    if user_bias_type is None:
        user_bias_type = {}
    uf = _UF(n_edges)
    eqs = []
    used: Set[int] = set()

    for sides in block_sides:
        for side in sides:
            used.update(h[0] for h in side)
        if len(sides) != 4:
            continue
        for a, c in ((0, 2), (1, 3)):
            A, C = sides[a], sides[c]
            if len(A) == 1 and len(C) == 1:
                uf.union(A[0][0], C[0][0], -A[0][1] * C[0][1])
            else:
                eqs.append((A, C))

    def roots(side):
        return Counter(uf.find(h[0])[0] for h in side)

    changed = True
    while changed:
        changed = False
        for A, C in eqs:
            lhs, rhs = roots(A), roots(C)
            common = lhs & rhs
            lhs, rhs = lhs - common, rhs - common
            if sum(lhs.values()) == 1 and sum(rhs.values()) == 1:
                x, y = list(lhs)[0], list(rhs)[0]
                ha = [h for h in A if uf.find(h[0])[0] == x][0]
                hc = [h for h in C if uf.find(h[0])[0] == y][0]
                if uf.union(ha[0], hc[0], -ha[1] * hc[1]):
                    changed = True

    conflicts: List[str] = []
    val: Dict[int, int] = {}
    for e in sorted(user_n):
        if e >= n_edges:
            continue
        r, _ = uf.find(e)
        if r in val and val[r] != user_n[e]:
            conflicts.append(f"M{e + 1}: N={user_n[e]} conflicts with N={val[r]}")
            continue
        val[r] = user_n[e]

    progress = True
    while progress:
        progress = False
        for A, C in eqs:
            lhs, rhs = roots(A), roots(C)
            unk = [r for r in set(lhs) | set(rhs) if r not in val]
            if len(unk) != 1:
                continue
            r = unk[0]
            c = lhs[r] - rhs[r]
            if c == 0:
                continue
            kl = sum(val[x] * m for x, m in lhs.items() if x in val)
            kr = sum(val[x] * m for x, m in rhs.items() if x in val)
            num = kr - kl
            if num % c != 0 or num // c < 1:
                conflicts.append("Equation gives invalid N for block sides.")
                val[r] = max(1, int(round(float(num) / c)))
            else:
                val[r] = num // c
            progress = True

    for A, C in eqs:
        lhs, rhs = roots(A), roots(C)
        if all(x in val for x in set(lhs) | set(rhs)):
            sl = sum(val[x] * m for x, m in lhs.items())
            sr = sum(val[x] * m for x, m in rhs.items())
            if sl != sr:
                msg = f"Opposite sides differ ({sl} vs {sr})"
                if msg not in conflicts:
                    conflicts.append(msg)

    n_out: List[Optional[int]] = [None] * n_edges
    root = [0] * n_edges
    for e in range(n_edges):
        r, _ = uf.find(e)
        root[e] = r
        n_out[e] = val.get(r)

    cls_grad: Dict[int, float] = {}
    cls_type: Dict[int, str] = {}
    for e in sorted(user_grad):
        if e >= n_edges:
            continue
        r, p = uf.find(e)
        btype = user_bias_type.get(e, "Progression")
        if r not in cls_grad:
            cls_type[r] = btype
            if btype == "Bump":
                cls_grad[r] = user_grad[e]
            else:
                cls_grad[r] = user_grad[e] if p == 1 else 1.0 / user_grad[e]

    grad = [1.0] * n_edges
    dist_type = ["Progression"] * n_edges
    for e in range(n_edges):
        if e in user_grad:
            grad[e] = user_grad[e]
            dist_type[e] = user_bias_type.get(e, "Progression")
        else:
            r, p = uf.find(e)
            if r in cls_grad:
                dist_type[e] = cls_type[r]
                if cls_type[r] == "Bump":
                    grad[e] = cls_grad[r]
                else:
                    grad[e] = cls_grad[r] if p == 1 else 1.0 / cls_grad[r]

    return {
        "n": n_out,
        "root": root,
        "grad": grad,
        "dist_type": dist_type,
        "used": used,
        "conflicts": conflicts,
    }
