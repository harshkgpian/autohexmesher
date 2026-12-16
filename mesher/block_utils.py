import math
from typing import Dict, List, Optional, Tuple
from sketcher.entities import sample_bspline
from mesher.geometry import (
    BoundaryEdge,
    QuadBlock,
    dist,
    flatten_edges_with_corner_map,
    interior_angle_from_tangents,
    on_segment,
    point_in_poly,
    segments_properly_intersect,
    signed_area,
)

EPS = 1e-12


def _feature_scale(
    edges: List[BoundaryEdge],
    extra_cuts: Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    dense: Optional[List[Tuple[float, float]]] = None,
    orig_area: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Returns (diag, char_w) where char_w captures both the shortest edge AND
    the narrowest gap between non-adjacent boundary edges (e.g. a thin slot).
    """
    all_pts = [p for e in edges for p in e.samples]
    if not all_pts:
        return 100.0, 40.0
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    diag = max(1e-12, math.hypot(max(xs) - min(xs), max(ys) - min(ys)))

    lens = [dist(e.p_start, e.p_end) for e in edges if dist(e.p_start, e.p_end) > 1e-12 * diag]
    for e in edges:
        if e.kind != "line" and len(e.samples) >= 2:
            el = sum(dist(e.samples[k], e.samples[k + 1]) for k in range(len(e.samples) - 1))
            if el > 1e-12 * diag:
                lens.append(el)
    if extra_cuts:
        for pa, pb in extra_cuts:
            cd = dist(pa, pb)
            if cd > 1e-12 * diag:
                lens.append(cd)

    char_w = min(lens) if lens else diag

    n_e = len(edges)
    if n_e >= 4:
        for i in range(n_e):
            px, py = edges[i].p_start
            for j in range(n_e):
                if j == i or (j + 1) % n_e == i:
                    continue
                pts_j = edges[j].samples
                for k in range(len(pts_j) - 1):
                    ax, ay = pts_j[k]
                    bx, by = pts_j[k + 1]
                    vx, vy = bx - ax, by - ay
                    l2 = vx * vx + vy * vy
                    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2)) if l2 > 1e-18 else 0.0
                    d_gap = math.hypot(px - (ax + t * vx), py - (ay + t * vy))
                    if d_gap > 1e-9 * diag:
                        char_w = min(char_w, d_gap)

    if dense is None:
        dense, _ = flatten_edges_with_corner_map(edges)
    if len(dense) >= 3:
        area = orig_area if orig_area is not None else abs(signed_area(dense))
        perim = sum(dist(dense[k], dense[(k + 1) % len(dense)]) for k in range(len(dense)))
        if perim > 1e-12 * diag and area > 1e-12 * diag * diag:
            hyd_w = 2.0 * area / perim
            if hyd_w > 1e-9 * diag:
                char_w = min(char_w, hyd_w)

    char_w = max(char_w, 1e-6 * diag)
    return diag, char_w


def _norm(vx: float, vy: float) -> Tuple[float, float]:
    m = math.hypot(vx, vy)
    return (vx / m, vy / m) if m > EPS else (1.0, 0.0)


def _rot2d(vx: float, vy: float, deg: float) -> Tuple[float, float]:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return (vx * c - vy * s, vx * s + vy * c)


def _corner_angle_deg(edges: List[BoundaryEdge], idx: int) -> float:
    n = len(edges)
    _, t_in = edges[(idx - 1) % n].tangents()
    t_out, _ = edges[idx].tangents()
    return interior_angle_from_tangents(t_in, t_out)


def _inward_normals_at_corner(edges: List[BoundaryEdge], idx: int) -> List[Tuple[float, float]]:
    n = len(edges)
    _, t_in = edges[(idx - 1) % n].tangents()
    t_out, _ = edges[idx].tangents()
    n1 = (-t_in[1], t_in[0])
    n2 = (-t_out[1], t_out[0])
    nb = _norm(n1[0] + n2[0], n1[1] + n2[1])
    return [nb, n1, n2]


def _pt_on_poly_boundary(pt: Tuple[float, float], dense: List[Tuple[float, float]], tol: float = 1e-4) -> bool:
    m = len(dense)
    for k in range(m):
        if on_segment(dense[k], dense[(k + 1) % m], pt, tol=tol):
            return True
    return False


def polyline_inside_curved_poly(
    pts: List[Tuple[float, float]],
    dense: List[Tuple[float, float]],
    c_idx: List[int],
    ignore_corner_indices: Tuple[int, ...] = (),
    min_len: Optional[float] = None,
    boundary_tol: Optional[float] = None,
) -> bool:
    if len(pts) < 2:
        return False
    cut_len = dist(pts[0], pts[-1])
    eff_min_len = min_len if min_len is not None else 1e-6
    if cut_len < eff_min_len:
        return False

    eff_btol = min(boundary_tol, 0.025 * cut_len) if boundary_tol is not None else min(0.5, 0.025 * cut_len)
    eff_ctol = min(0.8, 0.04 * cut_len, eff_btol * 1.5) if boundary_tol is not None else min(0.8, 0.04 * cut_len)

    m = len(dense)
    ignore_dense = set()
    for ci in ignore_corner_indices:
        di = c_idx[ci]
        ignore_dense.add((di - 1) % m)
        ignore_dense.add(di)
        ignore_dense.add((di + 1) % m)

    mid_pt = (
        (0.5 * (pts[0][0] + pts[-1][0]), 0.5 * (pts[0][1] + pts[-1][1]))
        if len(pts) == 2
        else pts[len(pts) // 2]
    )
    if _pt_on_poly_boundary(mid_pt, dense, tol=eff_btol):
        return False
    if not point_in_poly(mid_pt, dense):
        return False
    if len(pts) > 3:
        p14 = pts[len(pts) // 4]
        p34 = pts[(3 * len(pts)) // 4]
        if not point_in_poly(p14, dense) or not point_in_poly(p34, dense):
            return False

    for i, ci in enumerate(c_idx):
        if i in ignore_corner_indices:
            continue
        p_c = dense[ci]
        if dist(p_c, pts[0]) < eff_ctol or dist(p_c, pts[-1]) < eff_ctol:
            continue
        for s in range(len(pts) - 1):
            a, b = pts[s], pts[s + 1]
            if (
                min(a[0], b[0]) - eff_ctol <= p_c[0] <= max(a[0], b[0]) + eff_ctol
                and min(a[1], b[1]) - eff_ctol <= p_c[1] <= max(a[1], b[1]) + eff_ctol
                and on_segment(a, b, p_c, tol=eff_ctol)
            ):
                return False

    last_s = len(pts) - 2
    for s in range(len(pts) - 1):
        a, b = pts[s], pts[s + 1]
        min_ax, max_ax = (a[0], b[0]) if a[0] < b[0] else (b[0], a[0])
        min_ay, max_ay = (a[1], b[1]) if a[1] < b[1] else (b[1], a[1])
        is_end = (s == 0 or s == last_s)
        for k in range(m):
            k2 = (k + 1) % m
            if is_end and (k in ignore_dense or k2 in ignore_dense):
                continue
            c, d = dense[k], dense[k2]
            if is_end and (
                dist(a, c) < eff_ctol or dist(a, d) < eff_ctol or dist(b, c) < eff_ctol or dist(b, d) < eff_ctol
            ):
                continue
            if (c[0] < min_ax and d[0] < min_ax) or (c[0] > max_ax and d[0] > max_ax):
                continue
            if (c[1] < min_ay and d[1] < min_ay) or (c[1] > max_ay and d[1] > max_ay):
                continue
            if segments_properly_intersect(a, b, c, d):
                return False
    return True


def make_cut_edge_pair(
    pt_a: Tuple[float, float],
    pt_b: Tuple[float, float],
    dir_a: Optional[Tuple[float, float]] = None,
    dir_b: Optional[Tuple[float, float]] = None,
    dense: Optional[List[Tuple[float, float]]] = None,
    c_idx: Optional[List[int]] = None,
    ignore_corners: Tuple[int, ...] = (),
    handle_scale: float = 0.28,
    is_internal_cut: bool = True,
) -> Tuple[BoundaryEdge, BoundaryEdge]:
    d = dist(pt_a, pt_b)
    if d < EPS or dir_a is None or dir_b is None:
        ab = BoundaryEdge(pt_a, pt_b, "line", [pt_a, pt_b], is_internal_cut=is_internal_cut)
        return ab, ab.reversed()

    cx, cy = (pt_b[0] - pt_a[0]) / d, (pt_b[1] - pt_a[1]) / d
    dot_a = dir_a[0] * cx + dir_a[1] * cy
    dot_b = -(dir_b[0] * cx + dir_b[1] * cy)

    if dot_a > 0.96 and dot_b > 0.96:
        ab = BoundaryEdge(pt_a, pt_b, "line", [pt_a, pt_b], is_internal_cut=is_internal_cut)
        return ab, ab.reversed()

    if dot_a >= 0.35 and dot_b >= 0.35:
        ha = handle_scale * d * min(1.0, max(0.35, dot_a))
        hb = handle_scale * d * min(1.0, max(0.35, dot_b))
        c1 = (pt_a[0] + ha * dir_a[0], pt_a[1] + ha * dir_a[1])
        c2 = (pt_b[0] + hb * dir_b[0], pt_b[1] + hb * dir_b[1])
        if (c2[0] - c1[0]) * cx + (c2[1] - c1[1]) * cy > 0.05 * d:
            ctrl = [pt_a, c1, c2, pt_b]
            fast_pts = sample_bspline(ctrl, degree=3, steps=14)
            if dense is None or c_idx is None or polyline_inside_curved_poly(fast_pts, dense, c_idx, ignore_corners):
                full_pts = sample_bspline(ctrl, degree=3, steps=20)
                ab = BoundaryEdge(
                    p_start=pt_a,
                    p_end=pt_b,
                    kind="bspline",
                    samples=full_pts,
                    curve_data={"ctrl_pts": ctrl, "degree": 3, "weights": None, "knots": None},
                    is_internal_cut=is_internal_cut,
                )
                return ab, ab.reversed()

    ab = BoundaryEdge(pt_a, pt_b, "line", [pt_a, pt_b], is_internal_cut=is_internal_cut)
    return ab, ab.reversed()


def _pt_key(pt: Tuple[float, float]) -> Tuple[int, int]:
    return (int(round(pt[0] * 1e8)), int(round(pt[1] * 1e8)))


def _edge_undirected_key(e: BoundaryEdge) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    ka = _pt_key(e.p_start)
    kb = _pt_key(e.p_end)
    km = _pt_key(e.eval_u(0.5))
    return (ka, kb, km) if ka <= kb else (kb, ka, km)


def _edge_directed_key(e: BoundaryEdge) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    return (_pt_key(e.p_start), _pt_key(e.p_end), _pt_key(e.eval_u(0.5)))


def has_t_junctions(blocks: List[QuadBlock]) -> bool:
    if len(blocks) <= 1:
        return False
    edge_counts: Dict[Tuple, int] = {}
    all_corners = set()
    min_edge_len = float("inf")
    for blk in blocks:
        for e in blk.edges:
            uk = _edge_undirected_key(e)
            edge_counts[uk] = edge_counts.get(uk, 0) + 1
            all_corners.add(e.p_start)
            el = dist(e.p_start, e.p_end)
            if el > 1e-12:
                min_edge_len = min(min_edge_len, el)

    all_pts = [p for blk in blocks for e in blk.edges for p in e.samples]
    if all_pts:
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        diag = max(1e-12, math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
    else:
        diag = 100.0
    if min_edge_len == float("inf"):
        min_edge_len = diag
    tol_t = max(1e-10, min(1e-4 * diag, 0.02 * min_edge_len))

    for blk in blocks:
        for e in blk.edges:
            uk = _edge_undirected_key(e)
            if edge_counts.get(uk, 0) != 1:
                continue
            pts = e.samples
            for cp in all_corners:
                if dist(cp, e.p_start) < tol_t or dist(cp, e.p_end) < tol_t:
                    continue
                for k in range(len(pts) - 1):
                    if on_segment(pts[k], pts[k + 1], cp, tol=tol_t):
                        return True
    return False


def _blocks_satisfy_threshold(blocks: List[QuadBlock], skew_threshold: float) -> bool:
    if not blocks:
        return False
    for b in blocks:
        if len(b.edges) != 4:
            return False
        sk, conc = b.skewness(6)
        if conc or sk > skew_threshold + 1e-6 or b.is_tfi_folded():
            return False
    return True


def score_solution(blocks: List[QuadBlock], skew_threshold: float = 0.60) -> float:
    if not blocks:
        return 1e9
    skews = []
    int_skews = []
    concave_count = 0
    folded_count = 0
    non_quad_count = 0
    for b in blocks:
        if len(b.edges) != 4:
            non_quad_count += 1
            skews.append(1.0)
            int_skews.append(1.0)
            continue
        tangs = [e.tangents() for e in b.edges]
        angles = [
            interior_angle_from_tangents(tangs[(i - 1) % 4][1], tangs[i][0])
            for i in range(4)
        ]
        conc = any(a >= 179.0 for a in angles)
        c_sk = max((max(angles) - 90.0) / 90.0, (90.0 - min(angles)) / 90.0)
        folded, isk = b.tfi_quality(4)
        sk = 1.0 if folded else min(1.0, max(0.0, c_sk, isk))
        skews.append(sk)
        if conc:
            concave_count += 1
        if folded:
            folded_count += 1
        int_skews.append(isk)
    t_pen = 5000.0 if has_t_junctions(blocks) else 0.0
    return (
        t_pen
        + (non_quad_count * 1000.0)
        + (folded_count * 500.0)
        + (concave_count * 100.0)
        + max(skews)
        + 0.35 * max(int_skews)
        + 0.15 * (sum(skews) / len(skews))
        + 0.02 * len(blocks)
    )


def local_cut_priority(
    e1: List[BoundaryEdge],
    e2: List[BoundaryEdge],
    cut_edge: BoundaryEdge,
) -> float:
    penalty = 0.0
    ortho_bonus = 0.0
    cut_len = dist(cut_edge.p_start, cut_edge.p_end)
    ep_tol = min(1e-2, 0.05 * max(1e-6, cut_len))
    for sub in (e1, e2):
        m = len(sub)
        for i in range(m):
            ang = _corner_angle_deg(sub, i)
            if ang > 182.0:
                penalty += 1.6 + (ang - 180.0) / 100.0
            elif ang < 15.0:
                penalty += 30.0
            elif ang < 35.0:
                penalty += 8.0
            elif ang < 65.0:
                penalty += (65.0 - ang) / 10.0
            if m == 4:
                penalty += abs(ang - 90.0) / 110.0
            if dist(sub[i].p_start, cut_edge.p_start) < ep_tol or dist(sub[i].p_start, cut_edge.p_end) < ep_tol:
                if 75.0 <= ang <= 105.0:
                    ortho_bonus -= 0.45
        if m == 4:
            folded, isk = QuadBlock(sub).tfi_quality(4)
            if folded:
                penalty += 400.0
            penalty += 0.5 * isk

    return penalty + ortho_bonus + (cut_len / 400.0) * 0.20 + 0.04 * (len(e1) + len(e2))


def _edge_tangent_turn_deg(edge: BoundaryEdge) -> float:
    if edge.kind == "line":
        return 0.0
    ts, te = edge.tangents()
    dot = max(-1.0, min(1.0, ts[0] * te[0] + ts[1] * te[1]))
    ang = math.degrees(math.acos(dot))
    pts = edge.samples
    if len(pts) >= 5:
        mid_i = len(pts) // 2
        tm = _norm(pts[mid_i + 1][0] - pts[mid_i - 1][0], pts[mid_i + 1][1] - pts[mid_i - 1][1])
        d1 = math.degrees(math.acos(max(-1.0, min(1.0, ts[0] * tm[0] + ts[1] * tm[1]))))
        d2 = math.degrees(math.acos(max(-1.0, min(1.0, tm[0] * te[0] + tm[1] * te[1]))))
        ang = max(ang, d1 + d2)
    return ang


def _transform_boundary_edge(
    e: BoundaryEdge,
    cx: float,
    cy: float,
    scale: float,
    inverse: bool = False,
) -> BoundaryEdge:
    if abs(scale - 1.0) < 1e-12 and abs(cx) < 1e-12 and abs(cy) < 1e-12:
        return e

    def _xform(pt: Tuple[float, float]) -> Tuple[float, float]:
        if inverse:
            return (pt[0] / scale + cx, pt[1] / scale + cy)
        return ((pt[0] - cx) * scale, (pt[1] - cy) * scale)

    new_cd = None
    if e.kind == "arc" and e.curve_data:
        new_cd = {"via_pt": _xform(e.curve_data["via_pt"])}
    elif e.kind == "bspline" and e.curve_data:
        new_cd = {
            "ctrl_pts": [_xform(p) for p in e.curve_data["ctrl_pts"]],
            "degree": e.curve_data.get("degree", 3),
            "weights": list(e.curve_data["weights"]) if e.curve_data.get("weights") is not None else None,
            "knots": list(e.curve_data["knots"]) if e.curve_data.get("knots") is not None else None,
        }
    return BoundaryEdge(
        p_start=_xform(e.p_start),
        p_end=_xform(e.p_end),
        kind=e.kind,
        samples=[_xform(p) for p in e.samples],
        curve_data=new_cd,
        source_id=e.source_id,
        is_internal_cut=e.is_internal_cut,
    )


def _compute_norm_frame(pts: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    if not pts:
        return 0.0, 0.0, 1.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    if diag > 1e-15 and (diag < 200.0 or diag > 1000.0):
        return cx, cy, 500.0 / diag
    return 0.0, 0.0, 1.0
