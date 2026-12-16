import math
from typing import Dict, List, Optional, Tuple
from sketcher.entities import sample_bspline
from mesher.geometry import (
    BoundaryEdge,
    QuadBlock,
    dist,
    ensure_ccw_edges,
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
    all_pts = [p for e in edges for p in e.samples]
    if not all_pts:
        return 100.0, 40.0
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    diag = max(1e-12, math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
    lens = [dist(e.p_start, e.p_end) for e in edges if dist(e.p_start, e.p_end) > 1e-12 * diag]
    if extra_cuts:
        lens.extend(dist(pa, pb) for pa, pb in extra_cuts if dist(pa, pb) > 1e-12 * diag)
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
    return diag, max(char_w, 1e-6 * diag)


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
    return [_norm(n1[0] + n2[0], n1[1] + n2[1]), n1, n2]


def _pt_on_poly_boundary(pt: Tuple[float, float], dense: List[Tuple[float, float]], tol: float = 1e-4) -> bool:
    m = len(dense)
    return any(on_segment(dense[k], dense[(k + 1) % m], pt, tol=tol) for k in range(m))


def polyline_inside_curved_poly(
    pts: List[Tuple[float, float]],
    dense: List[Tuple[float, float]],
    c_idx: List[int],
    ignore_corner_indices: Tuple[int, ...] = (),
) -> bool:
    if len(pts) < 2:
        return False
    cut_len = dist(pts[0], pts[-1])
    if cut_len < 1e-5:
        return False
    eff_btol = min(0.05, 0.02 * cut_len)
    eff_ctol = min(0.05, 0.03 * cut_len)

    m = len(dense)
    ignore_dense = set()
    for ci in ignore_corner_indices:
        di = c_idx[ci]
        ignore_dense.update(((di - 1) % m, di, (di + 1) % m))

    mid_pt = (0.5 * (pts[0][0] + pts[-1][0]), 0.5 * (pts[0][1] + pts[-1][1])) if len(pts) == 2 else pts[len(pts) // 2]
    if _pt_on_poly_boundary(mid_pt, dense, tol=eff_btol) or not point_in_poly(mid_pt, dense):
        return False
    if len(pts) > 3 and (not point_in_poly(pts[len(pts) // 4], dense) or not point_in_poly(pts[(3 * len(pts)) // 4], dense)):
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
            if is_end and (dist(a, c) < eff_ctol or dist(a, d) < eff_ctol or dist(b, c) < eff_ctol or dist(b, d) < eff_ctol):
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
                ab = BoundaryEdge(
                    pt_a, pt_b, "bspline", sample_bspline(ctrl, degree=3, steps=20),
                    {"ctrl_pts": ctrl, "degree": 3, "weights": None, "knots": None},
                    is_internal_cut=is_internal_cut,
                )
                return ab, ab.reversed()
    ab = BoundaryEdge(pt_a, pt_b, "line", [pt_a, pt_b], is_internal_cut=is_internal_cut)
    return ab, ab.reversed()


def ray_cast_to_curved_boundary(
    origin_idx: int,
    direction: Tuple[float, float],
    edges: List[BoundaryEdge],
    dense: List[Tuple[float, float]],
) -> Optional[Tuple[Tuple[float, float], int, float, float]]:
    n = len(edges)
    ox, oy = edges[origin_idx].p_start
    if math.hypot(direction[0], direction[1]) < EPS:
        return None
    dx, dy = _norm(direction[0], direction[1])
    _, cw = _feature_scale(edges, dense=dense)
    min_edge_len = min(10.0, 0.35 * cw)
    min_t = min(2.0, 0.05 * cw)
    u_min = 0.002 if cw < 20.0 else 0.03
    u_max = 1.0 - u_min

    best = None
    best_t = float("inf")
    for e_idx, edge in enumerate(edges):
        if e_idx == origin_idx or (e_idx + 1) % n == origin_idx or edge.is_internal_cut:
            continue
        pts = edge.samples
        seg_lengths = [dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
        total_len = sum(seg_lengths)
        if total_len < min_edge_len:
            continue
        min_end_d = min(0.05 * total_len, max(0.02 * cw, min(6.0, 0.20 * cw)))
        cum = 0.0
        for k in range(len(pts) - 1):
            ax, ay = pts[k]
            bx, by = pts[k + 1]
            ex, ey = bx - ax, by - ay
            denom = dx * ey - dy * ex
            if abs(denom) > 1e-12:
                rx, ry = ax - ox, ay - oy
                t = (rx * ey - ry * ex) / denom
                u_seg = (rx * dy - ry * dx) / denom
                if min_t < t < best_t and -1e-4 <= u_seg <= 1.0 + 1e-4:
                    u_edge = (cum + max(0.0, min(1.0, u_seg)) * seg_lengths[k]) / total_len
                    hx, hy = ox + t * dx, oy + t * dy
                    if u_min <= u_edge <= u_max and dist((hx, hy), edge.p_start) >= min_end_d and dist((hx, hy), edge.p_end) >= min_end_d:
                        if point_in_poly(((ox + hx) * 0.5, (oy + hy) * 0.5), dense):
                            best_t = t
                            best = ((hx, hy), e_idx, u_edge, t)
            cum += seg_lengths[k]
    return best


def closest_cross_channel_projections(
    origin_idx: int,
    edges: List[BoundaryEdge],
) -> List[Tuple[int, float, float]]:
    n = len(edges)
    ox, oy = edges[origin_idx].p_start
    _, cw = _feature_scale(edges)
    min_edge_len = min(10.0, 0.35 * cw)
    min_d = min(2.0, 0.05 * cw)
    u_min = 0.002 if cw < 20.0 else 0.04
    u_max = 1.0 - u_min
    hits = []
    for e_idx, edge in enumerate(edges):
        if e_idx == origin_idx or (e_idx + 1) % n == origin_idx or edge.is_internal_cut:
            continue
        pts = edge.samples
        seg_lengths = [dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
        total_len = sum(seg_lengths)
        if total_len < min_edge_len:
            continue
        min_end_d = min(0.05 * total_len, max(0.02 * cw, min(6.0, 0.20 * cw)))
        best_u = None
        best_d = float("inf")
        for s in range(2, 9):
            u = s / 10.0
            px, py = edge.eval_u(u)
            if dist((px, py), edge.p_start) >= min_end_d and dist((px, py), edge.p_end) >= min_end_d:
                d = math.hypot(px - ox, py - oy)
                if d < best_d:
                    best_d, best_u = d, u
        cum = 0.0
        for k in range(len(pts) - 1):
            ax, ay = pts[k]
            bx, by = pts[k + 1]
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            if l2 > 1e-18:
                t_seg = max(0.0, min(1.0, ((ox - ax) * vx + (oy - ay) * vy) / l2))
                u = (cum + t_seg * seg_lengths[k]) / total_len
                if u_min <= u <= u_max:
                    px, py = ax + t_seg * vx, ay + t_seg * vy
                    if dist((px, py), edge.p_start) >= min_end_d and dist((px, py), edge.p_end) >= min_end_d:
                        d = math.hypot(px - ox, py - oy)
                        if d < best_d:
                            best_d, best_u = d, u
            cum += seg_lengths[k]
        if best_u is not None and best_d > min_d:
            hits.append((e_idx, best_u, best_d))
    hits.sort(key=lambda h: h[2])
    return hits[:1]


def split_edges_with_cut(
    edges: List[BoundaryEdge],
    idx_a: int,
    idx_b: int,
    cut_ab: BoundaryEdge,
    cut_ba: BoundaryEdge,
) -> Tuple[List[BoundaryEdge], List[BoundaryEdge]]:
    if idx_a > idx_b:
        idx_a, idx_b = idx_b, idx_a
        cut_ab, cut_ba = cut_ba, cut_ab
    return edges[idx_a:idx_b] + [cut_ba], edges[idx_b:] + edges[:idx_a] + [cut_ab]


def _insert_edge_split(
    edges: List[BoundaryEdge],
    edge_idx: int,
    u_param: float,
) -> Tuple[List[BoundaryEdge], Tuple[float, float], int]:
    left_e, sp, right_e = edges[edge_idx].split_at_u(u_param)
    return edges[:edge_idx] + [left_e, right_e] + edges[edge_idx + 1 :], sp, edge_idx + 1


def _pt_key(pt: Tuple[float, float]) -> Tuple[int, int]:
    return (int(round(pt[0] * 1e8)), int(round(pt[1] * 1e8)))


def _edge_undirected_key(e: BoundaryEdge) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    ka, kb, km = _pt_key(e.p_start), _pt_key(e.p_end), _pt_key(e.eval_u(0.5))
    return (ka, kb, km) if ka <= kb else (kb, ka, km)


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
    diag = max(1e-12, math.hypot(max(p[0] for p in all_pts) - min(p[0] for p in all_pts), max(p[1] for p in all_pts) - min(p[1] for p in all_pts))) if all_pts else 100.0
    if min_edge_len == float("inf"):
        min_edge_len = diag
    tol_t = max(1e-10, min(1e-4 * diag, 0.02 * min_edge_len))
    for blk in blocks:
        for e in blk.edges:
            if edge_counts.get(_edge_undirected_key(e), 0) != 1:
                continue
            pts = e.samples
            for cp in all_corners:
                if dist(cp, e.p_start) < tol_t or dist(cp, e.p_end) < tol_t:
                    continue
                for k in range(len(pts) - 1):
                    if on_segment(pts[k], pts[k + 1], cp, tol=tol_t):
                        return True
    return False


def score_solution(blocks: List[QuadBlock], skew_threshold: float = 0.60) -> float:
    if not blocks:
        return 1e9
    skews, int_skews = [], []
    concave_count = folded_count = non_quad_count = 0
    for b in blocks:
        if len(b.edges) != 4:
            non_quad_count += 1
            skews.append(1.0)
            int_skews.append(1.0)
            continue
        tangs = [e.tangents() for e in b.edges]
        angles = [interior_angle_from_tangents(tangs[(i - 1) % 4][1], tangs[i][0]) for i in range(4)]
        if any(a >= 179.0 for a in angles):
            concave_count += 1
        c_sk = max((max(angles) - 90.0) / 90.0, (90.0 - min(angles)) / 90.0)
        folded, isk = b.tfi_quality(4)
        if folded:
            folded_count += 1
        skews.append(1.0 if folded else min(1.0, max(0.0, c_sk, isk)))
        int_skews.append(isk)
    t_pen = 5000.0 if has_t_junctions(blocks) else 0.0
    return (
        t_pen + non_quad_count * 1000.0 + folded_count * 500.0 + concave_count * 100.0
        + max(skews) + 0.35 * max(int_skews) + 0.15 * (sum(skews) / len(skews)) + 0.02 * len(blocks)
    )


def _edge_tangent_turn_deg(edge: BoundaryEdge) -> float:
    if edge.kind == "line":
        return 0.0
    ts, te = edge.tangents()
    ang = math.degrees(math.acos(max(-1.0, min(1.0, ts[0] * te[0] + ts[1] * te[1]))))
    pts = edge.samples
    if len(pts) >= 5:
        mi = len(pts) // 2
        tm = _norm(pts[mi + 1][0] - pts[mi - 1][0], pts[mi + 1][1] - pts[mi - 1][1])
        ang = max(ang, math.degrees(math.acos(max(-1.0, min(1.0, ts[0] * tm[0] + ts[1] * tm[1])))) + math.degrees(math.acos(max(-1.0, min(1.0, tm[0] * te[0] + tm[1] * te[1])))))
    return ang


def _split_high_turn_curved_edges(edges: List[BoundaryEdge], max_turn_deg: float = 40.0) -> List[BoundaryEdge]:
    out: List[BoundaryEdge] = []
    for e in edges:
        if e.kind != "line" and _edge_tangent_turn_deg(e) > max_turn_deg:
            e1, _, e2 = e.split_at_u(0.5)
            out.extend(e1.split_at_u(0.5)[0::2] if _edge_tangent_turn_deg(e1) > max_turn_deg else [e1])
            out.extend(e2.split_at_u(0.5)[0::2] if _edge_tangent_turn_deg(e2) > max_turn_deg else [e2])
        else:
            out.append(e)
    return out


def local_cut_priority(e1: List[BoundaryEdge], e2: List[BoundaryEdge], cut_edge: BoundaryEdge) -> float:
    penalty = ortho_bonus = 0.0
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


def _generate_cut_candidates_between(
    edges: List[BoundaryEdge],
    dense: List[Tuple[float, float]],
    c_idx: List[int],
    idx_a: int,
    idx_b: int,
    new_splits: List[Tuple[float, float]],
    curved_cuts: bool = True,
    bonus: float = 0.0,
) -> List[tuple]:
    out = []
    pt_a, pt_b = edges[idx_a].p_start, edges[idx_b].p_start
    if dist(pt_a, pt_b) < 1e-4:
        return out
    split_pen = 0.20 * len(new_splits)
    if polyline_inside_curved_poly([pt_a, pt_b], dense, c_idx, (idx_a, idx_b)):
        ab, ba = make_cut_edge_pair(pt_a, pt_b, is_internal_cut=True)
        e1, e2 = split_edges_with_cut(edges, idx_a, idx_b, ab, ba)
        if len(e1) >= 4 and len(e2) >= 4:
            out.append((local_cut_priority(e1, e2, ab) + split_pen + bonus, e1, e2, new_splits, ab))
        return out
    if not curved_cuts:
        return out
    for da in _inward_normals_at_corner(edges, idx_a)[:2]:
        for db in _inward_normals_at_corner(edges, idx_b)[:2]:
            ab, ba = make_cut_edge_pair(pt_a, pt_b, da, db, dense, c_idx, (idx_a, idx_b), 0.30, True)
            if ab.kind == "bspline":
                e1, e2 = split_edges_with_cut(edges, idx_a, idx_b, ab, ba)
                if len(e1) >= 4 and len(e2) >= 4:
                    out.append((local_cut_priority(e1, e2, ab) + split_pen + 0.15 + bonus, e1, e2, new_splits, ab))
                    return out
    return out


def _try_internal_point_y_splits(
    edges: List[BoundaryEdge],
    dense: List[Tuple[float, float]],
    c_idx: List[int],
    helper_pts: Optional[List[Tuple[float, float]]] = None,
) -> List[Tuple[float, List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]]:
    n = len(edges)
    results = []

    def _build_3way(work_edges, w_dense, w_cidx, idxs, extra_splits):
        i0, i1, i2 = idxs
        p0, p1, p2 = work_edges[i0].p_start, work_edges[i1].p_start, work_edges[i2].p_start
        m_cands = [hp for hp in (helper_pts or []) if point_in_poly(hp, w_dense)]
        tc = ((p0[0] + p1[0] + p2[0]) / 3.0, (p0[1] + p1[1] + p2[1]) / 3.0)
        m_cands.append(tc)
        if w_dense:
            dc = (sum(p[0] for p in w_dense) / len(w_dense), sum(p[1] for p in w_dense) / len(w_dense))
            m_cands.extend((dc, (0.5 * tc[0] + 0.5 * dc[0], 0.5 * tc[1] + 0.5 * dc[1])))
        for M in m_cands:
            if not point_in_poly(M, w_dense):
                continue
            cuts_m, revs_m, ok = [], [], True
            for idx_k, pk in ((i0, p0), (i1, p1), (i2, p2)):
                if not polyline_inside_curved_poly([pk, M], w_dense, w_cidx, (idx_k,)):
                    ok = False
                    break
                cf, cr = make_cut_edge_pair(pk, M, is_internal_cut=True)
                cuts_m.append(cf)
                revs_m.append(cr)
            if ok:
                blks = [
                    QuadBlock([work_edges[i0], work_edges[(i0 + 1) % 6], cuts_m[1], revs_m[0]]),
                    QuadBlock([work_edges[i1], work_edges[(i1 + 1) % 6], cuts_m[2], revs_m[1]]),
                    QuadBlock([work_edges[i2], work_edges[(i2 + 1) % 6], cuts_m[0], revs_m[2]]),
                ]
                results.append((score_solution(blks), blks, extra_splits, cuts_m))

    if n == 6:
        _build_3way(edges, dense, c_idx, (0, 2, 4), [])
        _build_3way(edges, dense, c_idx, (1, 3, 5), [])
    elif n == 5:
        for e_idx in range(5):
            if not edges[e_idx].is_internal_cut:
                ext, sp, _ = _insert_edge_split(edges, e_idx, 0.5)
                ed, ec = flatten_edges_with_corner_map(ext)
                _build_3way(ext, ed, ec, (0, 2, 4), [sp])
                _build_3way(ext, ed, ec, (1, 3, 5), [sp])
    return results


def curve_internal_cuts(blocks: List[QuadBlock], cuts: List[BoundaryEdge]) -> Tuple[List[QuadBlock], List[BoundaryEdge]]:
    if not cuts or not blocks:
        return blocks, cuts
    new_cuts = list(cuts)
    angles = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
    for _ in range(2):
        for c_idx, cut in enumerate(new_cuts):
            A, B = cut.p_start, cut.p_end
            d = dist(A, B)
            if d < 1e-3:
                continue
            cx, cy = (B[0] - A[0]) / d, (B[1] - A[1]) / d
            ep_tol = min(1e-2, 0.05 * d)
            refs = []
            for b_i, blk in enumerate(blocks):
                for e_i, e in enumerate(blk.edges):
                    if dist(e.p_start, A) < ep_tol and dist(e.p_end, B) < ep_tol:
                        refs.append((b_i, e_i, False))
                    elif dist(e.p_start, B) < ep_tol and dist(e.p_end, A) < ep_tol:
                        refs.append((b_i, e_i, True))
            if not refs:
                continue
            affected = list({b_i for b_i, _, _ in refs})
            other_edges = [blocks[b_i].edges[e_i] for b_i in affected for e_i in range(len(blocks[b_i].edges)) if (b_i, e_i, False) not in refs and (b_i, e_i, True) not in refs]
            best_sc = score_solution([blocks[b_i] for b_i in affected])
            best_edge = cut
            for deg_a in angles:
                da = _rot2d(cx, cy, deg_a)
                for deg_b in angles:
                    if deg_a == 0.0 and deg_b == 0.0:
                        continue
                    db = _rot2d(-cx, -cy, deg_b)
                    for h_sc in (0.22, 0.30):
                        ctrl = [A, (A[0] + h_sc * d * da[0], A[1] + h_sc * d * da[1]), (B[0] + h_sc * d * db[0], B[1] + h_sc * d * db[1]), B]
                        fast_pts = sample_bspline(ctrl, degree=3, steps=16)
                        crosses = False
                        for s in range(len(fast_pts) - 1):
                            p1, p2 = fast_pts[s], fast_pts[s + 1]
                            t_ep = min(1e-2, 0.05 * max(1e-6, dist(p1, p2)))
                            for oe in other_edges:
                                for k in range(len(oe.samples) - 1):
                                    q1, q2 = oe.samples[k], oe.samples[k + 1]
                                    if min(dist(p1, q1), dist(p1, q2), dist(p2, q1), dist(p2, q2)) >= t_ep and segments_properly_intersect(p1, p2, q1, q2):
                                        crosses = True
                                        break
                                if crosses:
                                    break
                            if crosses:
                                break
                        if crosses:
                            continue
                        cand_ab = BoundaryEdge(A, B, "bspline", fast_pts, {"ctrl_pts": ctrl, "degree": 3, "weights": None, "knots": None}, is_internal_cut=True)
                        cand_ba = cand_ab.reversed()
                        saved = [(b_i, e_i, blocks[b_i].edges[e_i]) for b_i, e_i, _ in refs]
                        for b_i, e_i, rev in refs:
                            blocks[b_i].edges[e_i] = cand_ba if rev else cand_ab
                        sc = score_solution([blocks[b_i] for b_i in affected])
                        if sc < best_sc - 1e-4:
                            best_sc = sc
                            best_edge = BoundaryEdge(A, B, "bspline", sample_bspline(ctrl, degree=3, steps=24), {"ctrl_pts": ctrl, "degree": 3, "weights": None, "knots": None}, is_internal_cut=True)
                        for b_i, e_i, orig_e in saved:
                            blocks[b_i].edges[e_i] = orig_e
            best_rev = best_edge.reversed()
            for b_i, e_i, rev in refs:
                blocks[b_i].edges[e_i] = best_rev if rev else best_edge
            new_cuts[c_idx] = best_edge
    return blocks, new_cuts


def _solve_blocks_straight(
    edges: List[BoundaryEdge],
    allow_raycast: bool = True,
    curved_cuts: bool = False,
    helper_pts: Optional[List[Tuple[float, float]]] = None,
    depth: int = 0,
) -> Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]:
    n = len(edges)
    dense, c_idx = flatten_edges_with_corner_map(edges)
    if n == 4:
        return [QuadBlock(edges)], [], []

    v_candidates, s_candidates = [], []
    if n % 2 == 0:
        for i in range(n):
            for d in range(3, n - 2, 2):
                j = (i + d) % n
                if i < j:
                    v_candidates.extend(_generate_cut_candidates_between(edges, dense, c_idx, i, j, [], curved_cuts=curved_cuts))
        if allow_raycast:
            for i in range(n):
                ang = _corner_angle_deg(edges, i)
                if ang > 182.0 or edges[i].kind != "line" or edges[(i - 1) % n].kind != "line" or 175.0 <= ang <= 185.0:
                    _, t_in = edges[(i - 1) % n].tangents()
                    t_out, _ = edges[i].tangents()
                    seen_splits = []
                    for ray_dir in (t_in, (-t_out[0], -t_out[1]), (-t_in[1], t_in[0]), (-t_out[1], t_out[0]), (t_in[0] - t_out[0], t_in[1] - t_out[1])):
                        hit = ray_cast_to_curved_boundary(i, ray_dir, edges, dense)
                        if hit and not any(se == hit[1] and abs(su - hit[2]) < 0.05 for se, su in seen_splits):
                            seen_splits.append((hit[1], hit[2]))
                    for edge_idx, u_param, _ in closest_cross_channel_projections(i, edges):
                        if not any(se == edge_idx and abs(su - u_param) < 0.05 for se, su in seen_splits):
                            seen_splits.append((edge_idx, u_param))
                    for edge_idx, u_param in seen_splits[:4]:
                        ext_edges, sp, p_idx = _insert_edge_split(edges, edge_idx, u_param)
                        ed, ec = flatten_edges_with_corner_map(ext_edges)
                        v_idx = i + 1 if i > edge_idx else i
                        s_candidates.extend(_generate_cut_candidates_between(ext_edges, ed, ec, v_idx, p_idx, [sp], curved_cuts=curved_cuts, bonus=-0.25 if ang > 195.0 else 0.0))
    else:
        for i in range(n):
            for d in range(3, n - 2):
                j = (i + d) % n
                if i < j:
                    v_candidates.extend(_generate_cut_candidates_between(edges, dense, c_idx, i, j, [], curved_cuts=curved_cuts))
        ray_opts = []
        if allow_raycast:
            for i in range(n):
                ang = _corner_angle_deg(edges, i)
                if ang > 168.0 or edges[i].kind != "line" or edges[(i - 1) % n].kind != "line" or 175.0 <= ang <= 185.0:
                    _, t_in = edges[(i - 1) % n].tangents()
                    t_out, _ = edges[i].tangents()
                    for ray_dir in (t_in, (-t_out[0], -t_out[1]), (-t_in[1], t_in[0]), (-t_out[1], t_out[0]), (-t_in[1] - t_out[1], t_in[0] + t_out[0])):
                        hit = ray_cast_to_curved_boundary(i, ray_dir, edges, dense)
                        if hit:
                            ray_opts.append((hit[1], hit[2], i))
                    for edge_idx, u_param, _ in closest_cross_channel_projections(i, edges):
                        ray_opts.append((edge_idx, u_param, i))
        outer_lens = sorted([e_i for e_i in range(n) if not edges[e_i].is_internal_cut], key=lambda e_i: dist(edges[e_i].p_start, edges[e_i].p_end), reverse=True)
        mid_opts = [(e_idx, 0.5, None) for e_idx in outer_lens[:4]]
        uniq_ray = []
        for e_idx, u_param, pref_v in ray_opts:
            if not any(ue == e_idx and abs(uu - u_param) < 0.05 and up == pref_v for ue, uu, up in uniq_ray):
                uniq_ray.append((e_idx, u_param, pref_v))
        for e_idx, u_param, pref_v in uniq_ray[:8] + mid_opts[:4]:
            ext_edges, sp_pt, p_idx = _insert_edge_split(edges, e_idx, u_param)
            ed, ec = flatten_edges_with_corner_map(ext_edges)
            m = n + 1
            for d in range(3, m - 2, 2):
                j = (p_idx + d) % m
                v_sh = (pref_v + 1 if pref_v > e_idx else pref_v) if pref_v is not None else None
                s_candidates.extend(_generate_cut_candidates_between(ext_edges, ed, ec, p_idx, j, [sp_pt], curved_cuts=curved_cuts, bonus=-0.45 if (v_sh is not None and j == v_sh) else 0.0))

    v_candidates.sort(key=lambda c: c[0])
    s_candidates.sort(key=lambda c: c[0])
    top_k = (v_candidates[:2] + s_candidates[:3]) if depth == 0 else ((v_candidates[:2] + s_candidates[:2]) if depth == 1 else (v_candidates[:1] + s_candidates[:1]))
    top_k.sort(key=lambda c: c[0])
    top_k = top_k[: (4 if depth == 0 else (3 if depth == 1 else 2))]

    best_result, best_score = None, float("inf")
    for _, e1, e2, new_sp, new_cut in top_k:
        b1, sp1, c1 = _solve_blocks_straight(e1, allow_raycast, curved_cuts, helper_pts, depth + 1)
        b2, sp2, c2 = _solve_blocks_straight(e2, allow_raycast, curved_cuts, helper_pts, depth + 1)
        all_blocks = b1 + b2
        sc = score_solution(all_blocks)
        if sc < best_score:
            best_score = sc
            best_result = (all_blocks, new_sp + sp1 + sp2, [new_cut] + c1 + c2)

    interior_hps = [hp for hp in (helper_pts or []) if point_in_poly(hp, dense)]
    if n in (5, 6) and depth <= 2 and (best_result is None or best_score > 0.25 or interior_hps):
        for _, blks, y_sp, y_cuts in _try_internal_point_y_splits(edges, dense, c_idx, helper_pts=helper_pts):
            sc = score_solution(blks)
            if sc < best_score or (interior_hps and depth == 0 and not any(b.is_tfi_folded() for b in blks) and sc < best_score + 0.35):
                best_score = sc
                best_result = (blks, y_sp, y_cuts)

    return best_result if best_result is not None else ([QuadBlock(edges)], [], [])


def _apply_cuts_arrangement(
    edges: List[BoundaryEdge],
    raw_cuts: List[Tuple[Tuple[float, float], Tuple[float, float]]],
    helper_pts: Optional[List[Tuple[float, float]]] = None,
    allow_raycast: bool = True,
    curved_cuts: bool = False,
    solve_subfaces: bool = True,
) -> Optional[Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]]:
    dense, _ = flatten_edges_with_corner_map(edges)
    orig_area = abs(signed_area(dense))
    if orig_area < 1e-12:
        return None

    diag, char_w = _feature_scale(edges, extra_cuts=raw_cuts, dense=dense, orig_area=orig_area)
    snap_tol = min(1.5, 0.10 * char_w)
    min_cut_len = min(1.5, 0.05 * char_w)
    min_sub_cut = min(1.0, 0.04 * char_w)
    v_tol = min(0.5, 0.02 * char_w)
    end_snap_tol = min(1.0, 0.05 * char_w)
    b_mid_tol = min(0.5, 0.02 * char_w)
    t_junc_tol = min(0.4, 0.02 * char_w)
    min_face_area = min(1.0, 1e-4 * orig_area)

    edge_splits: Dict[int, List[float]] = {}
    outer_split_pts: List[Tuple[float, float]] = []

    def _snap_to_boundary(pt: Tuple[float, float]) -> Tuple[Tuple[float, float], bool]:
        for edge in edges:
            if dist(pt, edge.p_start) <= snap_tol:
                return edge.p_start, True
            if dist(pt, edge.p_end) <= snap_tol:
                return edge.p_end, True
        best_d, best_hit = snap_tol, None
        for e_idx, edge in enumerate(edges):
            pts = edge.samples
            seg_lengths = [dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
            total_len = sum(seg_lengths)
            if total_len < EPS:
                continue
            cum = 0.0
            for k in range(len(pts) - 1):
                ax, ay = pts[k]
                bx, by = pts[k + 1]
                vx, vy = bx - ax, by - ay
                l2 = vx * vx + vy * vy
                t = max(0.0, min(1.0, ((pt[0] - ax) * vx + (pt[1] - ay) * vy) / l2)) if l2 > 1e-18 else 0.0
                px, py = ax + t * vx, ay + t * vy
                d = math.hypot(pt[0] - px, pt[1] - py)
                u_edge = (cum + t * seg_lengths[k]) / total_len
                if d < best_d and 0.002 <= u_edge <= 0.998:
                    best_d = d
                    best_hit = (e_idx, u_edge, edge.eval_u(u_edge), total_len)
                cum += seg_lengths[k]
        if best_hit is not None:
            e_idx, u_edge, hp, e_len = best_hit
            min_sep = min(2.0, 0.06 * char_w, 0.05 * e_len)
            if not any(abs(u0 - u_edge) * e_len < min_sep for u0 in edge_splits.get(e_idx, [])):
                edge_splits.setdefault(e_idx, []).append(u_edge)
                if not any(dist(hp, sp0) < end_snap_tol for sp0 in outer_split_pts):
                    outer_split_pts.append(hp)
            return hp, True
        return pt, False

    interior_hps: List[Tuple[float, float]] = []
    if helper_pts:
        for hp in helper_pts:
            _, did_snap = _snap_to_boundary(hp)
            if not did_snap and point_in_poly(hp, dense):
                interior_hps.append(hp)

    work_cuts = list(raw_cuts)
    if not work_cuts and interior_hps and not edge_splits:
        if len(edges) == 4:
            for hp in interior_hps:
                for e_obj in edges:
                    mp = e_obj.eval_u(0.5)
                    dx_m, dy_m = _norm(mp[0] - hp[0], mp[1] - hp[1])
                    work_cuts.append((hp, (hp[0] + 2.0 * diag * dx_m, hp[1] + 2.0 * diag * dy_m)))
        elif len(edges) >= 7:
            for hp in interior_hps:
                for dx_m, dy_m in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                    work_cuts.append((hp, (hp[0] + 2.0 * diag * dx_m, hp[1] + 2.0 * diag * dy_m)))

    cleaned_cuts: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for pa, pb in work_cuts:
        if dist(pa, pb) < min_cut_len:
            continue
        pa, _ = _snap_to_boundary(pa)
        pb, _ = _snap_to_boundary(pb)
        if dist(pa, pb) < min_cut_len:
            continue
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        ts = [0.0, 1.0]
        for e_idx, edge in enumerate(edges):
            pts = edge.samples
            seg_lengths = [dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
            total_len = sum(seg_lengths)
            if total_len < EPS:
                continue
            min_sep = min(2.0, 0.06 * char_w, 0.05 * total_len)
            cum = 0.0
            for k in range(len(pts) - 1):
                ax, ay = pts[k]
                bx, by = pts[k + 1]
                ex, ey = bx - ax, by - ay
                denom = dx * ey - dy * ex
                if abs(denom) > 1e-12:
                    rx, ry = ax - pa[0], ay - pa[1]
                    t_cut = (rx * ey - ry * ex) / denom
                    u_seg = (rx * dy - ry * dx) / denom
                    if 1e-4 < t_cut < 1.0 - 1e-4 and -1e-4 <= u_seg <= 1.0 + 1e-4:
                        u_edge = (cum + max(0.0, min(1.0, u_seg)) * seg_lengths[k]) / total_len
                        hx, hy = pa[0] + t_cut * dx, pa[1] + t_cut * dy
                        if dist((hx, hy), edge.p_start) < end_snap_tol or dist((hx, hy), edge.p_end) < end_snap_tol:
                            ts.append(t_cut)
                        elif 0.002 <= u_edge <= 0.998:
                            ts.append(t_cut)
                            if not any(abs(u0 - u_edge) * total_len < min_sep for u0 in edge_splits.get(e_idx, [])):
                                edge_splits.setdefault(e_idx, []).append(u_edge)
                                if not any(dist((hx, hy), sp0) < end_snap_tol for sp0 in outer_split_pts):
                                    outer_split_pts.append((hx, hy))
                cum += seg_lengths[k]

        ts = sorted(set(round(t, 7) for t in ts))
        for k in range(len(ts) - 1):
            t0, t1 = ts[k], ts[k + 1]
            if t1 - t0 < 1e-5:
                continue
            sa, sb = (pa[0] + t0 * dx, pa[1] + t0 * dy), (pa[0] + t1 * dx, pa[1] + t1 * dy)
            if dist(sa, sb) < min_cut_len:
                continue
            mid = (0.5 * (sa[0] + sb[0]), 0.5 * (sa[1] + sb[1]))
            if not _pt_on_poly_boundary(mid, dense, tol=b_mid_tol) and point_in_poly(mid, dense):
                cleaned_cuts.append((sa, sb))

    if not cleaned_cuts and not edge_splits:
        return None

    split_outer: List[BoundaryEdge] = []
    for e_idx, edge in enumerate(edges):
        cur, prev_u = edge, 0.0
        for u in sorted(edge_splits.get(e_idx, [])):
            denom = 1.0 - prev_u
            if denom < 1e-5:
                continue
            u_local = max(0.002, min(0.998, (u - prev_u) / denom))
            if cur.kind == "line":
                sp = (cur.p_start[0] + u_local * (cur.p_end[0] - cur.p_start[0]), cur.p_start[1] + u_local * (cur.p_end[1] - cur.p_start[1]))
                left_e = BoundaryEdge(cur.p_start, sp, "line", [cur.p_start, sp], source_id=cur.source_id, is_internal_cut=cur.is_internal_cut)
                right_e = BoundaryEdge(sp, cur.p_end, "line", [sp, cur.p_end], source_id=cur.source_id, is_internal_cut=cur.is_internal_cut)
            else:
                left_e, _, right_e = cur.split_at_u(u_local)
            split_outer.append(left_e)
            cur, prev_u = right_e, u
        split_outer.append(cur)

    if not cleaned_cuts:
        if len(split_outer) == len(edges):
            return None
        if not solve_subfaces:
            return [QuadBlock(split_outer)], outer_split_pts, []
        b, sp, ct = _solve_blocks_core(split_outer, allow_raycast=allow_raycast, curved_cuts=curved_cuts, helper_pts=helper_pts, depth=0)
        return b, outer_split_pts + sp, ct

    outer_pts = [be.p_start for be in split_outer] + [be.p_end for be in split_outer]

    def _snap_to_outer(pt: Tuple[float, float]) -> Tuple[float, float]:
        best_op, best_d = pt, snap_tol
        for op in outer_pts:
            d = dist(pt, op)
            if d <= best_d:
                best_d, best_op = d, op
        return best_op

    cleaned_cuts = [(_snap_to_outer(a), _snap_to_outer(b)) for a, b in cleaned_cuts]
    cut_ts: List[List[float]] = [[0.0, 1.0] for _ in cleaned_cuts]
    for i in range(len(cleaned_cuts)):
        a, b = cleaned_cuts[i]
        la = dist(a, b)
        if la < EPS:
            continue
        for j in range(i + 1, len(cleaned_cuts)):
            c, d = cleaned_cuts[j]
            lb = dist(c, d)
            if lb < EPS:
                continue
            ax, ay = b[0] - a[0], b[1] - a[1]
            cx, cy = d[0] - c[0], d[1] - c[1]
            denom = ax * cy - ay * cx
            if abs(denom) > 1e-12:
                rx, ry = c[0] - a[0], c[1] - a[1]
                ti, tj = (rx * cy - ry * cx) / denom, (rx * ay - ry * ax) / denom
                if 0.002 < ti < 0.998 and 0.002 < tj < 0.998:
                    cut_ts[i].append(ti)
                    cut_ts[j].append(tj)
            for ep in (c, d):
                if dist(ep, a) > min_sub_cut and dist(ep, b) > min_sub_cut and on_segment(a, b, ep, tol=t_junc_tol):
                    ti = ((ep[0] - a[0]) * ax + (ep[1] - a[1]) * ay) / (la * la)
                    if 0.002 < ti < 0.998:
                        cut_ts[i].append(ti)
            for ep in (a, b):
                if dist(ep, c) > min_sub_cut and dist(ep, d) > min_sub_cut and on_segment(c, d, ep, tol=t_junc_tol):
                    tj = ((ep[0] - c[0]) * cx + (ep[1] - c[1]) * cy) / (lb * lb)
                    if 0.002 < tj < 0.998:
                        cut_ts[j].append(tj)

    cut_edges_list: List[BoundaryEdge] = []
    seen_cut_keys = set()
    for idx_c, (a, b) in enumerate(cleaned_cuts):
        ts = sorted(set(round(t, 7) for t in cut_ts[idx_c]))
        pts_c = [(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) for t in ts]
        for k in range(len(pts_c) - 1):
            pa, pb = pts_c[k], pts_c[k + 1]
            if dist(pa, pb) < min_sub_cut:
                continue
            be, _ = make_cut_edge_pair(pa, pb, is_internal_cut=True)
            uk = _edge_undirected_key(be)
            if uk not in seen_cut_keys:
                seen_cut_keys.add(uk)
                cut_edges_list.append(be)

    while cut_edges_list:
        tmp_verts: List[Tuple[float, float]] = []

        def _tvid(pt):
            for vi, q in enumerate(tmp_verts):
                if dist(pt, q) < v_tol:
                    return vi
            tmp_verts.append(pt)
            return len(tmp_verts) - 1

        deg: Dict[int, int] = {}
        c_vids = []
        for be in split_outer:
            va, vb = _tvid(be.p_start), _tvid(be.p_end)
            deg[va], deg[vb] = deg.get(va, 0) + 1, deg.get(vb, 0) + 1
        for be in cut_edges_list:
            va, vb = _tvid(be.p_start), _tvid(be.p_end)
            deg[va], deg[vb] = deg.get(va, 0) + 1, deg.get(vb, 0) + 1
            c_vids.append((va, vb))
        kept = [be for be, (va, vb) in zip(cut_edges_list, c_vids) if deg.get(va, 0) >= 2 and deg.get(vb, 0) >= 2]
        if len(kept) == len(cut_edges_list):
            break
        cut_edges_list = kept

    if not cut_edges_list:
        return None

    all_edges = split_outer + cut_edges_list
    verts: List[Tuple[float, float]] = []

    def _vid(pt):
        for vi, q in enumerate(verts):
            if dist(pt, q) < v_tol:
                return vi
        verts.append(pt)
        return len(verts) - 1

    edge_verts: List[Tuple[int, int]] = []
    out_he: Dict[int, List[Tuple[int, int]]] = {}
    dir_out: Dict[Tuple[int, int], Tuple[float, float]] = {}
    sec_out: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for e_i, be in enumerate(all_edges):
        va, vb = _vid(be.p_start), _vid(be.p_end)
        edge_verts.append((va, vb))
        if va == vb:
            continue
        ts, te = be.tangents()
        sf, sb = be.samples[min(1, len(be.samples) - 1)], be.samples[max(0, len(be.samples) - 2)]
        dir_out[(e_i, 1)], dir_out[(e_i, -1)] = ts, (-te[0], -te[1])
        sec_out[(e_i, 1)] = _norm(sf[0] - be.p_start[0], sf[1] - be.p_start[1])
        sec_out[(e_i, -1)] = _norm(sb[0] - be.p_end[0], sb[1] - be.p_end[1])
        out_he.setdefault(va, []).append((e_i, 1))
        out_he.setdefault(vb, []).append((e_i, -1))

    if any(len(v_hes) < 2 for v_hes in out_he.values()):
        return None

    def _next_he(h):
        e_i, s = h
        v = edge_verts[e_i][1] if s > 0 else edge_verts[e_i][0]
        rev_h = (e_i, -s)
        dr, sr = dir_out[rev_h], sec_out[rev_h]
        cands = [c for c in out_he.get(v, []) if c != rev_h]
        if not cands:
            return None

        def _ang(dc, ref):
            a = math.atan2(dc[0] * ref[1] - dc[1] * ref[0], dc[0] * ref[0] + dc[1] * ref[1])
            return a + 2.0 * math.pi if a < 0.0 else a

        return min(cands, key=lambda c: (round(_ang(dir_out[c], dr), 3), _ang(sec_out[c], sr)))

    hes = [(i, sg) for i in range(len(all_edges)) if edge_verts[i][0] != edge_verts[i][1] for sg in (1, -1)]
    visited = set()
    sub_faces: List[List[BoundaryEdge]] = []
    face_area_sum, max_steps = 0.0, len(all_edges) * 2 + 4
    for h0 in hes:
        if h0 in visited:
            continue
        loop, h, steps = [], h0, 0
        while h is not None and h not in visited and steps < max_steps:
            visited.add(h)
            loop.append(h)
            h = _next_he(h)
            steps += 1
        if h != h0 or len(loop) < 3 or any((ei, -sg) in loop for (ei, sg) in loop):
            continue
        f_edges, fdense = [], []
        for ei, sg in loop:
            be = all_edges[ei] if sg > 0 else all_edges[ei].reversed()
            f_edges.append(be)
            fdense.extend(be.samples[:-1])
        ar = signed_area(fdense)
        if ar > min_face_area:
            if solve_subfaces and len(f_edges) < 4:
                return None
            sub_faces.append(ensure_ccw_edges(f_edges))
            face_area_sum += ar

    if not sub_faces or abs(face_area_sum - orig_area) > 0.05 * orig_area:
        return None

    final_blocks: List[QuadBlock] = []
    extra_splits, extra_cuts = list(outer_split_pts), list(cut_edges_list)
    for f_edges in sub_faces:
        if len(f_edges) == 4 or not solve_subfaces:
            final_blocks.append(QuadBlock(f_edges))
        else:
            fdense, _ = flatten_edges_with_corner_map(f_edges)
            sub_helpers = [hp for hp in (helper_pts or []) if point_in_poly(hp, fdense)]
            b, sp, ct = _solve_blocks_core(
                f_edges, allow_raycast=allow_raycast, curved_cuts=curved_cuts, helper_pts=sub_helpers or None, depth=1
            )
            final_blocks.extend(b)
            extra_splits.extend(sp)
            extra_cuts.extend(ct)

    if solve_subfaces and (any(len(b.edges) != 4 for b in final_blocks) or has_t_junctions(final_blocks)):
        return None
    return final_blocks, extra_splits, extra_cuts


def _try_reflex_ray_arrangement(
    edges: List[BoundaryEdge],
    allow_raycast: bool,
    curved_cuts: bool,
    helper_pts: Optional[List[Tuple[float, float]]] = None,
) -> Optional[Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]]:
    n = len(edges)
    if n < 5 and not helper_pts:
        return None
    dense, c_idx = flatten_edges_with_corner_map(edges)
    orig_area = abs(signed_area(dense))
    if orig_area < 1e-12:
        return None

    _, char_w = _feature_scale(edges, dense=dense, orig_area=orig_area)
    eps_step = min(0.5, 0.05 * char_w)
    min_t = min(1.5, 0.05 * char_w)
    b_mid_tol = min(0.5, 0.02 * char_w)

    rays: List[Tuple[int, Tuple[float, float], Tuple[float, float]]] = []
    for i in range(n):
        ang = _corner_angle_deg(edges, i)
        _, t_in = edges[(i - 1) % n].tangents()
        t_out, _ = edges[i].tangents()
        p0 = edges[i].p_start
        if ang > 195.0:
            for dvec in (t_in, (-t_out[0], -t_out[1])):
                dn = _norm(dvec[0], dvec[1])
                if point_in_poly((p0[0] + eps_step * dn[0], p0[1] + eps_step * dn[1]), dense):
                    rays.append((i, p0, dn))
        elif 175.0 <= ang <= 185.0:
            dn = _norm(-t_in[1], t_in[0])
            if point_in_poly((p0[0] + eps_step * dn[0], p0[1] + eps_step * dn[1]), dense):
                rays.append((i, p0, dn))

    if helper_pts:
        for hp in helper_pts:
            if point_in_poly(hp, dense):
                for dn in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
                    rays.append((-1, hp, dn))

    if not rays:
        return None

    raw_cuts: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for orig_i, (ox, oy), (dx, dy) in rays:
        best_t, best_hp = float("inf"), None
        for edge in edges:
            pts = edge.samples
            for k in range(len(pts) - 1):
                ax, ay = pts[k]
                bx, by = pts[k + 1]
                ex, ey = bx - ax, by - ay
                denom = dx * ey - dy * ex
                if abs(denom) > 1e-12:
                    rx, ry = ax - ox, ay - oy
                    t = (rx * ey - ry * ex) / denom
                    u_seg = (rx * dy - ry * dx) / denom
                    if min_t < t < best_t and -1e-4 <= u_seg <= 1.0 + 1e-4:
                        hx, hy = ox + t * dx, oy + t * dy
                        mid = ((ox + hx) * 0.5, (oy + hy) * 0.5)
                        if not _pt_on_poly_boundary(mid, dense, tol=b_mid_tol) and point_in_poly(mid, dense):
                            best_t, best_hp = t, (hx, hy)
        if best_hp is not None and dist((ox, oy), best_hp) >= min_t:
            ig = (orig_i,) if orig_i >= 0 else ()
            if polyline_inside_curved_poly([(ox, oy), best_hp], dense, c_idx, ig):
                raw_cuts.append(((ox, oy), best_hp))

    if not raw_cuts:
        return None
    return _apply_cuts_arrangement(
        edges, raw_cuts, helper_pts=helper_pts, allow_raycast=allow_raycast, curved_cuts=curved_cuts, solve_subfaces=True
    )


def _solve_blocks_core(
    edges: List[BoundaryEdge],
    allow_raycast: bool = True,
    curved_cuts: bool = False,
    helper_pts: Optional[List[Tuple[float, float]]] = None,
    depth: int = 0,
) -> Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]:
    blocks, splits, cuts = _solve_blocks_straight(
        edges, allow_raycast=allow_raycast, curved_cuts=curved_cuts, helper_pts=helper_pts, depth=depth
    )
    if allow_raycast and (len(edges) >= 5 or helper_pts):
        arr = _try_reflex_ray_arrangement(edges, allow_raycast=allow_raycast, curved_cuts=curved_cuts, helper_pts=helper_pts)
        if arr is not None and score_solution(arr[0]) < score_solution(blocks) - 1e-4:
            blocks, splits, cuts = arr
    return blocks, splits, cuts


def _solve_blocks_with_holes(
    outer_edges: List[BoundaryEdge],
    hole_loops: List[List[BoundaryEdge]],
    allow_raycast: bool = True,
    curved_cuts: bool = True,
    helper_pts: Optional[List[Tuple[float, float]]] = None,
    helper_lines: Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    manual_only: bool = False,
) -> Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]:
    outer_dense, _ = flatten_edges_with_corner_map(outer_edges)
    hole_denses = [flatten_edges_with_corner_map(hl)[0] for hl in hole_loops]
    outer_area = abs(signed_area(outer_dense))
    fluid_area = outer_area - sum(abs(signed_area(hd)) for hd in hole_denses)
    if fluid_area < 1e-12:
        return [QuadBlock(outer_edges)], [], []

    all_targets = list(outer_edges) + [e for hl in hole_loops for e in hl]
    _, char_w = _feature_scale(all_targets, extra_cuts=helper_lines, dense=outer_dense, orig_area=fluid_area)
    snap_tol = min(2.0, 0.10 * char_w)
    min_cut_len = min(1.5, 0.05 * char_w)
    v_tol = min(0.5, 0.02 * char_w)

    def _seg_clear(pa, pb, existing=None):
        clen = dist(pa, pb)
        if clen < min_cut_len:
            return False
        ep_t, sg_t = min(1.5, 0.05 * clen), min(0.8, 0.025 * clen)
        for t in (0.25, 0.5, 0.75):
            pm = (pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1]))
            if not point_in_poly(pm, outer_dense) or any(point_in_poly(pm, hd) for hd in hole_denses):
                return False
        for poly in [outer_dense] + hole_denses:
            for k in range(len(poly)):
                c, d = poly[k], poly[(k + 1) % len(poly)]
                if min(dist(pa, c), dist(pa, d), dist(pb, c), dist(pb, d)) >= ep_t:
                    if on_segment(pa, pb, c, tol=sg_t) or on_segment(pa, pb, d, tol=sg_t) or segments_properly_intersect(pa, pb, c, d):
                        return False
        for ca, cb in (existing or ()):
            if min(dist(pa, ca), dist(pa, cb), dist(pb, ca), dist(pb, cb)) >= ep_t and segments_properly_intersect(pa, pb, ca, cb):
                return False
        return True

    def _run_hole_arrangement(raw_cuts, solve_sub):
        o_splits: Dict[int, List[float]] = {}
        h_splits: List[Dict[int, List[float]]] = [{} for _ in hole_loops]
        out_sp: List[Tuple[float, float]] = []

        def _snap_reg(pt):
            for l_i, l_ed in enumerate([outer_edges] + hole_loops):
                for e in l_ed:
                    if dist(pt, e.p_start) <= snap_tol:
                        return e.p_start
                    if dist(pt, e.p_end) <= snap_tol:
                        return e.p_end
            best_d, hit = snap_tol, None
            for l_i, l_ed in enumerate([outer_edges] + hole_loops):
                for ei, edge in enumerate(l_ed):
                    pts = edge.samples
                    sl = [dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
                    tot = sum(sl)
                    if tot < EPS:
                        continue
                    cum = 0.0
                    for k in range(len(pts) - 1):
                        ax, ay = pts[k]
                        vx, vy = pts[k + 1][0] - ax, pts[k + 1][1] - ay
                        l2 = vx * vx + vy * vy
                        t = max(0.0, min(1.0, ((pt[0] - ax) * vx + (pt[1] - ay) * vy) / l2)) if l2 > 1e-18 else 0.0
                        px, py = ax + t * vx, ay + t * vy
                        d = math.hypot(pt[0] - px, pt[1] - py)
                        ue = (cum + t * sl[k]) / tot
                        if d < best_d and 0.002 <= ue <= 0.998:
                            best_d, hit = d, (l_i, ei, ue, edge.eval_u(ue), tot)
                        cum += sl[k]
            if hit is not None:
                l_i, ei, ue, sp, tot = hit
                tgt = o_splits if l_i == 0 else h_splits[l_i - 1]
                if not any(abs(u0 - ue) * tot < min(2.0, 0.05 * tot) for u0 in tgt.get(ei, [])):
                    tgt.setdefault(ei, []).append(ue)
                    if not any(dist(sp, s0) < snap_tol for s0 in out_sp):
                        out_sp.append(sp)
                return sp
            return pt

        for hp in (helper_pts or ()):
            _snap_reg(hp)

        cleaned = []
        for pa, pb in raw_cuts:
            if dist(pa, pb) < min_cut_len:
                continue
            pa, pb = _snap_reg(pa), _snap_reg(pb)
            if dist(pa, pb) < min_cut_len:
                continue
            dx, dy = pb[0] - pa[0], pb[1] - pa[1]
            ts = [0.0, 1.0]
            for l_i, l_ed in enumerate([outer_edges] + hole_loops):
                for ei, edge in enumerate(l_ed):
                    pts = edge.samples
                    sl = [dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
                    tot = sum(sl)
                    if tot < EPS:
                        continue
                    cum = 0.0
                    for k in range(len(pts) - 1):
                        ax, ay = pts[k]
                        ex, ey = pts[k + 1][0] - ax, pts[k + 1][1] - ay
                        den = dx * ey - dy * ex
                        if abs(den) > 1e-12:
                            rx, ry = ax - pa[0], ay - pa[1]
                            tc, us = (rx * ey - ry * ex) / den, (rx * dy - ry * dx) / den
                            if 1e-4 < tc < 1.0 - 1e-4 and -1e-4 <= us <= 1.0 + 1e-4:
                                ue = (cum + max(0.0, min(1.0, us)) * sl[k]) / tot
                                hx, hy = pa[0] + tc * dx, pa[1] + tc * dy
                                ts.append(tc)
                                if 0.002 <= ue <= 0.998 and dist((hx, hy), edge.p_start) >= snap_tol and dist((hx, hy), edge.p_end) >= snap_tol:
                                    tgt = o_splits if l_i == 0 else h_splits[l_i - 1]
                                    if not any(abs(u0 - ue) * tot < min(2.0, 0.05 * tot) for u0 in tgt.get(ei, [])):
                                        tgt.setdefault(ei, []).append(ue)
                                        out_sp.append((hx, hy))
                        cum += sl[k]
            ts = sorted(set(round(t, 7) for t in ts))
            for k in range(len(ts) - 1):
                if ts[k + 1] - ts[k] < 1e-5:
                    continue
                sa, sb = (pa[0] + ts[k] * dx, pa[1] + ts[k] * dy), (pa[0] + ts[k + 1] * dx, pa[1] + ts[k + 1] * dy)
                if dist(sa, sb) >= min_cut_len:
                    mid = (0.5 * (sa[0] + sb[0]), 0.5 * (sa[1] + sb[1]))
                    if point_in_poly(mid, outer_dense) and not any(point_in_poly(mid, hd) for hd in hole_denses):
                        cleaned.append((sa, sb))

        if not cleaned:
            return None

        def _split_loop(l_ed, sp_map):
            out = []
            for ei, edge in enumerate(l_ed):
                cur, pu = edge, 0.0
                for u in sorted(sp_map.get(ei, [])):
                    den = 1.0 - pu
                    if den < 1e-5:
                        continue
                    ul = (u - pu) / den
                    if 0.002 < ul < 0.998:
                        le, _, re = cur.split_at_u(ul)
                        out.append(le)
                        cur, pu = re, u
                out.append(cur)
            return out

        base_edges = _split_loop(outer_edges, o_splits)
        for he, hs in zip(hole_loops, h_splits):
            base_edges.extend(_split_loop(he, hs))
        cut_edges = [make_cut_edge_pair(a, b, is_internal_cut=True)[0] for a, b in cleaned]
        all_e = base_edges + cut_edges
        verts: List[Tuple[float, float]] = []

        def _vid(pt):
            for vi, q in enumerate(verts):
                if dist(pt, q) < v_tol:
                    return vi
            verts.append(pt)
            return len(verts) - 1

        ev, out_he, dir_out, sec_out = [], {}, {}, {}
        for ei, be in enumerate(all_e):
            va, vb = _vid(be.p_start), _vid(be.p_end)
            ev.append((va, vb))
            if va == vb:
                continue
            ts, te = be.tangents()
            sf, sb = be.samples[min(1, len(be.samples) - 1)], be.samples[max(0, len(be.samples) - 2)]
            dir_out[(ei, 1)], dir_out[(ei, -1)] = ts, (-te[0], -te[1])
            sec_out[(ei, 1)], sec_out[(ei, -1)] = _norm(sf[0] - be.p_start[0], sf[1] - be.p_start[1]), _norm(sb[0] - be.p_end[0], sb[1] - be.p_end[1])
            out_he.setdefault(va, []).append((ei, 1))
            out_he.setdefault(vb, []).append((ei, -1))
        if any(len(v) < 2 for v in out_he.values()):
            return None

        def _nhe(h):
            ei, s = h
            v = ev[ei][1] if s > 0 else ev[ei][0]
            rh = (ei, -s)
            cands = [c for c in out_he.get(v, []) if c != rh]
            if not cands:
                return None
            def _ang(dc, ref):
                a = math.atan2(dc[0] * ref[1] - dc[1] * ref[0], dc[0] * ref[0] + dc[1] * ref[1])
                return a + 2.0 * math.pi if a < 0.0 else a
            return min(cands, key=lambda c: (round(_ang(dir_out[c], dir_out[rh]), 3), _ang(sec_out[c], sec_out[rh])))

        hes = [(i, sg) for i in range(len(all_e)) if ev[i][0] != ev[i][1] for sg in (1, -1)]
        vis, faces, f_sum = set(), [], 0.0
        for h0 in hes:
            if h0 in vis:
                continue
            lp, h, st = [], h0, 0
            while h is not None and h not in vis and st < len(all_e) * 2 + 4:
                vis.add(h)
                lp.append(h)
                h = _nhe(h)
                st += 1
            if h != h0 or len(lp) < 3 or any((ei, -sg) in lp for ei, sg in lp):
                continue
            fe, fd = [], []
            for ei, sg in lp:
                be = all_e[ei] if sg > 0 else all_e[ei].reversed()
                fe.append(be)
                fd.extend(be.samples[:-1])
            ar = signed_area(fd)
            if ar <= min(1.0, 1e-4 * fluid_area):
                continue
            pt_t = (sum(p[0] for p in fd) / len(fd), sum(p[1] for p in fd) / len(fd))
            if any(point_in_poly(pt_t, hd) for hd in hole_denses):
                continue
            if solve_sub and len(fe) < 4:
                return None
            faces.append(ensure_ccw_edges(fe))
            f_sum += ar
        if not faces or abs(f_sum - fluid_area) > 0.08 * fluid_area:
            return None

        blks, sp_out, ct_out = [], list(out_sp), list(cut_edges)
        for fe in faces:
            if len(fe) == 4 or not solve_sub:
                blks.append(QuadBlock(fe))
            else:
                b, sp, ct = _solve_blocks_core(fe, allow_raycast=allow_raycast, curved_cuts=curved_cuts, depth=1)
                blks.extend(b)
                sp_out.extend(sp)
                ct_out.extend(ct)
        if solve_sub and (any(len(b.edges) != 4 for b in blks) or has_t_junctions(blks)):
            return None
        return blks, sp_out, ct_out

    if helper_lines:
        res = _run_hole_arrangement(list(helper_lines), solve_sub=(not manual_only))
        if res is not None:
            blks, sp, ct = res
            if not manual_only and curved_cuts and ct:
                blks, ct = curve_internal_cuts(blks, ct)
            return blks, sp, ct
    if manual_only:
        return [QuadBlock(outer_edges)], [], []

    cands_sets = []
    if len(hole_loops) == 1:
        hd = hole_denses[0]
        hx, hy = sum(p[0] for p in hd) / len(hd), sum(p[1] for p in hd) / len(hd)
        o_pts = [e.p_start for e in outer_edges] if len(outer_edges) == 4 else [
            max(outer_edges, key=lambda e: _norm(e.p_start[0] - hx, e.p_start[1] - hy)[0] * qx + _norm(e.p_start[0] - hx, e.p_start[1] - hy)[1] * qy).p_start
            for qx, qy in ((-0.7, -0.7), (0.7, -0.7), (0.7, 0.7), (-0.7, 0.7))
        ]
        h_samps = [e.eval_u(k / 8.0) for e in hole_loops[0] for k in range(8)]
        og, used_hp = [], []
        for ok in o_pts:
            dx_o, dy_o = _norm(ok[0] - hx, ok[1] - hy)
            best_p, best_s = None, -1e9
            for pt in h_samps:
                if any(dist(pt, q) < snap_tol for q in used_hp) or not _seg_clear(pt, ok, og):
                    continue
                al = _norm(pt[0] - hx, pt[1] - hy)[0] * dx_o + _norm(pt[0] - hx, pt[1] - hy)[1] * dy_o
                sc = al - 0.1 * dist(pt, ok) / 500.0
                if sc > best_s:
                    best_s, best_p = sc, pt
            if best_p is not None:
                used_hp.append(best_p)
                og.append((best_p, ok))
        if len(og) == 4:
            cands_sets.append(og)

    for horiz in (True, False):
        ax = 0 if horiz else 1
        cuts_b = []
        for hl in hole_loops:
            hs = [e.eval_u(k / 8.0) for e in hl for k in range(8)]
            p0, p1 = min(hs, key=lambda p: p[ax]), max(hs, key=lambda p: p[ax])
            for pt_h, rd in ((p0, (-1.0, 0.0) if horiz else (0.0, -1.0)), (p1, (1.0, 0.0) if horiz else (0.0, 1.0))):
                o_cands = [e.eval_u(k / 8.0) for e in outer_edges for k in range(8) if _seg_clear(pt_h, e.eval_u(k / 8.0), cuts_b)]
                if o_cands:
                    hit = min(o_cands, key=lambda op: dist(pt_h, op) + 2.0 * abs((op[1 - ax] - pt_h[1 - ax])))
                    cuts_b.append((pt_h, hit))
        if len(cuts_b) == 2 * len(hole_loops):
            cands_sets.append(cuts_b)

    best_sol, best_sc = None, float("inf")
    for rc in cands_sets:
        res = _run_hole_arrangement(rc, solve_sub=True)
        if res is not None:
            blks, sp, ct = res
            if curved_cuts and ct:
                blks, ct = curve_internal_cuts(blks, ct)
            sc = score_solution(blks)
            if sc < best_sc:
                best_sc, best_sol = sc, (blks, sp, ct)
    return best_sol if best_sol is not None else ([QuadBlock(outer_edges)], [], [])


def _transform_boundary_edge(e: BoundaryEdge, cx: float, cy: float, scale: float, inverse: bool = False) -> BoundaryEdge:
    if abs(scale - 1.0) < 1e-12 and abs(cx) < 1e-12 and abs(cy) < 1e-12:
        return e
    _xf = (lambda p: (p[0] / scale + cx, p[1] / scale + cy)) if inverse else (lambda p: ((p[0] - cx) * scale, (p[1] - cy) * scale))
    cd = None
    if e.kind == "arc" and e.curve_data:
        cd = {"via_pt": _xf(e.curve_data["via_pt"])}
    elif e.kind == "bspline" and e.curve_data:
        cd = {
            "ctrl_pts": [_xf(p) for p in e.curve_data["ctrl_pts"]],
            "degree": e.curve_data.get("degree", 3),
            "weights": list(e.curve_data["weights"]) if e.curve_data.get("weights") is not None else None,
            "knots": list(e.curve_data["knots"]) if e.curve_data.get("knots") is not None else None,
        }
    return BoundaryEdge(_xf(e.p_start), _xf(e.p_end), e.kind, [_xf(p) for p in e.samples], cd, e.source_id, e.is_internal_cut)


def _compute_norm_frame(pts: List[Tuple[float, float]]) -> Tuple[float, float, float]:
    if not pts:
        return 0.0, 0.0, 1.0
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    return (cx, cy, 500.0 / diag) if (diag > 1e-15 and (diag < 200.0 or diag > 1000.0)) else (0.0, 0.0, 1.0)


def solve_blocks(
    edges: List[BoundaryEdge],
    allow_raycast: bool = True,
    curved_cuts: bool = True,
    skew_threshold: float = 0.60,
    helper_pts: Optional[List[Tuple[float, float]]] = None,
    helper_lines: Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    manual_only: bool = False,
    depth: int = 0,
    hole_loops: Optional[List[List[BoundaryEdge]]] = None,
) -> Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]:
    all_pts = [p for e in edges for p in e.samples] + ([p for hl in hole_loops for e in hl for p in e.samples] if hole_loops else [])
    cx, cy, norm_s = _compute_norm_frame(all_pts)
    if abs(norm_s - 1.0) > 1e-12:
        n_edges = [_transform_boundary_edge(e, cx, cy, norm_s) for e in edges]
        n_holes = [[_transform_boundary_edge(e, cx, cy, norm_s) for e in hl] for hl in hole_loops] if hole_loops else None
        n_hpts = [((p[0] - cx) * norm_s, (p[1] - cy) * norm_s) for p in helper_pts] if helper_pts else None
        n_hlines = [(((pa[0] - cx) * norm_s, (pa[1] - cy) * norm_s), ((pb[0] - cx) * norm_s, (pb[1] - cy) * norm_s)) for pa, pb in helper_lines] if helper_lines else None
        rb, rs, rc = _solve_blocks_normalized(n_edges, allow_raycast, curved_cuts, n_hpts, n_hlines, manual_only, depth, n_holes)
        return (
            [QuadBlock([_transform_boundary_edge(e, cx, cy, norm_s, inverse=True) for e in b.edges]) for b in rb],
            [(p[0] / norm_s + cx, p[1] / norm_s + cy) for p in rs],
            [_transform_boundary_edge(c, cx, cy, norm_s, inverse=True) for c in rc],
        )
    return _solve_blocks_normalized(edges, allow_raycast, curved_cuts, helper_pts, helper_lines, manual_only, depth, hole_loops)


def _solve_blocks_normalized(
    edges: List[BoundaryEdge],
    allow_raycast: bool = True,
    curved_cuts: bool = True,
    helper_pts: Optional[List[Tuple[float, float]]] = None,
    helper_lines: Optional[List[Tuple[Tuple[float, float], Tuple[float, float]]]] = None,
    manual_only: bool = False,
    depth: int = 0,
    hole_loops: Optional[List[List[BoundaryEdge]]] = None,
) -> Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]:
    if hole_loops:
        return _solve_blocks_with_holes(edges, hole_loops, allow_raycast, curved_cuts, helper_pts, helper_lines, manual_only)
    if helper_lines or (helper_pts and len(edges) >= 4):
        arranged = _apply_cuts_arrangement(
            edges, list(helper_lines or []), helper_pts=helper_pts,
            allow_raycast=allow_raycast and (not manual_only),
            curved_cuts=curved_cuts and (not manual_only),
            solve_subfaces=(not manual_only),
        )
        if arranged is not None:
            blocks, splits, cuts = arranged
            if not manual_only and curved_cuts and cuts:
                blocks, cuts = curve_internal_cuts(blocks, cuts)
            return blocks, splits, cuts
    if manual_only:
        return [QuadBlock(edges)], [], []

    blocks, splits, cuts = _solve_blocks_core(edges, allow_raycast, curved_cuts, helper_pts, depth)
    if curved_cuts and cuts:
        blocks, cuts = curve_internal_cuts(blocks, cuts)
    if any(len(b.edges) != 4 or b.is_tfi_folded() for b in blocks):
        split_ed = _split_high_turn_curved_edges(edges, max_turn_deg=45.0)
        if len(split_ed) > len(edges):
            b2, sp2, c2 = _solve_blocks_core(split_ed, allow_raycast, curved_cuts, helper_pts, depth)
            if curved_cuts and c2:
                b2, c2 = curve_internal_cuts(b2, c2)
            if score_solution(b2) < score_solution(blocks) - 1e-4:
                return b2, sp2, c2
    return blocks, splits, cuts


def morph_blocks_to_sketch(
    ref_edges: Dict[int, BoundaryEdge],
    ref_pts: Dict[int, Tuple[float, float]],
    ref_blocks: List[QuadBlock],
    ref_splits: List[Tuple[float, float]],
    ref_cuts: List[BoundaryEdge],
    new_edges: Dict[int, BoundaryEdge],
    new_pts: Dict[int, Tuple[float, float]],
) -> Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]:
    """
    Updates existing QuadBlocks, splits, and cuts when sketch dimensions change
    without re-blocking (preserving block count, edge indices M1..Mk, N, bias, and BCs).
    """
    anchors: List[Tuple[float, float, float, float]] = []
    bnd_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for pid, op in ref_pts.items():
        if pid in new_pts:
            np = new_pts[pid]
            bnd_map[_pt_key(op)] = np
            anchors.append((op[0], op[1], np[0] - op[0], np[1] - op[1]))

    def _param_on_edge(pt: Tuple[float, float], be: BoundaryEdge) -> Tuple[float, float]:
        if be.kind == "line" and len(be.samples) == 2:
            ax, ay = be.p_start
            vx, vy = be.p_end[0] - ax, be.p_end[1] - ay
            l2 = vx * vx + vy * vy
            u = max(0.0, min(1.0, ((pt[0] - ax) * vx + (pt[1] - ay) * vy) / l2)) if l2 > 1e-18 else 0.0
            return u, math.hypot(pt[0] - (ax + u * vx), pt[1] - (ay + u * vy))
        pts = be.samples
        sl = [dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1)]
        tot = sum(sl)
        if tot < 1e-15:
            return 0.0, dist(pt, be.p_start)
        best_u, best_d, cum = 0.0, float("inf"), 0.0
        for k in range(len(pts) - 1):
            ax, ay = pts[k]
            vx, vy = pts[k + 1][0] - ax, pts[k + 1][1] - ay
            l2 = vx * vx + vy * vy
            t = max(0.0, min(1.0, ((pt[0] - ax) * vx + (pt[1] - ay) * vy) / l2)) if l2 > 1e-18 else 0.0
            d = math.hypot(pt[0] - (ax + t * vx), pt[1] - (ay + t * vy))
            if d < best_d:
                best_d, best_u = d, (cum + t * sl[k]) / tot
            cum += sl[k]
        return best_u, best_d

    def _slice_edge(be: BoundaryEdge, u0: float, u1: float) -> BoundaryEdge:
        flip = u0 > u1
        a, b = (u1, u0) if flip else (u0, u1)
        a, b = max(0.0, min(1.0, a)), max(0.0, min(1.0, b))
        cur = be
        if a > 1e-3:
            _, _, cur = cur.split_at_u(min(0.998, a))
        b_loc = (b - a) / max(1e-9, 1.0 - a)
        if b_loc < 1.0 - 1e-3:
            cur, _, _ = cur.split_at_u(max(0.002, min(0.998, b_loc)))
        res = cur.reversed() if flip else cur
        res.source_id = be.source_id
        return res

    morphed_splits: List[Tuple[float, float]] = []
    for sp in ref_splits:
        best_eid, best_u, best_d = None, 0.0, float("inf")
        for eid, rbe in ref_edges.items():
            if eid in new_edges:
                u, d = _param_on_edge(sp, rbe)
                if d < best_d:
                    best_d, best_u, best_eid = d, u, eid
        if best_eid is not None:
            nsp = new_edges[best_eid].eval_u(best_u)
            morphed_splits.append(nsp)
            bnd_map[_pt_key(sp)] = nsp
            anchors.append((sp[0], sp[1], nsp[0] - sp[0], nsp[1] - sp[1]))
        else:
            morphed_splits.append(sp)

    for blk in ref_blocks:
        for e in blk.edges:
            if e.source_id is not None and not e.is_internal_cut and e.source_id in ref_edges and e.source_id in new_edges:
                rbe, nbe = ref_edges[e.source_id], new_edges[e.source_id]
                u0, _ = _param_on_edge(e.p_start, rbe)
                u1, _ = _param_on_edge(e.p_end, rbe)
                me = _slice_edge(nbe, u0, u1)
                for op, np in ((e.p_start, me.p_start), (e.p_end, me.p_end)):
                    k = _pt_key(op)
                    if k not in bnd_map:
                        bnd_map[k] = np
                        anchors.append((op[0], op[1], np[0] - op[0], np[1] - op[1]))

    def _map_pt(pt: Tuple[float, float]) -> Tuple[float, float]:
        k = _pt_key(pt)
        if k in bnd_map:
            return bnd_map[k]
        nx = ny = ws = 0.0
        for ax, ay, dx, dy in anchors:
            d2 = (pt[0] - ax) ** 2 + (pt[1] - ay) ** 2
            if d2 < 1e-18:
                return (ax + dx, ay + dy)
            w = 1.0 / d2
            nx += w * dx
            ny += w * dy
            ws += w
        return (pt[0] + nx / ws, pt[1] + ny / ws) if ws > 1e-18 else pt

    def _morph_edge(e: BoundaryEdge) -> BoundaryEdge:
        if e.source_id is not None and not e.is_internal_cut and e.source_id in ref_edges and e.source_id in new_edges:
            u0, _ = _param_on_edge(e.p_start, ref_edges[e.source_id])
            u1, _ = _param_on_edge(e.p_end, ref_edges[e.source_id])
            me = _slice_edge(new_edges[e.source_id], u0, u1)
            me.is_internal_cut = e.is_internal_cut
            return me
        nps, npe = _map_pt(e.p_start), _map_pt(e.p_end)
        if e.kind == "bspline" and e.curve_data:
            ctrl = [nps] + [_map_pt(p) for p in e.curve_data["ctrl_pts"][1:-1]] + [npe]
            deg = e.curve_data.get("degree", 3)
            w, kn = e.curve_data.get("weights"), e.curve_data.get("knots")
            return BoundaryEdge(nps, npe, "bspline", sample_bspline(ctrl, deg, w, kn, steps=20), {"ctrl_pts": ctrl, "degree": deg, "weights": w, "knots": kn}, e.source_id, e.is_internal_cut)
        return BoundaryEdge(nps, npe, "line", [nps, npe], None, e.source_id, e.is_internal_cut)

    morphed_blocks = [QuadBlock([_morph_edge(e) for e in blk.edges]) for blk in ref_blocks]
    morphed_cuts = [_morph_edge(c) for c in ref_cuts]
    return morphed_blocks, morphed_splits, morphed_cuts
