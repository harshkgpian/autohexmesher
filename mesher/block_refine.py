from typing import Dict, List, Optional, Tuple
from sketcher.entities import sample_bspline
from mesher.geometry import (
    BoundaryEdge,
    QuadBlock,
    dist,
    flatten_edges_with_corner_map,
    point_in_poly,
    segments_properly_intersect,
)
from mesher.block_utils import (
    _compute_norm_frame,
    _corner_angle_deg,
    _edge_directed_key,
    _edge_undirected_key,
    _feature_scale,
    _rot2d,
    _transform_boundary_edge,
    has_t_junctions,
    make_cut_edge_pair,
    polyline_inside_curved_poly,
    score_solution,
)


def _curve_cut_crosses_other_edges(
    cut_pts: List[Tuple[float, float]],
    other_edges: List[BoundaryEdge],
) -> bool:
    for s in range(len(cut_pts) - 1):
        a, b = cut_pts[s], cut_pts[s + 1]
        min_ax, max_ax = (a[0], b[0]) if a[0] < b[0] else (b[0], a[0])
        min_ay, max_ay = (a[1], b[1]) if a[1] < b[1] else (b[1], a[1])
        ep_tol = min(1e-2, 0.05 * max(1e-6, dist(a, b)))
        for oe in other_edges:
            op = oe.samples
            for k in range(len(op) - 1):
                c, d = op[k], op[k + 1]
                if (c[0] < min_ax and d[0] < min_ax) or (c[0] > max_ax and d[0] > max_ax):
                    continue
                if (c[1] < min_ay and d[1] < min_ay) or (c[1] > max_ay and d[1] > max_ay):
                    continue
                if (
                    dist(a, c) < ep_tol or dist(a, d) < ep_tol
                    or dist(b, c) < ep_tol or dist(b, d) < ep_tol
                ):
                    continue
                if segments_properly_intersect(a, b, c, d):
                    return True
    return False


def curve_internal_cuts(
    blocks: List[QuadBlock],
    cuts: List[BoundaryEdge],
    skew_threshold: float = 0.60,
) -> Tuple[List[QuadBlock], List[BoundaryEdge]]:
    if not cuts or not blocks:
        return blocks, cuts

    _, char_w = _feature_scale([e for b in blocks for e in b.edges])
    min_curve_d = min(2.0, 0.10 * char_w)
    new_cuts = list(cuts)
    angles = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)

    for _pass in range(2):
        for c_idx, cut in enumerate(new_cuts):
            A, B = cut.p_start, cut.p_end
            d = dist(A, B)
            if d < min_curve_d:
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
            other_edges = [
                blocks[b_i].edges[e_i]
                for b_i in affected
                for e_i in range(len(blocks[b_i].edges))
                if (b_i, e_i, False) not in refs and (b_i, e_i, True) not in refs
            ]

            best_sc = score_solution([blocks[b_i] for b_i in affected])
            best_edge = cut

            for deg_a in angles:
                da = _rot2d(cx, cy, deg_a)
                for deg_b in angles:
                    if deg_a == 0.0 and deg_b == 0.0:
                        continue
                    db = _rot2d(-cx, -cy, deg_b)
                    for h_sc in (0.22, 0.30):
                        h = h_sc * d
                        c1 = (A[0] + h * da[0], A[1] + h * da[1])
                        c2 = (B[0] + h * db[0], B[1] + h * db[1])
                        ctrl = [A, c1, c2, B]
                        fast_pts = sample_bspline(ctrl, degree=3, steps=16)
                        if _curve_cut_crosses_other_edges(fast_pts, other_edges):
                            continue

                        cand_ab = BoundaryEdge(
                            A, B, "bspline", fast_pts,
                            {"ctrl_pts": ctrl, "degree": 3, "weights": None, "knots": None},
                            is_internal_cut=True,
                        )
                        cand_ba = cand_ab.reversed()
                        saved = [(b_i, e_i, blocks[b_i].edges[e_i]) for b_i, e_i, _ in refs]
                        for b_i, e_i, rev in refs:
                            blocks[b_i].edges[e_i] = cand_ba if rev else cand_ab

                        sc = score_solution([blocks[b_i] for b_i in affected])
                        if sc < best_sc - 1e-4:
                            best_sc = sc
                            full_pts = sample_bspline(ctrl, degree=3, steps=24)
                            best_edge = BoundaryEdge(
                                A, B, "bspline", full_pts,
                                {"ctrl_pts": ctrl, "degree": 3, "weights": None, "knots": None},
                                is_internal_cut=True,
                            )
                        for b_i, e_i, orig_e in saved:
                            blocks[b_i].edges[e_i] = orig_e

            best_rev = best_edge.reversed()
            for b_i, e_i, rev in refs:
                blocks[b_i].edges[e_i] = best_rev if rev else best_edge
            new_cuts[c_idx] = best_edge

    return blocks, new_cuts


def _replace_or_add_cuts(
    cuts: List[BoundaryEdge],
    replaced_map: Dict[Tuple, Tuple[BoundaryEdge, BoundaryEdge]],
    new_cuts: List[BoundaryEdge],
) -> List[BoundaryEdge]:
    out = []
    for c in cuts:
        uk = _edge_undirected_key(c)
        if uk in replaced_map:
            c1, c2 = replaced_map[uk]
            out.extend((c1, c2))
        else:
            out.append(c)
    out.extend(new_cuts)
    return out


def _corner_proj_u(corner_pt: Tuple[float, float], opp_edge: BoundaryEdge) -> Optional[float]:
    a, b = opp_edge.p_start, opp_edge.p_end
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 < 1e-12:
        return None
    u = ((corner_pt[0] - a[0]) * vx + (corner_pt[1] - a[1]) * vy) / l2
    if 0.05 <= u <= 0.95:
        return u
    return None


def refine_blocks_by_skewness(
    blocks: List[QuadBlock],
    splits: List[Tuple[float, float]],
    cuts: List[BoundaryEdge],
    skew_threshold: float,
    curved_cuts: bool = True,
    max_splits: int = 12,
) -> Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]:
    all_pts = [p for b in blocks for e in b.edges for p in e.samples]
    cx, cy, norm_s = _compute_norm_frame(all_pts)
    if abs(norm_s - 1.0) > 1e-12:
        n_blocks = [QuadBlock([_transform_boundary_edge(e, cx, cy, norm_s) for e in b.edges]) for b in blocks]
        n_splits = [((p[0] - cx) * norm_s, (p[1] - cy) * norm_s) for p in splits]
        n_cuts = [_transform_boundary_edge(c, cx, cy, norm_s) for c in cuts]
        rb, rs, rc = _refine_blocks_by_skewness_core(
            n_blocks, n_splits, n_cuts, skew_threshold, curved_cuts=curved_cuts, max_splits=max_splits
        )
        return (
            [QuadBlock([_transform_boundary_edge(e, cx, cy, norm_s, inverse=True) for e in b.edges]) for b in rb],
            [(p[0] / norm_s + cx, p[1] / norm_s + cy) for p in rs],
            [_transform_boundary_edge(c, cx, cy, norm_s, inverse=True) for c in rc],
        )
    return _refine_blocks_by_skewness_core(
        blocks, splits, cuts, skew_threshold, curved_cuts=curved_cuts, max_splits=max_splits
    )


def _refine_blocks_by_skewness_core(
    blocks: List[QuadBlock],
    splits: List[Tuple[float, float]],
    cuts: List[BoundaryEdge],
    skew_threshold: float,
    curved_cuts: bool = True,
    max_splits: int = 12,
) -> Tuple[List[QuadBlock], List[Tuple[float, float]], List[BoundaryEdge]]:
    blocks = list(blocks)
    splits = list(splits)
    cuts = list(cuts)
    did_refine = False

    for _round in range(max_splits):
        worst_idx = None
        worst_metric = -1.0
        worst_sk = 0.0
        worst_conc = False
        worst_folded = False
        for i, blk in enumerate(blocks):
            if len(blk.edges) != 4:
                continue
            sk, conc = blk.skewness(grid_n=6)
            folded = sk >= 1.0 - 1e-6 and blk.is_tfi_folded()
            if folded or conc or sk > skew_threshold:
                metric = sk + (10.0 if folded else 0.0) + (2.0 if conc else 0.0)
                if metric > worst_metric:
                    worst_metric = metric
                    worst_idx = i
                    worst_sk = sk
                    worst_conc = conc
                    worst_folded = folded

        if worst_idx is None:
            break

        _, char_w = _feature_scale([e for b in blocks for e in b.edges])
        min_split_len = min(4.0, 0.20 * char_w)
        min_cut_len = min(2.0, 0.06 * char_w)
        b_mid_tol = min(0.5, 0.02 * char_w)
        sp_tol = min(1e-2, 0.02 * char_w)
        min_y_edge = min(8.0, 0.35 * char_w)

        adj: Dict[Tuple, List[Tuple[int, int]]] = {}
        for bi, blk in enumerate(blocks):
            for si, edge in enumerate(blk.edges):
                adj.setdefault(_edge_undirected_key(edge), []).append((bi, si))

        worst_blk = blocks[worst_idx]
        cur_sk, cur_conc, cur_folded = worst_sk, worst_conc, worst_folded

        best_cand = None
        best_cand_score = float("inf")

        old_all_sc = score_solution(blocks, skew_threshold)
        for s_start in (0, 1):
            u_cands: List[float] = [0.5, 0.35, 0.65, 0.25, 0.75]
            c_angs = [_corner_angle_deg(worst_blk.edges, k) for k in range(4)]
            for ck in sorted(range(4), key=lambda k: abs(c_angs[k] - 90.0), reverse=True):
                if abs(c_angs[ck] - 90.0) > 10.0:
                    if ck in (s_start, (s_start + 1) % 4):
                        up = _corner_proj_u(worst_blk.edges[ck].p_start, worst_blk.edges[(s_start + 2) % 4])
                        if up is not None:
                            u_cands.append(1.0 - up)
                    else:
                        up = _corner_proj_u(worst_blk.edges[ck].p_start, worst_blk.edges[s_start])
                        if up is not None:
                            u_cands.append(up)

            dedup_u: List[float] = []
            for u0 in u_cands:
                if not any(abs(u0 - u1) < 0.05 for u1 in dedup_u):
                    dedup_u.append(u0)

            for u_start in dedup_u:
                strip_ops: Dict[int, Tuple[int, float]] = {}
                queue: List[Tuple[int, int, float]] = [(worst_idx, s_start, u_start)]
                valid = True

                while queue:
                    bi, sa, ua = queue.pop(0)
                    if bi in strip_ops:
                        prev_sa, prev_ua = strip_ops[bi]
                        if (prev_sa % 2) != (sa % 2):
                            valid = False
                            break
                        expected_u = prev_ua if prev_sa == sa else (1.0 - prev_ua)
                        if abs(expected_u - ua) > 1e-3:
                            valid = False
                            break
                        continue
                    if len(blocks[bi].edges) != 4:
                        valid = False
                        break

                    strip_ops[bi] = (sa, ua)
                    sb = (sa + 2) % 4
                    edge_a = blocks[bi].edges[sa]
                    edge_b = blocks[bi].edges[sb]
                    if dist(edge_a.p_start, edge_a.p_end) < min_split_len or dist(edge_b.p_start, edge_b.p_end) < min_split_len:
                        valid = False
                        break

                    for side_idx, u_side in ((sa, ua), (sb, 1.0 - ua)):
                        ek = _edge_undirected_key(blocks[bi].edges[side_idx])
                        for n_bi, n_si in adj.get(ek, []):
                            if n_bi != bi:
                                queue.append((n_bi, n_si, 1.0 - u_side))

                if not valid or not strip_ops:
                    continue

                new_blocks_map: Dict[int, Tuple[QuadBlock, QuadBlock]] = {}
                replaced_cuts: Dict[Tuple, Tuple[BoundaryEdge, BoundaryEdge]] = {}
                added_cuts: List[BoundaryEdge] = []
                added_splits: List[Tuple[float, float]] = []
                split_cache: Dict[Tuple, Tuple[BoundaryEdge, Tuple[float, float], BoundaryEdge]] = {}

                def _get_split(edge_obj: BoundaryEdge, u_val: float):
                    dk = (_edge_directed_key(edge_obj), round(u_val, 6))
                    if dk in split_cache:
                        return split_cache[dk]
                    el, sp, er = edge_obj.split_at_u(u_val)
                    split_cache[dk] = (el, sp, er)
                    split_cache[(_edge_directed_key(edge_obj.reversed()), round(1.0 - u_val, 6))] = (
                        er.reversed(), sp, el.reversed()
                    )
                    return el, sp, er

                strip_ok = True
                for bi, (sa, ua) in strip_ops.items():
                    blk = blocks[bi]
                    sb = (sa + 2) % 4
                    s_right = (sa + 1) % 4
                    s_left = (sa + 3) % 4

                    ea_l, pa, ea_r = _get_split(blk.edges[sa], ua)
                    eb_l, pb, eb_r = _get_split(blk.edges[sb], 1.0 - ua)

                    if dist(pa, pb) < min_cut_len:
                        strip_ok = False
                        break

                    dense_b, c_idx_b = flatten_edges_with_corner_map(blk.edges)
                    cut_ab, cut_ba = make_cut_edge_pair(pa, pb, is_internal_cut=True)
                    if not polyline_inside_curved_poly(
                        [pa, pb], dense_b, c_idx_b, (), min_len=min_cut_len, boundary_tol=b_mid_tol
                    ):
                        if not curved_cuts:
                            strip_ok = False
                            break
                        ta, _ = ea_r.tangents()
                        tb, _ = eb_r.tangents()
                        na = (-ta[1], ta[0])
                        nb = (-tb[1], tb[0])
                        cut_ab, cut_ba = make_cut_edge_pair(
                            pa, pb, dir_a=na, dir_b=nb,
                            dense=dense_b, c_idx=c_idx_b,
                            handle_scale=0.30, is_internal_cut=True,
                        )
                        if cut_ab.kind != "bspline":
                            strip_ok = False
                            break

                    sub1 = QuadBlock([ea_l, cut_ab, eb_r, blk.edges[s_left]])
                    sub2 = QuadBlock([ea_r, blk.edges[s_right], eb_l, cut_ba])
                    both_folded = sub1.is_tfi_folded() and sub2.is_tfi_folded()
                    if both_folded or (not cur_folded and (sub1.is_tfi_folded() or sub2.is_tfi_folded())):
                        strip_ok = False
                        break

                    new_blocks_map[bi] = (sub1, sub2)
                    added_cuts.append(cut_ab)

                    for orig_e, (el, sp, er) in ((blk.edges[sa], (ea_l, pa, ea_r)), (blk.edges[sb], (eb_l, pb, eb_r))):
                        uk = _edge_undirected_key(orig_e)
                        if len(adj.get(uk, [])) == 1:
                            if not any(dist(sp, s0) < sp_tol for s0 in added_splits):
                                added_splits.append(sp)
                        elif orig_e.is_internal_cut:
                            replaced_cuts[uk] = (el, er)

                if not strip_ok:
                    continue

                sub1_w, sub2_w = new_blocks_map[worst_idx]
                sk1, conc1 = sub1_w.skewness(grid_n=5)
                sk2, conc2 = sub2_w.skewness(grid_n=5)
                new_worst_sk = max(sk1, sk2)

                improved = (
                    (cur_folded and (not sub1_w.is_tfi_folded() or not sub2_w.is_tfi_folded()))
                    or (cur_conc and (not conc1 or not conc2))
                    or (new_worst_sk < cur_sk - 0.005)
                )
                if not improved:
                    continue

                cand_list = []
                for bi, blk in enumerate(blocks):
                    if bi in new_blocks_map:
                        cand_list.extend(new_blocks_map[bi])
                    else:
                        cand_list.append(blk)
                if has_t_junctions(cand_list):
                    continue
                sc_all = score_solution(cand_list, skew_threshold)
                if cur_folded and (sub1_w.is_tfi_folded() or sub2_w.is_tfi_folded()) and sc_all >= old_all_sc - 0.5:
                    continue
                sc = sc_all + 0.5 * new_worst_sk
                if sc < best_cand_score:
                    best_cand_score = sc
                    best_cand = (cand_list, added_splits, replaced_cuts, added_cuts)

        if cur_conc or cur_folded or cur_sk > skew_threshold:
            e4 = worst_blk.edges
            angles = [_corner_angle_deg(e4, k) for k in range(4)]
            c_i = max(range(4), key=lambda k: angles[k])
            o_i = (c_i + 2) % 4
            op_i = (c_i + 1) % 4
            if (
                len(adj.get(_edge_undirected_key(e4[o_i]), [])) == 1
                and len(adj.get(_edge_undirected_key(e4[op_i]), [])) == 1
                and dist(e4[o_i].p_start, e4[o_i].p_end) >= min_y_edge
                and dist(e4[op_i].p_start, e4[op_i].p_end) >= min_y_edge
            ):
                C = e4[c_i].p_start
                O = e4[o_i].p_start
                e_op_l, P, e_op_r = e4[op_i].split_at_u(0.5)
                e_o_l, Q, e_o_r = e4[o_i].split_at_u(0.5)
                dense_w, _ = flatten_edges_with_corner_map(e4)
                for wt in (0.4, 0.5, 0.6):
                    M = ((1.0 - wt) * C[0] + wt * O[0], (1.0 - wt) * C[1] + wt * O[1])
                    if not point_in_poly(M, dense_w):
                        continue
                    pm, mp = make_cut_edge_pair(P, M, is_internal_cut=True)
                    qm, mq = make_cut_edge_pair(Q, M, is_internal_cut=True)
                    cm, mc = make_cut_edge_pair(C, M, is_internal_cut=True)
                    b1 = QuadBlock([e_op_r, e_o_l, qm, mp])
                    b2 = QuadBlock([e_o_r, e4[(c_i - 1) % 4], cm, mq])
                    b3 = QuadBlock([e_op_l, pm, mc, e4[c_i]])
                    if any(bx.is_tfi_folded() for bx in (b1, b2, b3)):
                        continue
                    cand_list = blocks[:worst_idx] + [b1, b2, b3] + blocks[worst_idx + 1 :]
                    if has_t_junctions(cand_list):
                        continue
                    sc_all = score_solution(cand_list, skew_threshold)
                    if sc_all >= old_all_sc - 0.01:
                        continue
                    if sc_all < best_cand_score:
                        best_cand_score = sc_all
                        best_cand = (cand_list, [P, Q], {}, [pm, qm, cm])

        if best_cand is None:
            break

        blocks, added_sp, rep_cuts, added_ct = best_cand
        splits.extend(added_sp)
        cuts = _replace_or_add_cuts(cuts, rep_cuts, added_ct)
        did_refine = True

    if did_refine and curved_cuts and cuts:
        blocks, cuts = curve_internal_cuts(blocks, cuts)

    return blocks, splits, cuts
