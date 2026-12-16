import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from sketcher.entities import SketchPoint, arc_circle_params


@dataclass
class Constraint:
    id: int
    ctype: str
    # Point IDs involved:
    #   fix:        [p]
    #   horizontal: [p1, p2]
    #   vertical:   [p1, p2]
    #   distance:   [p1, p2]
    #   h_dist:     [p1, p2]  (p2.x - p1.x == value)
    #   v_dist:     [p1, p2]  (p2.y - p1.y == value)
    #   angle:      [p_prev, p_vertex, p_next] (angle in degrees at p_vertex)
    #   radius:     [p_start, p_via, p_end]
    #   tangent:    [p_prev, p_vertex, p_next] (collinear p_prev -> p_vertex -> p_next)
    #   equal:      [p1, p2, p3, p4] (dist(p1, p2) == dist(p3, p4))
    points: List[int] = field(default_factory=list)
    value: float = 0.0
    label_offset: Tuple[float, float] = (0.0, 14.0)


def _solve_linear_system(A: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Dense Gaussian elimination with partial pivoting for small N x N systems."""
    n = len(b)
    if n == 0:
        return []
    M = [row[:] + [b[i]] for i, row in enumerate(A)]

    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-14:
            continue
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = M[r][col]
            if abs(factor) > 1e-15:
                for j in range(col, n + 1):
                    M[r][j] -= factor * M[col][j]

    return [M[i][n] for i in range(n)]


def _constraint_residual_and_grad(
    c: Constraint,
    coords: Dict[int, Tuple[float, float]],
    ang_scale: float = 80.0,
) -> Tuple[float, Dict[int, Tuple[float, float]]]:
    """
    Returns (residual, {point_id: (d_res/dx, d_res/dy)})
    using normalized scales so mixed lengths/angles condition well.
    """
    t = c.ctype
    pts = c.points

    if t == "horizontal" and len(pts) >= 2:
        p1, p2 = pts[0], pts[1]
        _, y1 = coords[p1]
        _, y2 = coords[p2]
        r = y2 - y1
        return r, {p1: (0.0, -1.0), p2: (0.0, 1.0)}

    if t == "vertical" and len(pts) >= 2:
        p1, p2 = pts[0], pts[1]
        x1, _ = coords[p1]
        x2, _ = coords[p2]
        r = x2 - x1
        return r, {p1: (-1.0, 0.0), p2: (1.0, 0.0)}

    if t == "h_dist" and len(pts) >= 2:
        p1, p2 = pts[0], pts[1]
        x1, _ = coords[p1]
        x2, _ = coords[p2]
        r = (x2 - x1) - c.value
        return r, {p1: (-1.0, 0.0), p2: (1.0, 0.0)}

    if t == "v_dist" and len(pts) >= 2:
        p1, p2 = pts[0], pts[1]
        _, y1 = coords[p1]
        _, y2 = coords[p2]
        r = (y2 - y1) - c.value
        return r, {p1: (0.0, -1.0), p2: (0.0, 1.0)}

    if t == "distance" and len(pts) >= 2:
        p1, p2 = pts[0], pts[1]
        x1, y1 = coords[p1]
        x2, y2 = coords[p2]
        dx, dy = x2 - x1, y2 - y1
        d = math.hypot(dx, dy)
        if d < 1e-8:
            return -c.value, {p1: (-1.0, 0.0), p2: (1.0, 0.0)}
        ux, uy = dx / d, dy / d
        r = d - c.value
        return r, {p1: (-ux, -uy), p2: (ux, uy)}

    if t == "equal" and len(pts) >= 4:
        p1, p2, p3, p4 = pts[0], pts[1], pts[2], pts[3]
        dx1, dy1 = coords[p2][0] - coords[p1][0], coords[p2][1] - coords[p1][1]
        dx2, dy2 = coords[p4][0] - coords[p3][0], coords[p4][1] - coords[p3][1]
        d1 = max(1e-6, math.hypot(dx1, dy1))
        d2 = max(1e-6, math.hypot(dx2, dy2))
        u1x, u1y = dx1 / d1, dy1 / d1
        u2x, u2y = dx2 / d2, dy2 / d2
        r = d1 - d2
        grads: Dict[int, Tuple[float, float]] = {}
        for pid, gx, gy in (
            (p1, -u1x, -u1y),
            (p2, u1x, u1y),
            (p3, u2x, u2y),
            (p4, -u2x, -u2y),
        ):
            ox, oy = grads.get(pid, (0.0, 0.0))
            grads[pid] = (ox + gx, oy + gy)
        return r, grads

    if t == "angle" and len(pts) >= 3:
        pa, pv, pb = pts[0], pts[1], pts[2]
        xa, ya = coords[pa]
        xv, yv = coords[pv]
        xb, yb = coords[pb]
        ux, uy = xa - xv, ya - yv
        vx, vy = xb - xv, yb - yv
        lu2 = ux * ux + uy * uy
        lv2 = vx * vx + vy * vy
        if lu2 < 1e-8 or lv2 < 1e-8:
            return 0.0, {}
        # Directed CCW angle from (pv->pb) to (pv->pa) or shortest angle
        # Use signed angle atan2(u x v, u . v) matched to target
        cross = ux * vy - uy * vx
        dot = ux * vx + uy * vy
        ang = math.atan2(cross, dot)
        # Keep in [0, 2pi) if value > 180 or sign consistency
        target = math.radians(c.value)
        if c.value > 180.0 and ang < 0:
            ang += 2.0 * math.pi
        elif abs(ang) > 1e-6 and target >= 0:
            # Match unsigned angle if user specified interior [0, 180]
            if ang < 0:
                ang = -ang
                sgn_flip = -1.0
            else:
                sgn_flip = 1.0
        else:
            sgn_flip = 1.0

        # Scale angle residual proportional to model size
        scale = ang_scale
        diff = ang - target
        # Wrap to [-pi, pi]
        while diff > math.pi:
            diff -= 2.0 * math.pi
        while diff < -math.pi:
            diff += 2.0 * math.pi
        r = diff * scale

        # Analytical gradient of atan2(ux*vy - uy*vx, ux*vx + uy*vy)
        # d(theta)/d(ux, uy) = (uy, -ux) / lu2 ; d(theta)/d(vx, vy) = (-vy, vx) / lv2
        # Let's verify sign: atan2(ux*vy - uy*vx, ux*vx + uy*vy) = atan2(vy, vx) - atan2(uy, ux)
        # d(atan2(y,x))/dx = -y/(x^2+y^2), d/dy = x/(x^2+y^2)
        f = scale * sgn_flip
        dux = f * (uy / lu2)
        duy = f * (-ux / lu2)
        dvx = f * (-vy / lv2)
        dvy = f * (vx / lv2)
        return r, {
            pa: (dux, duy),
            pb: (dvx, dvy),
            pv: (-dux - dvx, -duy - dvy),
        }

    if t == "tangent" and len(pts) >= 3:
        # Smooth G1: unit(pv - pa) == unit(pb - pv)
        pa, pv, pb = pts[0], pts[1], pts[2]
        xa, ya = coords[pa]
        xv, yv = coords[pv]
        xb, yb = coords[pb]
        ux, uy = xv - xa, yv - ya
        vx, vy = xb - xv, yb - yv
        lu = math.hypot(ux, uy)
        lv = math.hypot(vx, vy)
        if lu < 1e-6 or lv < 1e-6:
            return 0.0, {}
        scale = 0.75 * ang_scale
        r = scale * (ux * vy - uy * vx) / (lu * lv)
        # Numerical gradient is super clean here
        eps = 1e-4
        grads = {}
        for pid in (pa, pv, pb):
            ox, oy = coords[pid]
            coords[pid] = (ox + eps, oy)
            rx = _tangent_res(coords[pa], coords[pv], coords[pb], scale)
            coords[pid] = (ox, oy + eps)
            ry = _tangent_res(coords[pa], coords[pv], coords[pb], scale)
            coords[pid] = (ox, oy)
            grads[pid] = ((rx - r) / eps, (ry - r) / eps)
        return r, grads

    if t == "radius" and len(pts) >= 3:
        ps, pv, pe = pts[0], pts[1], pts[2]
        p_info = arc_circle_params(coords[ps], coords[pv], coords[pe])
        if p_info is None:
            return 0.0, {}
        r0 = p_info[2]
        res0 = r0 - c.value
        eps = 1e-3
        grads = {}
        for pid in (ps, pv, pe):
            ox, oy = coords[pid]
            coords[pid] = (ox + eps, oy)
            px = arc_circle_params(coords[ps], coords[pv], coords[pe])
            coords[pid] = (ox, oy + eps)
            py = arc_circle_params(coords[ps], coords[pv], coords[pe])
            coords[pid] = (ox, oy)
            gx = ((px[2] - r0) / eps) if px is not None else 0.0
            gy = ((py[2] - r0) / eps) if py is not None else 0.0
            grads[pid] = (gx, gy)
        return res0, grads

    return 0.0, {}


def _tangent_res(pa, pv, pb, scale):
    ux, uy = pv[0] - pa[0], pv[1] - pa[1]
    vx, vy = pb[0] - pv[0], pb[1] - pv[1]
    lu = math.hypot(ux, uy) or 1.0
    lv = math.hypot(vx, vy) or 1.0
    return scale * (ux * vy - uy * vx) / (lu * lv)


def solve_constraints(
    points: Dict[int, SketchPoint],
    constraints: List[Constraint],
    drag_pin: Optional[Tuple[int, float, float]] = None,
    max_iters: int = 35,
) -> Tuple[bool, float, int]:
    """
    Damped Levenberg-Marquardt 2D geometric constraint solver.
    Returns (converged, max_residual, dof_estimate).
    """
    active_c = [c for c in constraints if c.ctype != "fix"]
    fixed_ids = {pid for pid, pt in points.items() if pt.fixed}
    for c in constraints:
        if c.ctype == "fix" and c.points:
            fixed_ids.add(c.points[0])

    # Determine movable variables involved in constraints (plus drag_pin)
    var_pt_ids = set()
    for c in active_c:
        for pid in c.points:
            if pid in points and pid not in fixed_ids:
                var_pt_ids.add(pid)
    if drag_pin is not None and drag_pin[0] in points and drag_pin[0] not in fixed_ids:
        var_pt_ids.add(drag_pin[0])

    non_ctrl = [p for p in points.values() if not p.is_ctrl]
    if len(non_ctrl) >= 2:
        xs_p = [p.x for p in non_ctrl]
        ys_p = [p.y for p in non_ctrl]
        diag_p = math.hypot(max(xs_p) - min(xs_p), max(ys_p) - min(ys_p))
        if diag_p < 1e-15:
            diag_p = 100.0
    else:
        diag_p = 100.0
    ang_scale = max(1e-12, 0.25 * diag_p)
    tol_res = max(1e-14, 1e-5 * diag_p)
    step_limit = max(1e-12, 0.3 * diag_p)
    conv_tol = max(1e-12, 1e-3 * diag_p)

    var_list = sorted(var_pt_ids)
    n_pts = len(var_list)
    n_vars = 2 * n_pts
    if n_vars == 0 or (not active_c and drag_pin is None):
        # Compute residual anyway if fixed points only
        coords = {pid: (p.x, p.y) for pid, p in points.items()}
        max_r = max((abs(_constraint_residual_and_grad(c, coords, ang_scale=ang_scale)[0]) for c in active_c), default=0.0)
        free_pts = sum(1 for pid in points if pid not in fixed_ids)
        return (max_r < conv_tol, max_r, max(0, 2 * free_pts - len(active_c)))

    pt_to_idx = {pid: i for i, pid in enumerate(var_list)}
    coords = {pid: [p.x, p.y] for pid, p in points.items()}

    # If dragging, start by nudging the dragged point if unconstrained
    lam = 1e-2
    max_res = 0.0

    for _ in range(max_iters):
        c_tuples = {pid: (xy[0], xy[1]) for pid, xy in coords.items()}
        rows = []
        res_vec = []

        for c in active_c:
            # Verify all points exist
            if any(pid not in c_tuples for pid in c.points):
                continue
            r, grads = _constraint_residual_and_grad(c, c_tuples, ang_scale=ang_scale)
            res_vec.append(r)
            row = {}
            for pid, (gx, gy) in grads.items():
                if pid in pt_to_idx:
                    idx = 2 * pt_to_idx[pid]
                    if abs(gx) > 1e-12:
                        row[idx] = gx
                    if abs(gy) > 1e-12:
                        row[idx + 1] = gy
            rows.append(row)

        if drag_pin is not None and drag_pin[0] in pt_to_idx:
            dpid, tx, ty = drag_pin
            idx = 2 * pt_to_idx[dpid]
            w_drag = 0.25
            res_vec.append(w_drag * (c_tuples[dpid][0] - tx))
            rows.append({idx: w_drag})
            res_vec.append(w_drag * (c_tuples[dpid][1] - ty))
            rows.append({idx + 1: w_drag})

        real_count = len(active_c)
        max_res = max((abs(res_vec[i]) for i in range(real_count)), default=0.0)
        total_err = sum(v * v for v in res_vec)

        if max_res < tol_res and drag_pin is None:
            break
        if total_err < tol_res * tol_res:
            break

        # Build J^T J and -J^T r
        JtJ = [[0.0] * n_vars for _ in range(n_vars)]
        rhs = [0.0] * n_vars
        for r_val, row in zip(res_vec, rows):
            items = list(row.items())
            for i, gi in items:
                rhs[i] -= gi * r_val
                for j, gj in items:
                    JtJ[i][j] += gi * gj

        for i in range(n_vars):
            JtJ[i][i] += lam

        step = _solve_linear_system(JtJ, rhs)
        if step is None:
            lam *= 10.0
            continue

        # Clamp step magnitude for stability
        max_step = max((abs(s) for s in step), default=0.0)
        if max_step > step_limit:
            scale = step_limit / max_step
            step = [s * scale for s in step]

        if max_step < 1e-9 * max(1e-4, diag_p):
            break

        # Test candidate step
        cand = {pid: [xy[0], xy[1]] for pid, xy in coords.items()}
        for pid, idx_p in pt_to_idx.items():
            cand[pid][0] += step[2 * idx_p]
            cand[pid][1] += step[2 * idx_p + 1]

        cand_tuples = {pid: (xy[0], xy[1]) for pid, xy in cand.items()}
        new_err = 0.0
        for c in active_c:
            if any(pid not in cand_tuples for pid in c.points):
                continue
            r_new, _ = _constraint_residual_and_grad(c, cand_tuples, ang_scale=ang_scale)
            new_err += r_new * r_new
        if drag_pin is not None and drag_pin[0] in pt_to_idx:
            dpid, tx, ty = drag_pin
            new_err += (0.25 * (cand_tuples[dpid][0] - tx)) ** 2
            new_err += (0.25 * (cand_tuples[dpid][1] - ty)) ** 2

        if new_err <= total_err + 1e-9:
            coords = cand
            lam = max(1e-5, lam * 0.5)
        else:
            lam = min(1e4, lam * 5.0)

    # Commit updated coords
    for pid, xy in coords.items():
        if pid not in fixed_ids:
            points[pid].x = xy[0]
            points[pid].y = xy[1]

    c_final = {pid: (p.x, p.y) for pid, p in points.items()}
    max_res = max(
        (
            abs(_constraint_residual_and_grad(c, c_final, ang_scale=ang_scale)[0])
            for c in active_c
            if all(pid in c_final for pid in c.points)
        ),
        default=0.0,
    )
    free_pts = sum(1 for pid in points if not points[pid].is_ctrl and pid not in fixed_ids)
    dof = max(0, 2 * free_pts - len(active_c))
    return (max_res < conv_tol, max_res, dof)
