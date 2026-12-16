import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

EPS = 1e-9


@dataclass
class SketchPoint:
    id: int
    x: float
    y: float
    fixed: bool = False
    is_ctrl: bool = False
    is_helper: bool = False
    bind_edge_id: Optional[int] = None
    bind_u: Optional[float] = None
    bind_ref: Optional[Dict[str, Any]] = None

    def to_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


@dataclass
class LineEdge:
    id: int
    start_id: int
    end_id: int
    construction: bool = False
    kind: str = "line"


@dataclass
class ArcEdge:
    id: int
    start_id: int
    end_id: int
    via_id: int
    construction: bool = False
    kind: str = "arc"


@dataclass
class BSplineEdge:
    id: int
    start_id: int
    end_id: int
    ctrl_ids: List[int] = field(default_factory=list)
    degree: int = 3
    weights: Optional[List[float]] = None
    knots: Optional[List[float]] = None
    construction: bool = False
    kind: str = "bspline"


# ---------------------------------------------------------------------
# 3-POINT CIRCULAR ARC HELPERS
# ---------------------------------------------------------------------

def _norm_angle(a: float) -> float:
    twopi = 2.0 * math.pi
    a = a % twopi
    return a


def arc_circle_params(
    p1: Tuple[float, float],
    p_via: Tuple[float, float],
    p2: Tuple[float, float],
) -> Optional[Tuple[float, float, float, float, float]]:
    """
    Computes (cx, cy, radius, ang_start, sweep) for the arc p1 -> p_via -> p2.
    Returns None if the three points are nearly collinear.
    """
    x1, y1 = p1
    x2, y2 = p_via
    x3, y3 = p2

    span_sq = max(
        (x1 - x2) ** 2 + (y1 - y2) ** 2,
        (x2 - x3) ** 2 + (y2 - y3) ** 2,
        (x3 - x1) ** 2 + (y3 - y1) ** 2,
        1e-24,
    )
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-8 * span_sq:
        return None

    ux = (
        (x1 * x1 + y1 * y1) * (y2 - y3)
        + (x2 * x2 + y2 * y2) * (y3 - y1)
        + (x3 * x3 + y3 * y3) * (y1 - y2)
    ) / d
    uy = (
        (x1 * x1 + y1 * y1) * (x3 - x2)
        + (x2 * x2 + y2 * y2) * (x1 - x3)
        + (x3 * x3 + y3 * y3) * (x2 - x1)
    ) / d

    r = math.hypot(x1 - ux, y1 - uy)
    if r < 1e-12 or r > 1e12:
        return None

    a1 = math.atan2(y1 - uy, x1 - ux)
    a2 = math.atan2(y2 - uy, x2 - ux)
    a3 = math.atan2(y3 - uy, x3 - ux)

    # Check whether CCW from a1 to a3 contains a2
    ccw_13 = _norm_angle(a3 - a1)
    ccw_12 = _norm_angle(a2 - a1)
    if ccw_12 <= ccw_13:
        sweep = ccw_13
    else:
        sweep = ccw_13 - 2.0 * math.pi

    return (ux, uy, r, a1, sweep)


def sample_arc(
    p1: Tuple[float, float],
    p_via: Tuple[float, float],
    p2: Tuple[float, float],
    steps: int = 28,
) -> List[Tuple[float, float]]:
    params = arc_circle_params(p1, p_via, p2)
    if params is None:
        return [p1, p_via, p2]
    cx, cy, r, a1, sweep = params
    pts = []
    for i in range(steps + 1):
        t = i / steps
        ang = a1 + t * sweep
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    pts[0] = p1
    pts[-1] = p2
    return pts


def split_arc_at(
    p1: Tuple[float, float],
    p_via: Tuple[float, float],
    p2: Tuple[float, float],
    u: float,
) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Splits arc at u in (0, 1); returns (via_left, split_pt, via_right)."""
    u = max(0.002, min(0.998, u))
    params = arc_circle_params(p1, p_via, p2)
    if params is None:
        sx = p1[0] + u * (p2[0] - p1[0])
        sy = p1[1] + u * (p2[1] - p1[1])
        sp = (sx, sy)
        vl = (0.5 * (p1[0] + sx), 0.5 * (p1[1] + sy))
        vr = (0.5 * (sx + p2[0]), 0.5 * (sy + p2[1]))
        return vl, sp, vr

    cx, cy, r, a1, sweep = params
    a_split = a1 + u * sweep
    a_vl = a1 + 0.5 * u * sweep
    a_vr = a1 + (0.5 * (1.0 + u)) * sweep
    sp = (cx + r * math.cos(a_split), cy + r * math.sin(a_split))
    vl = (cx + r * math.cos(a_vl), cy + r * math.sin(a_vl))
    vr = (cx + r * math.cos(a_vr), cy + r * math.sin(a_vr))
    return vl, sp, vr


def arc_tangents(
    p1: Tuple[float, float],
    p_via: Tuple[float, float],
    p2: Tuple[float, float],
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Returns unit tangent leaving p1 and unit tangent arriving at p2."""
    params = arc_circle_params(p1, p_via, p2)
    if params is None:
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        m = math.hypot(dx, dy) or 1.0
        t = (dx / m, dy / m)
        return t, t
    cx, cy, r, a1, sweep = params
    sgn = 1.0 if sweep >= 0 else -1.0
    a2 = a1 + sweep
    t1 = (-sgn * math.sin(a1), sgn * math.cos(a1))
    t2 = (-sgn * math.sin(a2), sgn * math.cos(a2))
    return t1, t2


# ---------------------------------------------------------------------
# CLAMPED NURBS / B-SPLINE HELPERS (Cox-de Boor & Boehm Knot Insertion)
# ---------------------------------------------------------------------

def effective_degree(n_ctrl: int, degree: int) -> int:
    if n_ctrl <= 1:
        return 1
    return max(1, min(int(degree), n_ctrl - 1))


def clamped_uniform_knots(n_ctrl: int, degree: int) -> List[float]:
    p = effective_degree(n_ctrl, degree)
    m_interior = n_ctrl - p - 1
    knots = [0.0] * (p + 1)
    if m_interior > 0:
        for i in range(1, m_interior + 1):
            knots.append(i / (m_interior + 1))
    knots.extend([1.0] * (p + 1))
    return knots


def chord_length_knots(ctrl_pts: List[Tuple[float, float]], degree: int) -> List[float]:
    n = len(ctrl_pts)
    p = effective_degree(n, degree)
    m_int = n - p - 1
    if m_int <= 0:
        return clamped_uniform_knots(n, p)
    dists = [0.0]
    for i in range(1, n):
        dists.append(
            dists[-1] + math.hypot(ctrl_pts[i][0] - ctrl_pts[i - 1][0], ctrl_pts[i][1] - ctrl_pts[i - 1][1])
        )
    tot = dists[-1]
    if tot < 1e-9:
        return clamped_uniform_knots(n, p)
    t_vals = [d / tot for d in dists]
    knots = [0.0] * (p + 1)
    for j in range(1, m_int + 1):
        knots.append(sum(t_vals[j : j + p]) / p)
    knots.extend([1.0] * (p + 1))
    return knots


def fit_cubic_bezier_segment(samples: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    p0, p1 = samples[0], samples[-1]
    if len(samples) < 4:
        return [
            p0,
            (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0),
            (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0),
            p1,
        ]
    arc = [0.0]
    for i in range(1, len(samples)):
        arc.append(arc[-1] + math.hypot(samples[i][0] - samples[i - 1][0], samples[i][1] - samples[i - 1][1]))
    tot = arc[-1]
    if tot < 1e-9:
        return [p0, p0, p1, p1]
    a11 = a12 = a22 = 0.0
    rx1 = rx2 = ry1 = ry2 = 0.0
    for i in range(1, len(samples) - 1):
        t = arc[i] / tot
        omt = 1.0 - t
        b0 = omt * omt * omt
        b1 = 3.0 * omt * omt * t
        b2 = 3.0 * omt * t * t
        b3 = t * t * t
        qx = samples[i][0] - b0 * p0[0] - b3 * p1[0]
        qy = samples[i][1] - b0 * p0[1] - b3 * p1[1]
        a11 += b1 * b1
        a12 += b1 * b2
        a22 += b2 * b2
        rx1 += b1 * qx
        rx2 += b2 * qx
        ry1 += b1 * qy
        ry2 += b2 * qy
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-12:
        return [
            p0,
            (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0),
            (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0),
            p1,
        ]
    c1x = (rx1 * a22 - rx2 * a12) / det
    c2x = (a11 * rx2 - a12 * rx1) / det
    c1y = (ry1 * a22 - ry2 * a12) / det
    c2y = (a11 * ry2 - a12 * ry1) / det
    return [p0, (c1x, c1y), (c2x, c2y), p1]


def chord_length_knots(ctrl_pts: List[Tuple[float, float]], degree: int) -> List[float]:
    n = len(ctrl_pts)
    p = effective_degree(n, degree)
    m_int = n - p - 1
    if m_int <= 0:
        return clamped_uniform_knots(n, p)
    dists = [0.0]
    for i in range(1, n):
        dists.append(
            dists[-1] + math.hypot(ctrl_pts[i][0] - ctrl_pts[i - 1][0], ctrl_pts[i][1] - ctrl_pts[i - 1][1])
        )
    tot = dists[-1]
    if tot < 1e-9:
        return clamped_uniform_knots(n, p)
    t_vals = [d / tot for d in dists]
    knots = [0.0] * (p + 1)
    for j in range(1, m_int + 1):
        knots.append(sum(t_vals[j : j + p]) / p)
    knots.extend([1.0] * (p + 1))
    return knots


def fit_cubic_bezier_segment(samples: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    p0, p1 = samples[0], samples[-1]
    if len(samples) < 4:
        return [
            p0,
            (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0),
            (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0),
            p1,
        ]
    arc = [0.0]
    for i in range(1, len(samples)):
        arc.append(arc[-1] + math.hypot(samples[i][0] - samples[i - 1][0], samples[i][1] - samples[i - 1][1]))
    tot = arc[-1]
    if tot < 1e-9:
        return [p0, p0, p1, p1]
    a11 = a12 = a22 = 0.0
    rx1 = rx2 = ry1 = ry2 = 0.0
    for i in range(1, len(samples) - 1):
        t = arc[i] / tot
        omt = 1.0 - t
        b0 = omt * omt * omt
        b1 = 3.0 * omt * omt * t
        b2 = 3.0 * omt * t * t
        b3 = t * t * t
        qx = samples[i][0] - b0 * p0[0] - b3 * p1[0]
        qy = samples[i][1] - b0 * p0[1] - b3 * p1[1]
        a11 += b1 * b1
        a12 += b1 * b2
        a22 += b2 * b2
        rx1 += b1 * qx
        rx2 += b2 * qx
        ry1 += b1 * qy
        ry2 += b2 * qy
    det = a11 * a22 - a12 * a12
    if abs(det) < 1e-12:
        return [
            p0,
            (p0[0] + (p1[0] - p0[0]) / 3.0, p0[1] + (p1[1] - p0[1]) / 3.0),
            (p0[0] + 2.0 * (p1[0] - p0[0]) / 3.0, p0[1] + 2.0 * (p1[1] - p0[1]) / 3.0),
            p1,
        ]
    c1x = (rx1 * a22 - rx2 * a12) / det
    c2x = (a11 * rx2 - a12 * rx1) / det
    c1y = (ry1 * a22 - ry2 * a12) / det
    c2y = (a11 * ry2 - a12 * ry1) / det
    return [p0, (c1x, c1y), (c2x, c2y), p1]


def _normalize_weights_and_knots(
    n_ctrl: int,
    degree: int,
    weights: Optional[List[float]],
    knots: Optional[List[float]],
) -> Tuple[int, List[float], List[float]]:
    p = effective_degree(n_ctrl, degree)
    if weights is None or len(weights) != n_ctrl:
        w = [1.0] * n_ctrl
    else:
        w = [max(0.05, float(val)) for val in weights]

    expected_k = n_ctrl + p + 1
    if knots is None or len(knots) != expected_k:
        k = clamped_uniform_knots(n_ctrl, p)
    else:
        k = list(knots)
    return p, w, k


def _find_knot_span(n_ctrl: int, p: int, u: float, knots: List[float]) -> int:
    if u >= knots[n_ctrl]:
        return n_ctrl - 1
    if u <= knots[p]:
        return p
    low = p
    high = n_ctrl
    mid = (low + high) // 2
    while u < knots[mid] or u >= knots[mid + 1]:
        if u < knots[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def _basis_funs(span: int, u: float, p: int, knots: List[float]) -> List[float]:
    N = [0.0] * (p + 1)
    left = [0.0] * (p + 1)
    right = [0.0] * (p + 1)
    N[0] = 1.0
    for j in range(1, p + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = N[r] / denom if abs(denom) > 1e-12 else 0.0
            N[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        N[j] = saved
    return N


def eval_nurbs(
    ctrl_pts: List[Tuple[float, float]],
    degree: int,
    u: float,
    weights: Optional[List[float]] = None,
    knots: Optional[List[float]] = None,
) -> Tuple[float, float]:
    n = len(ctrl_pts)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return ctrl_pts[0]
    u = max(0.0, min(1.0, u))
    if u <= 1e-12:
        return ctrl_pts[0]
    if u >= 1.0 - 1e-12:
        return ctrl_pts[-1]

    p, w, k = _normalize_weights_and_knots(n, degree, weights, knots)
    span = _find_knot_span(n, p, u, k)
    N = _basis_funs(span, u, p, k)

    hx = hy = hw = 0.0
    for j in range(p + 1):
        idx = span - p + j
        wi = w[idx]
        coeff = N[j] * wi
        hx += coeff * ctrl_pts[idx][0]
        hy += coeff * ctrl_pts[idx][1]
        hw += coeff
    if abs(hw) < 1e-12:
        return ctrl_pts[0]
    return (hx / hw, hy / hw)


def sample_bspline(
    ctrl_pts: List[Tuple[float, float]],
    degree: int = 3,
    weights: Optional[List[float]] = None,
    knots: Optional[List[float]] = None,
    steps: int = 32,
) -> List[Tuple[float, float]]:
    n = len(ctrl_pts)
    if n <= 2 and (knots is None):
        return list(ctrl_pts)
    p, w, k = _normalize_weights_and_knots(n, degree, weights, knots)
    pts = [eval_nurbs(ctrl_pts, p, i / steps, w, k) for i in range(steps + 1)]
    pts[0] = ctrl_pts[0]
    pts[-1] = ctrl_pts[-1]
    return pts


def bspline_tangents(
    ctrl_pts: List[Tuple[float, float]],
    degree: int = 3,
    weights: Optional[List[float]] = None,
    knots: Optional[List[float]] = None,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Unit tangent leaving start and unit tangent arriving at end."""
    n = len(ctrl_pts)
    if n < 2:
        return (1.0, 0.0), (1.0, 0.0)

    # Start tangent: first distinct control point from P0
    t_start = (1.0, 0.0)
    for i in range(1, n):
        dx = ctrl_pts[i][0] - ctrl_pts[0][0]
        dy = ctrl_pts[i][1] - ctrl_pts[0][1]
        m = math.hypot(dx, dy)
        if m > 1e-12:
            t_start = (dx / m, dy / m)
            break

    # End tangent: from last distinct control point to Pn-1
    t_end = t_start
    for i in range(n - 2, -1, -1):
        dx = ctrl_pts[-1][0] - ctrl_pts[i][0]
        dy = ctrl_pts[-1][1] - ctrl_pts[i][1]
        m = math.hypot(dx, dy)
        if m > 1e-12:
            t_end = (dx / m, dy / m)
            break

    return t_start, t_end


def split_bspline_at(
    ctrl_pts: List[Tuple[float, float]],
    degree: int,
    u_split: float,
    weights: Optional[List[float]] = None,
    knots: Optional[List[float]] = None,
) -> Tuple[
    List[Tuple[float, float]], List[float], List[float],
    List[Tuple[float, float]], List[float], List[float],
    Tuple[float, float],
]:
    """
    Exact NURBS/B-spline subdivision at parameter u_split in (0, 1)
    via Boehm knot insertion.
    Returns (left_pts, left_w, left_knots, right_pts, right_w, right_knots, split_pt).
    """
    u_split = max(0.002, min(0.998, u_split))
    n = len(ctrl_pts)
    p, w, U = _normalize_weights_and_knots(n, degree, weights, knots)

    # Homogeneous coordinates
    H = [
        [ctrl_pts[i][0] * w[i], ctrl_pts[i][1] * w[i], w[i]]
        for i in range(n)
    ]

    # Existing multiplicity of u_split
    s = sum(1 for kv in U if abs(kv - u_split) <= 1e-9)
    r = max(0, p - s)

    for _ in range(r):
        # Find k such that U[k] <= u_split < U[k+1]
        k = p
        for idx in range(p, len(U) - p - 1):
            if U[idx] <= u_split + 1e-11 and u_split < U[idx + 1] - 1e-11:
                k = idx
        # Also catch exact knot match
        for idx in range(p, len(U) - p - 1):
            if abs(U[idx] - u_split) <= 1e-9 and U[idx + 1] > u_split + 1e-9:
                k = idx

        H_new = []
        cur_len = len(H)
        for i in range(cur_len + 1):
            if i <= k - p:
                H_new.append(list(H[i]))
            elif i >= k - s + 1:
                H_new.append(list(H[i - 1]))
            else:
                denom = U[i + p] - U[i]
                alpha = (u_split - U[i]) / denom if abs(denom) > 1e-12 else 0.0
                H_new.append([
                    (1.0 - alpha) * H[i - 1][0] + alpha * H[i][0],
                    (1.0 - alpha) * H[i - 1][1] + alpha * H[i][1],
                    (1.0 - alpha) * H[i - 1][2] + alpha * H[i][2],
                ])
        H = H_new
        U = U[: k + 1] + [u_split] + U[k + 1 :]
        s += 1

    # Find first occurrence of u_split in U
    first_u = next(i for i, kv in enumerate(U) if abs(kv - u_split) <= 1e-9)
    split_idx = first_u - 1

    left_H = H[: split_idx + 1]
    right_H = H[split_idx:]

    left_raw_k = U[: first_u + p] + [u_split]
    right_raw_k = [u_split] + U[first_u:]

    # Normalize knot vectors to [0, 1]
    left_k = [max(0.0, min(1.0, kv / u_split)) for kv in left_raw_k]
    denom_r = 1.0 - u_split
    right_k = [max(0.0, min(1.0, (kv - u_split) / denom_r)) for kv in right_raw_k]

    def _from_hom(h_list):
        pts_out = []
        w_out = []
        for hx, hy, hw in h_list:
            hw_safe = hw if abs(hw) > 1e-12 else 1.0
            pts_out.append((hx / hw_safe, hy / hw_safe))
            w_out.append(hw_safe)
        return pts_out, w_out

    l_pts, l_w = _from_hom(left_H)
    r_pts, r_w = _from_hom(right_H)
    split_pt = l_pts[-1]
    r_pts[0] = split_pt
    return l_pts, l_w, left_k, r_pts, r_w, right_k, split_pt
