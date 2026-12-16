import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from sketcher.entities import (
    sample_arc,
    split_arc_at,
    arc_tangents,
    eval_nurbs,
    sample_bspline,
    split_bspline_at,
    bspline_tangents,
)

EPS = 1e-12


def dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def signed_area(poly: List[Tuple[float, float]]) -> float:
    n = len(poly)
    s = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def interior_angle_from_tangents(
    t_prev_in: Tuple[float, float],
    t_next_out: Tuple[float, float],
) -> float:
    ux, uy = -t_prev_in[0], -t_prev_in[1]
    vx, vy = t_next_out[0], t_next_out[1]
    if math.hypot(ux, uy) < EPS or math.hypot(vx, vy) < EPS:
        return 180.0
    ang = math.atan2(vx * uy - vy * ux, vx * ux + vy * uy)
    if ang <= 0:
        ang += 2.0 * math.pi
    return math.degrees(ang)


def point_in_poly(pt: Tuple[float, float], poly: List[Tuple[float, float]]) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)) and (
            x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-18) + x1
        ):
            inside = not inside
    return inside


def orient(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(
    a: Tuple[float, float],
    b: Tuple[float, float],
    p: Tuple[float, float],
    tol: float = 1e-4,
) -> bool:
    seg_len = dist(a, b)
    if abs(orient(a, b, p)) > tol * max(1e-12, seg_len):
        return False
    return (
        min(a[0], b[0]) - tol <= p[0] <= max(a[0], b[0]) + tol
        and min(a[1], b[1]) - tol <= p[1] <= max(a[1], b[1]) + tol
    )


def segments_properly_intersect(
    a: Tuple[float, float],
    b: Tuple[float, float],
    c: Tuple[float, float],
    d: Tuple[float, float],
) -> bool:
    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    eps_o = max(1e-24, 1e-9 * dist(a, b) * dist(c, d))
    if (o1 > eps_o and o2 < -eps_o or o1 < -eps_o and o2 > eps_o) and (
        o3 > eps_o and o4 < -eps_o or o3 < -eps_o and o4 > eps_o
    ):
        return True
    return False


@dataclass
class BoundaryEdge:
    p_start: Tuple[float, float]
    p_end: Tuple[float, float]
    kind: str = "line"  # "line" | "bspline" | "arc"
    samples: List[Tuple[float, float]] = field(default_factory=list)
    curve_data: Optional[Dict[str, Any]] = None
    source_id: Optional[int] = None
    is_internal_cut: bool = False

    def __post_init__(self):
        if not self.samples:
            self.samples = [self.p_start, self.p_end]

    def reversed(self) -> "BoundaryEdge":
        new_cd = None
        if self.kind == "arc" and self.curve_data:
            new_cd = {"via_pt": self.curve_data["via_pt"]}
        elif self.kind == "bspline" and self.curve_data:
            ctrl = list(reversed(self.curve_data["ctrl_pts"]))
            w = self.curve_data.get("weights")
            k = self.curve_data.get("knots")
            new_cd = {
                "ctrl_pts": ctrl,
                "degree": self.curve_data.get("degree", 3),
                "weights": list(reversed(w)) if w is not None else None,
                "knots": [1.0 - kv for kv in reversed(k)] if k is not None else None,
            }
        return BoundaryEdge(
            p_start=self.p_end,
            p_end=self.p_start,
            kind=self.kind,
            samples=list(reversed(self.samples)),
            curve_data=new_cd,
            source_id=self.source_id,
            is_internal_cut=self.is_internal_cut,
        )

    def tangents(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        if self.kind == "arc" and self.curve_data:
            return arc_tangents(self.p_start, self.curve_data["via_pt"], self.p_end)
        if self.kind == "bspline" and self.curve_data:
            return bspline_tangents(
                self.curve_data["ctrl_pts"],
                self.curve_data.get("degree", 3),
                self.curve_data.get("weights"),
                self.curve_data.get("knots"),
            )
        dx, dy = self.p_end[0] - self.p_start[0], self.p_end[1] - self.p_start[1]
        m = math.hypot(dx, dy) or 1.0
        t = (dx / m, dy / m)
        return t, t

    def eval_u(self, u: float) -> Tuple[float, float]:
        u = max(0.0, min(1.0, u))
        if u <= 0.0:
            return self.p_start
        if u >= 1.0:
            return self.p_end
        if self.kind == "line" and len(self.samples) == 2:
            return (
                self.p_start[0] + u * (self.p_end[0] - self.p_start[0]),
                self.p_start[1] + u * (self.p_end[1] - self.p_start[1]),
            )
        if len(self.samples) < 2:
            return self.p_start

        cum = getattr(self, "_cum_lens", None)
        if cum is None or len(cum) != len(self.samples):
            cum = [0.0]
            for i in range(len(self.samples) - 1):
                cum.append(cum[-1] + dist(self.samples[i], self.samples[i + 1]))
            self._cum_lens = cum

        total = cum[-1]
        if total < EPS:
            return self.p_start
        target = u * total
        for i in range(len(cum) - 1):
            if cum[i] <= target <= cum[i + 1]:
                seg_l = cum[i + 1] - cum[i]
                t = (target - cum[i]) / seg_l if seg_l > EPS else 0.0
                ax, ay = self.samples[i]
                bx, by = self.samples[i + 1]
                return (ax + t * (bx - ax), ay + t * (by - ay))
        return self.p_end

    def split_at_u(self, u: float) -> Tuple["BoundaryEdge", Tuple[float, float], "BoundaryEdge"]:
        u = max(0.002, min(0.998, u))
        if self.kind == "arc" and self.curve_data:
            vl, sp, vr = split_arc_at(self.p_start, self.curve_data["via_pt"], self.p_end, u)
            e1 = BoundaryEdge(
                p_start=self.p_start,
                p_end=sp,
                kind="arc",
                samples=sample_arc(self.p_start, vl, sp, steps=20),
                curve_data={"via_pt": vl},
                source_id=self.source_id,
                is_internal_cut=self.is_internal_cut,
            )
            e2 = BoundaryEdge(
                p_start=sp,
                p_end=self.p_end,
                kind="arc",
                samples=sample_arc(sp, vr, self.p_end, steps=20),
                curve_data={"via_pt": vr},
                source_id=self.source_id,
                is_internal_cut=self.is_internal_cut,
            )
            return e1, sp, e2

        if self.kind == "bspline" and self.curve_data:
            ctrl = self.curve_data["ctrl_pts"]
            deg = self.curve_data.get("degree", 3)
            w = self.curve_data.get("weights")
            k = self.curve_data.get("knots")
            target = self.eval_u(u)
            best_t = u
            best_d = float("inf")
            for i in range(1, 64):
                ti = i / 64.0
                di = dist(eval_nurbs(ctrl, deg, ti, w, k), target)
                if di < best_d:
                    best_d = di
                    best_t = ti
            lo = max(0.001, best_t - 1.0 / 64.0)
            hi = min(0.999, best_t + 1.0 / 64.0)
            phi = 0.6180339887498949
            for _ in range(16):
                m1 = hi - phi * (hi - lo)
                m2 = lo + phi * (hi - lo)
                if dist(eval_nurbs(ctrl, deg, m1, w, k), target) < dist(eval_nurbs(ctrl, deg, m2, w, k), target):
                    hi = m2
                else:
                    lo = m1
            t_nurbs = 0.5 * (lo + hi)
            l_pts, l_w, l_k, r_pts, r_w, r_k, sp = split_bspline_at(ctrl, deg, t_nurbs, w, k)
            e1 = BoundaryEdge(
                p_start=self.p_start,
                p_end=sp,
                kind="bspline",
                samples=sample_bspline(l_pts, deg, l_w, l_k, steps=24),
                curve_data={"ctrl_pts": l_pts, "degree": deg, "weights": l_w, "knots": l_k},
                source_id=self.source_id,
                is_internal_cut=self.is_internal_cut,
            )
            e2 = BoundaryEdge(
                p_start=sp,
                p_end=self.p_end,
                kind="bspline",
                samples=sample_bspline(r_pts, deg, r_w, r_k, steps=24),
                curve_data={"ctrl_pts": r_pts, "degree": deg, "weights": r_w, "knots": r_k},
                source_id=self.source_id,
                is_internal_cut=self.is_internal_cut,
            )
            return e1, sp, e2

        sp = (
            self.p_start[0] + u * (self.p_end[0] - self.p_start[0]),
            self.p_start[1] + u * (self.p_end[1] - self.p_start[1]),
        )
        return (
            BoundaryEdge(
                p_start=self.p_start, p_end=sp, kind="line",
                samples=[self.p_start, sp], source_id=self.source_id,
                is_internal_cut=self.is_internal_cut,
            ),
            sp,
            BoundaryEdge(
                p_start=sp, p_end=self.p_end, kind="line",
                samples=[sp, self.p_end], source_id=self.source_id,
                is_internal_cut=self.is_internal_cut,
            ),
        )


def ensure_ccw_edges(edges: List[BoundaryEdge]) -> List[BoundaryEdge]:
    dense = []
    for e in edges:
        dense.extend(e.samples[:-1])
    if len(dense) >= 3 and signed_area(dense) < 0:
        return [e.reversed() for e in reversed(edges)]
    return list(edges)


def flatten_edges_with_corner_map(
    edges: List[BoundaryEdge],
) -> Tuple[List[Tuple[float, float]], List[int]]:
    dense: List[Tuple[float, float]] = []
    c_idx: List[int] = []
    for e in edges:
        c_idx.append(len(dense))
        dense.extend(e.samples[:-1])
    return dense, c_idx


@dataclass
class QuadBlock:
    edges: List[BoundaryEdge]

    @property
    def corners(self) -> List[Tuple[float, float]]:
        return [e.p_start for e in self.edges]

    def skewness(self, grid_n: int = 8) -> Tuple[float, bool]:
        if len(self.edges) != 4:
            return 1.0, True
        tangs = [e.tangents() for e in self.edges]
        angles = []
        for i in range(4):
            t_in = tangs[(i - 1) % 4][1]
            t_out = tangs[i][0]
            angles.append(interior_angle_from_tangents(t_in, t_out))
        has_concave = any(a >= 179.0 for a in angles)
        theta_max = max(angles)
        theta_min = min(angles)
        corner_skew = max((theta_max - 90.0) / 90.0, (90.0 - theta_min) / 90.0)

        folded, int_skew = self.tfi_quality(grid_n)
        if folded:
            return 1.0, has_concave
        return min(1.0, max(0.0, corner_skew, int_skew)), has_concave

    def coons_eval(self, u: float, v: float) -> Tuple[float, float]:
        eb, er, et, el = self.edges
        p00, p10, p11, p01 = eb.p_start, er.p_start, et.p_start, el.p_start
        cb = eb.eval_u(u)
        ct = et.eval_u(1.0 - u)
        cl = el.eval_u(1.0 - v)
        cr = er.eval_u(v)
        x = (
            (1.0 - v) * cb[0] + v * ct[0] + (1.0 - u) * cl[0] + u * cr[0]
            - ((1.0 - u) * (1.0 - v) * p00[0] + u * (1.0 - v) * p10[0] + u * v * p11[0] + (1.0 - u) * v * p01[0])
        )
        y = (
            (1.0 - v) * cb[1] + v * ct[1] + (1.0 - u) * cl[1] + u * cr[1]
            - ((1.0 - u) * (1.0 - v) * p00[1] + u * (1.0 - v) * p10[1] + u * v * p11[1] + (1.0 - u) * v * p01[1])
        )
        return (x, y)

    def tfi_quality(self, n: int = 6) -> Tuple[bool, float]:
        if len(self.edges) != 4:
            return True, 1.0
        corners = self.corners
        xs = [p[0] for p in corners]
        ys = [p[1] for p in corners]
        blk_diag = max(1e-12, math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        area_eps = 1e-9 * blk_diag * blk_diag
        len_eps = 1e-8 * blk_diag

        grid = [[self.coons_eval(i / n, j / n) for j in range(n + 1)] for i in range(n + 1)]
        folded = False
        max_sk = 0.0
        tri_areas = []
        for i in range(n):
            for j in range(n):
                p00 = grid[i][j]
                p10 = grid[i + 1][j]
                p11 = grid[i + 1][j + 1]
                p01 = grid[i][j + 1]
                a1 = orient(p00, p10, p11)
                a2 = orient(p00, p11, p01)
                if a1 <= area_eps or a2 <= area_eps:
                    folded = True
                tri_areas.append(a1)
                tri_areas.append(a2)
                pts = (p00, p10, p11, p01)
                for k in range(4):
                    a = pts[(k - 1) % 4]
                    b = pts[k]
                    c = pts[(k + 1) % 4]
                    dx1, dy1 = b[0] - a[0], b[1] - a[1]
                    dx2, dy2 = c[0] - b[0], c[1] - b[1]
                    m1, m2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
                    if m1 > len_eps and m2 > len_eps:
                        ang = interior_angle_from_tangents((dx1 / m1, dy1 / m1), (dx2 / m2, dy2 / m2))
                        sk = abs(ang - 90.0) / 90.0
                        if sk > max_sk:
                            max_sk = sk
        if not folded and tri_areas:
            avg_a = sum(tri_areas) / len(tri_areas)
            if avg_a > area_eps and min(tri_areas) < 0.02 * avg_a:
                folded = True
        return folded, min(1.0, max_sk)

    def is_tfi_folded(self) -> bool:
        folded, _ = self.tfi_quality(6)
        return folded

    def polygon_points(self) -> List[Tuple[float, float]]:
        pts: List[Tuple[float, float]] = []
        for e in self.edges:
            pts.extend(e.samples[:-1])
        return pts

    def centroid(self) -> Tuple[float, float]:
        pts = self.corners
        return (
            sum(p[0] for p in pts) / len(pts),
            sum(p[1] for p in pts) / len(pts),
        )

    def tfi_grid(
        self,
        nx: int = 6,
        ny: int = 6,
        u_params: Optional[List[float]] = None,
        v_params: Optional[List[float]] = None,
    ) -> Tuple[List[List[Tuple[float, float]]], List[List[Tuple[float, float]]]]:
        if len(self.edges) != 4:
            return [], []

        us = u_params if (u_params and len(u_params) >= 2) else [i / max(1, nx) for i in range(max(1, nx) + 1)]
        vs = v_params if (v_params and len(v_params) >= 2) else [j / max(1, ny) for j in range(max(1, ny) + 1)]

        u_dense = [i / 24.0 for i in range(25)]
        v_dense = [j / 24.0 for j in range(25)]

        u_lines = [[self.coons_eval(u, v) for u in u_dense] for v in vs[1:-1]]
        v_lines = [[self.coons_eval(u, v) for v in v_dense] for u in us[1:-1]]
        return u_lines, v_lines
