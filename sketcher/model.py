import json
import math
from typing import Any, Dict, List, Optional, Tuple
from sketcher.entities import (
    SketchPoint,
    LineEdge,
    ArcEdge,
    BSplineEdge,
    sample_arc,
    split_arc_at,
    arc_tangents,
    effective_degree,
    clamped_uniform_knots,
    chord_length_knots,
    fit_cubic_bezier_segment,
    eval_nurbs,
    effective_degree,
    clamped_uniform_knots,
    chord_length_knots,
    fit_cubic_bezier_segment,
    eval_nurbs,
    sample_bspline,
    split_bspline_at,
    bspline_tangents,
)
from sketcher.constraints import Constraint, solve_constraints


class Sketch:
    def __init__(self):
        self.points: Dict[int, SketchPoint] = {}
        self.edges: Dict[int, Any] = {}
        self.constraints: Dict[int, Constraint] = {}
        self._next_pt_id = 1
        self._next_edge_id = 1
        self._next_con_id = 1
        self._undo_stack: List[str] = []

    def clear(self):
        self.points.clear()
        self.edges.clear()
        self.constraints.clear()
        self._next_pt_id = 1
        self._next_edge_id = 1
        self._next_con_id = 1

    def push_undo(self):
        snap = json.dumps(self.to_dict())
        if not self._undo_stack or self._undo_stack[-1] != snap:
            self._undo_stack.append(snap)
            if len(self._undo_stack) > 40:
                self._undo_stack.pop(0)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        snap = self._undo_stack.pop()
        self.from_dict(json.loads(snap))
        return True

    def add_point(
        self,
        x: float,
        y: float,
        fixed: bool = False,
        is_ctrl: bool = False,
        is_helper: bool = False,
    ) -> int:
        pid = self._next_pt_id
        self._next_pt_id += 1
        self.points[pid] = SketchPoint(
            id=pid,
            x=float(x),
            y=float(y),
            fixed=fixed,
            is_ctrl=is_ctrl,
            is_helper=is_helper,
        )
        if is_helper:
            self.rebind_helper_point(pid)
        return pid

    def add_line(self, start_id: int, end_id: int, construction: bool = False) -> int:
        eid = self._next_edge_id
        self._next_edge_id += 1
        self.edges[eid] = LineEdge(id=eid, start_id=start_id, end_id=end_id, construction=construction)
        return eid

    def add_arc(self, start_id: int, via_pt: Tuple[float, float], end_id: int, construction: bool = False) -> int:
        via_id = self.add_point(via_pt[0], via_pt[1], is_ctrl=True)
        eid = self._next_edge_id
        self._next_edge_id += 1
        self.edges[eid] = ArcEdge(id=eid, start_id=start_id, end_id=end_id, via_id=via_id, construction=construction)
        return eid

    def add_bspline(
        self,
        start_id: int,
        ctrl_pts: List[Tuple[float, float]],
        end_id: int,
        degree: int = 3,
        weights: Optional[List[float]] = None,
        knots: Optional[List[float]] = None,
        construction: bool = False,
    ) -> int:
        cids = [self.add_point(p[0], p[1], is_ctrl=True) for p in ctrl_pts]
        eid = self._next_edge_id
        self._next_edge_id += 1
        self.edges[eid] = BSplineEdge(
            id=eid,
            start_id=start_id,
            end_id=end_id,
            ctrl_ids=cids,
            degree=degree,
            weights=weights,
            knots=knots,
            construction=construction,
        )
        return eid

    def convert_bspline_edge(self, eid: int, target_mode: str) -> List[int]:
        """Converts an existing BSplineEdge between Bezier, B-Spline degrees, Chord, or 3-Deg Bezier segments."""
        edge = self.edges.get(eid)
        if not isinstance(edge, BSplineEdge):
            return []
        all_pts = (
            [self.points[edge.start_id].to_tuple()]
            + [self.points[cid].to_tuple() for cid in edge.ctrl_ids if cid in self.points]
            + [self.points[edge.end_id].to_tuple()]
        )
        n = len(all_pts)
        if n < 2:
            return [eid]

        if target_mode == "Bezier (Full Deg)":
            edge.degree = max(1, n - 1)
            edge.knots = None
            return [eid]
        if target_mode == "B-Spline (Deg 2)":
            edge.degree = min(2, max(1, n - 1))
            edge.knots = None
            return [eid]
        if target_mode == "B-Spline (Deg 3)":
            edge.degree = min(3, max(1, n - 1))
            edge.knots = None
            return [eid]
        if target_mode == "B-Spline (Deg 5)":
            edge.degree = min(5, max(1, n - 1))
            edge.knots = None
            return [eid]
        if target_mode == "B-Spline (Chord)":
            p = min(3, max(1, n - 1))
            edge.degree = p
            edge.knots = chord_length_knots(all_pts, p)
            return [eid]

        if target_mode == "3-Deg Bezier (Split)":
            if n <= 4:
                edge.degree = max(1, n - 1)
                edge.knots = None
                return [eid]

            constr = edge.construction
            start_pid = edge.start_id
            end_pid = edge.end_id
            segments: List[Tuple[List[Tuple[float, float]], Optional[List[float]], int]] = []

            if edge.degree <= 3:
                cur_pts = list(all_pts)
                cur_w = list(edge.weights) if edge.weights else None
                cur_deg = effective_degree(n, edge.degree)
                cur_k = list(edge.knots) if edge.knots else clamped_uniform_knots(n, cur_deg)

                for _ in range(len(cur_pts) + 8):
                    u_int = next((kv for kv in cur_k if 1e-6 < kv < 1.0 - 1e-6), None)
                    if u_int is None:
                        segments.append((cur_pts, cur_w, cur_deg))
                        break
                    l_pts, l_w, _lk, r_pts, r_w, r_k, _sp = split_bspline_at(
                        cur_pts, cur_deg, u_int, cur_w, cur_k
                    )
                    segments.append((l_pts, l_w, cur_deg))
                    cur_pts, cur_w, cur_k = r_pts, r_w, r_k

                # Elevate deg=2 segments to exact deg=3 cubic Beziers
                elevated = []
                for s_pts, s_w, s_deg in segments:
                    if s_deg == 2 and len(s_pts) == 3 and s_w is None:
                        b0, b1, b2 = s_pts
                        c1 = ((b0[0] + 2.0 * b1[0]) / 3.0, (b0[1] + 2.0 * b1[1]) / 3.0)
                        c2 = ((2.0 * b1[0] + b2[0]) / 3.0, (2.0 * b1[1] + b2[1]) / 3.0)
                        elevated.append(([b0, c1, c2, b2], None, 3))
                    else:
                        elevated.append((s_pts, s_w, s_deg))
                segments = elevated
            else:
                num_segs = max(2, n - 3)
                for seg_i in range(num_segs):
                    u0 = seg_i / num_segs
                    u1 = (seg_i + 1) / num_segs
                    samp = [
                        eval_nurbs(all_pts, edge.degree, u0 + (u1 - u0) * (k / 14.0), edge.weights, edge.knots)
                        for k in range(15)
                    ]
                    bez_pts = fit_cubic_bezier_segment(samp)
                    segments.append((bez_pts, None, 3))

            if len(segments) <= 1:
                edge.degree = min(3, max(1, n - 1))
                edge.knots = None
                return [eid]

            self.edges.pop(eid, None)
            for cid in edge.ctrl_ids:
                self.points.pop(cid, None)

            new_eids: List[int] = []
            prev_pid = start_pid
            for idx_s, (s_pts, s_w, s_deg) in enumerate(segments):
                if idx_s == len(segments) - 1:
                    nxt_pid = end_pid
                else:
                    anchor = s_pts[-1]
                    nxt_pid = self.add_point(anchor[0], anchor[1])
                new_eid = self.add_bspline(
                    prev_pid, s_pts[1:-1], nxt_pid,
                    degree=s_deg, weights=s_w, knots=None, construction=constr,
                )
                new_eids.append(new_eid)
                prev_pid = nxt_pid
            self._cleanup_orphans()
            return new_eids

        return [eid]

    def convert_bspline_edge(self, eid: int, target_mode: str) -> List[int]:
        """Converts an existing BSplineEdge between Bezier, B-Spline degrees, Chord, or 3-Deg Bezier segments."""
        edge = self.edges.get(eid)
        if not isinstance(edge, BSplineEdge):
            return []
        all_pts = (
            [self.points[edge.start_id].to_tuple()]
            + [self.points[cid].to_tuple() for cid in edge.ctrl_ids if cid in self.points]
            + [self.points[edge.end_id].to_tuple()]
        )
        n = len(all_pts)
        if n < 2:
            return [eid]

        if target_mode == "Bezier (Full Deg)":
            edge.degree = max(1, n - 1)
            edge.knots = None
            return [eid]
        if target_mode == "B-Spline (Deg 2)":
            edge.degree = min(2, max(1, n - 1))
            edge.knots = None
            return [eid]
        if target_mode == "B-Spline (Deg 3)":
            edge.degree = min(3, max(1, n - 1))
            edge.knots = None
            return [eid]
        if target_mode == "B-Spline (Deg 5)":
            edge.degree = min(5, max(1, n - 1))
            edge.knots = None
            return [eid]
        if target_mode == "B-Spline (Chord)":
            p = min(3, max(1, n - 1))
            edge.degree = p
            edge.knots = chord_length_knots(all_pts, p)
            return [eid]

        if target_mode == "3-Deg Bezier (Split)":
            if n <= 4:
                edge.degree = max(1, n - 1)
                edge.knots = None
                return [eid]

            constr = edge.construction
            start_pid = edge.start_id
            end_pid = edge.end_id
            segments: List[Tuple[List[Tuple[float, float]], Optional[List[float]], int]] = []

            if edge.degree <= 3:
                cur_pts = list(all_pts)
                cur_w = list(edge.weights) if edge.weights else None
                cur_deg = effective_degree(n, edge.degree)
                cur_k = list(edge.knots) if edge.knots else clamped_uniform_knots(n, cur_deg)

                for _ in range(len(cur_pts) + 8):
                    u_int = next((kv for kv in cur_k if 1e-6 < kv < 1.0 - 1e-6), None)
                    if u_int is None:
                        segments.append((cur_pts, cur_w, cur_deg))
                        break
                    l_pts, l_w, _lk, r_pts, r_w, r_k, _sp = split_bspline_at(
                        cur_pts, cur_deg, u_int, cur_w, cur_k
                    )
                    segments.append((l_pts, l_w, cur_deg))
                    cur_pts, cur_w, cur_k = r_pts, r_w, r_k

                # Elevate deg=2 segments to exact deg=3 cubic Beziers
                elevated = []
                for s_pts, s_w, s_deg in segments:
                    if s_deg == 2 and len(s_pts) == 3 and s_w is None:
                        b0, b1, b2 = s_pts
                        c1 = ((b0[0] + 2.0 * b1[0]) / 3.0, (b0[1] + 2.0 * b1[1]) / 3.0)
                        c2 = ((2.0 * b1[0] + b2[0]) / 3.0, (2.0 * b1[1] + b2[1]) / 3.0)
                        elevated.append(([b0, c1, c2, b2], None, 3))
                    else:
                        elevated.append((s_pts, s_w, s_deg))
                segments = elevated
            else:
                num_segs = max(2, n - 3)
                for seg_i in range(num_segs):
                    u0 = seg_i / num_segs
                    u1 = (seg_i + 1) / num_segs
                    samp = [
                        eval_nurbs(all_pts, edge.degree, u0 + (u1 - u0) * (k / 14.0), edge.weights, edge.knots)
                        for k in range(15)
                    ]
                    bez_pts = fit_cubic_bezier_segment(samp)
                    segments.append((bez_pts, None, 3))

            if len(segments) <= 1:
                edge.degree = min(3, max(1, n - 1))
                edge.knots = None
                return [eid]

            self.edges.pop(eid, None)
            for cid in edge.ctrl_ids:
                self.points.pop(cid, None)

            new_eids: List[int] = []
            prev_pid = start_pid
            for idx_s, (s_pts, s_w, s_deg) in enumerate(segments):
                if idx_s == len(segments) - 1:
                    nxt_pid = end_pid
                else:
                    anchor = s_pts[-1]
                    nxt_pid = self.add_point(anchor[0], anchor[1])
                new_eid = self.add_bspline(
                    prev_pid, s_pts[1:-1], nxt_pid,
                    degree=s_deg, weights=s_w, knots=None, construction=constr,
                )
                new_eids.append(new_eid)
                prev_pid = nxt_pid
            self._cleanup_orphans()
            return new_eids

        return [eid]

    def add_constraint(self, ctype: str, point_ids: List[int], value: float = 0.0) -> int:
        cid = self._next_con_id
        self._next_con_id += 1
        if ctype == "fix" and point_ids:
            if point_ids[0] in self.points:
                self.points[point_ids[0]].fixed = True
        self.constraints[cid] = Constraint(id=cid, ctype=ctype, points=list(point_ids), value=float(value))
        return cid

    def remove_constraint(self, cid: int):
        c = self.constraints.pop(cid, None)
        if c and c.ctype == "fix" and c.points:
            pid = c.points[0]
            if pid in self.points and not any(
                oc.ctype == "fix" and pid in oc.points for oc in self.constraints.values()
            ):
                self.points[pid].fixed = False

    def delete_edge(self, eid: int):
        edge = self.edges.pop(eid, None)
        if edge is None:
            return
        for pid, pt in list(self.points.items()):
            if pt.is_helper and pt.bind_edge_id == eid:
                pt.bind_edge_id = None
                pt.bind_u = None
                self.rebind_helper_point(pid)
        self._cleanup_orphans()

    def delete_vertex(self, pid: int):
        pt = self.points.get(pid)
        if pt is None:
            return

        if pt.is_ctrl:
            for eid, e in list(self.edges.items()):
                if isinstance(e, BSplineEdge) and pid in e.ctrl_ids:
                    if len(e.ctrl_ids) > 1:
                        idx = e.ctrl_ids.index(pid)
                        e.ctrl_ids.pop(idx)
                        e.knots = None
                        if e.weights is not None and len(e.weights) > idx + 1:
                            e.weights.pop(idx + 1)
                    else:
                        self.edges[eid] = LineEdge(
                            id=eid, start_id=e.start_id, end_id=e.end_id, construction=e.construction
                        )
                elif isinstance(e, ArcEdge) and e.via_id == pid:
                    self.edges[eid] = LineEdge(
                        id=eid, start_id=e.start_id, end_id=e.end_id, construction=e.construction
                    )
            self.points.pop(pid, None)
            self._cleanup_orphans()
            return

        if pt.is_helper:
            all_inc = [
                eid for eid, e in self.edges.items()
                if e.start_id == pid or e.end_id == pid
            ]
            for eid in all_inc:
                self.edges.pop(eid, None)
            self.points.pop(pid, None)
            bad_c = [
                cid for cid, c in self.constraints.items()
                if any(p not in self.points for p in c.points)
            ]
            for cid in bad_c:
                self.constraints.pop(cid, None)
            self._cleanup_orphans()
            return

        real_inc = [
            e for e in self.edges.values()
            if not e.construction and (e.start_id == pid or e.end_id == pid)
        ]
        all_inc = [
            eid for eid, e in self.edges.items()
            if e.start_id == pid or e.end_id == pid
        ]

        bridge_pair = None
        if len(real_inc) == 2:
            e1, e2 = real_inc[0], real_inc[1]
            o1 = e1.end_id if e1.start_id == pid else e1.start_id
            o2 = e2.end_id if e2.start_id == pid else e2.start_id
            if o1 != o2 and not any(
                (e.start_id == o1 and e.end_id == o2) or (e.start_id == o2 and e.end_id == o1)
                for e in self.edges.values()
            ):
                bridge_pair = (o1, o2)

        for eid in all_inc:
            self.edges.pop(eid, None)

        if bridge_pair is not None:
            self.add_line(bridge_pair[0], bridge_pair[1])

        self.points.pop(pid, None)
        bad_c = [
            cid for cid, c in self.constraints.items()
            if any(p not in self.points for p in c.points)
        ]
        for cid in bad_c:
            self.constraints.pop(cid, None)
        self._cleanup_orphans()

    def _model_diag(self) -> float:
        pts = [p.to_tuple() for p in self.points.values() if not p.is_ctrl and not p.is_helper]
        if len(pts) < 2:
            pts = [p.to_tuple() for p in self.points.values() if not p.is_ctrl]
        if len(pts) < 2:
            return 100.0
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        d = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        return d if d > 1e-15 else 100.0

    def rebind_helper_point(self, pid: int, edge_id: Optional[int] = None, u_param: Optional[float] = None):
        pt = self.points.get(pid)
        if pt is None or not pt.is_helper:
            return

        if edge_id is not None and edge_id in self.edges and not self.edges[edge_id].construction:
            e = self.edges[edge_id]
            if e.start_id in self.points and e.end_id in self.points:
                u = max(0.0, min(1.0, float(0.5 if u_param is None else u_param)))
                be = self._edge_to_boundary(e)
                pt.x, pt.y = be.eval_u(u)
                pt.bind_edge_id = edge_id
                pt.bind_u = u
                pt.bind_ref = None
                return

        diag = self._model_diag()
        edge_tol = max(1e-9, 1e-4 * diag)
        best_eid = None
        best_u = 0.5
        best_d = edge_tol

        for eid, edge in self.edges.items():
            if edge.construction or edge.start_id not in self.points or edge.end_id not in self.points:
                continue
            pts = self.edge_samples(edge, steps=(28 if isinstance(edge, ArcEdge) else 32))
            seg_lens = [math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1)]
            total = sum(seg_lens)
            if total < 1e-15:
                continue
            cum = 0.0
            for k in range(len(pts) - 1):
                ax, ay = pts[k]
                bx, by = pts[k + 1]
                vx, vy = bx - ax, by - ay
                l2 = vx * vx + vy * vy
                t = max(0.0, min(1.0, ((pt.x - ax) * vx + (pt.y - ay) * vy) / l2)) if l2 > 1e-18 else 0.0
                px, py = ax + t * vx, ay + t * vy
                d = math.hypot(pt.x - px, pt.y - py)
                if d < best_d:
                    best_d = d
                    best_eid = eid
                    best_u = (cum + t * seg_lens[k]) / total
                cum += seg_lens[k]

        if best_eid is not None:
            be = self._edge_to_boundary(self.edges[best_eid])
            pt.x, pt.y = be.eval_u(best_u)
            pt.bind_edge_id = best_eid
            pt.bind_u = best_u
            pt.bind_ref = None
            return

        pt.bind_edge_id = None
        pt.bind_u = None
        anchors = [
            [apid, ap.x, ap.y]
            for apid, ap in sorted(self.points.items())
            if apid != pid and not ap.is_helper
        ]
        if anchors:
            pt.bind_ref = {"pos": [pt.x, pt.y], "anchors": anchors}
        else:
            pt.bind_ref = None

    def _ensure_helper_bindings(self):
        for pid, pt in list(self.points.items()):
            if not pt.is_helper:
                continue
            if pt.bind_edge_id is not None:
                if pt.bind_edge_id in self.edges and not self.edges[pt.bind_edge_id].construction:
                    continue
                pt.bind_edge_id = None
                pt.bind_u = None
            if pt.bind_ref is None:
                self.rebind_helper_point(pid)

    def _remap_helper_bindings_on_split(self, old_eid: int, u_split: float, left_eid: int, right_eid: int):
        for pt in self.points.values():
            if pt.is_helper and pt.bind_edge_id == old_eid and pt.bind_u is not None:
                u0 = pt.bind_u
                if u0 <= u_split:
                    pt.bind_edge_id = left_eid
                    pt.bind_u = max(0.0, min(1.0, u0 / max(1e-9, u_split)))
                else:
                    pt.bind_edge_id = right_eid
                    pt.bind_u = max(0.0, min(1.0, (u0 - u_split) / max(1e-9, 1.0 - u_split)))

    def update_helper_points(self, exclude_pids: Optional[set] = None):
        excl = exclude_pids or set()
        for pid, pt in list(self.points.items()):
            if not pt.is_helper or pt.fixed or pid in excl:
                continue
            if pt.bind_edge_id is not None and pt.bind_u is not None:
                e = self.edges.get(pt.bind_edge_id)
                if e is not None and e.start_id in self.points and e.end_id in self.points:
                    be = self._edge_to_boundary(e)
                    pt.x, pt.y = be.eval_u(pt.bind_u)
                    continue
                pt.bind_edge_id = None
                pt.bind_u = None

            if pt.bind_ref:
                hx0, hy0 = pt.bind_ref.get("pos", [pt.x, pt.y])
                anchors = pt.bind_ref.get("anchors", [])
                nx = ny = ws = 0.0
                snapped = False
                for apid, ax0, ay0 in anchors:
                    ap = self.points.get(apid)
                    if ap is None:
                        continue
                    d2 = (hx0 - ax0) ** 2 + (hy0 - ay0) ** 2
                    if d2 < 1e-18:
                        pt.x, pt.y = ap.x, ap.y
                        snapped = True
                        break
                    w = 1.0 / d2
                    nx += w * (ap.x - ax0)
                    ny += w * (ap.y - ay0)
                    ws += w
                if not snapped and ws > 1e-18:
                    pt.x = hx0 + nx / ws
                    pt.y = hy0 + ny / ws

    def reset_helpers(self):
        """Removes all helper points and construction/helper edges while preserving the real sketch."""
        helper_pids = {pid for pid, p in self.points.items() if p.is_helper}
        for eid, e in list(self.edges.items()):
            if e.construction or e.start_id in helper_pids or e.end_id in helper_pids:
                self.edges.pop(eid, None)
        for pid in helper_pids:
            self.points.pop(pid, None)
        self._cleanup_orphans()

    def set_point_location(self, pid: int, x: float, y: float):
        pt = self.points.get(pid)
        if pt is None:
            return
        pt.x = float(x)
        pt.y = float(y)
        if pt.is_helper:
            self.rebind_helper_point(pid)
            return
        if self.constraints:
            was_fixed = pt.fixed
            pt.fixed = True
            self.solve()
            pt.fixed = was_fixed
        else:
            self.update_helper_points(exclude_pids={pid})

    def scale_geometry(self, factor: float, origin: Tuple[float, float] = (0.0, 0.0)):
        if factor <= 0.0 or abs(factor - 1.0) < 1e-15:
            return
        ox, oy = origin
        for pt in self.points.values():
            pt.x = ox + (pt.x - ox) * factor
            pt.y = oy + (pt.y - oy) * factor
            if pt.bind_ref:
                px0, py0 = pt.bind_ref["pos"]
                pt.bind_ref["pos"] = [ox + (px0 - ox) * factor, oy + (py0 - oy) * factor]
                pt.bind_ref["anchors"] = [
                    [apid, ox + (ax0 - ox) * factor, oy + (ay0 - oy) * factor]
                    for apid, ax0, ay0 in pt.bind_ref.get("anchors", [])
                ]
        for c in self.constraints.values():
            if c.ctype in ("distance", "h_dist", "v_dist", "radius"):
                c.value *= factor
        if self.constraints:
            self.solve()
        else:
            self.update_helper_points()

    def snap_point_to_real_edge(
        self, pt: Tuple[float, float], max_dist: float = 12.0
    ) -> Optional[Tuple[float, float]]:
        """Projects `pt` onto the closest non-construction edge without splitting it."""
        best_pt: Optional[Tuple[float, float]] = None
        best_d = max_dist

        for edge in self.edges.values():
            if edge.construction:
                continue
            pts = self.edge_samples(edge, steps=(28 if isinstance(edge, ArcEdge) else 32))
            for k in range(len(pts) - 1):
                ax, ay = pts[k]
                bx, by = pts[k + 1]
                vx, vy = bx - ax, by - ay
                l2 = vx * vx + vy * vy
                t = max(0.0, min(1.0, ((pt[0] - ax) * vx + (pt[1] - ay) * vy) / l2)) if l2 > 1e-9 else 0.0
                px, py = ax + t * vx, ay + t * vy
                d = math.hypot(pt[0] - px, pt[1] - py)
                if d < best_d:
                    best_d = d
                    best_pt = (px, py)

        return best_pt

    def split_edge_at_u(self, eid: int, u: float) -> Optional[int]:
        """Splits an existing Line, Arc, or BSpline edge at u in (0, 1) and returns new vertex ID."""
        edge = self.edges.get(eid)
        if edge is None:
            return None
        u = max(0.002, min(0.998, float(u)))
        p1 = self.points[edge.start_id].to_tuple()
        p2 = self.points[edge.end_id].to_tuple()
        constr = edge.construction

        if isinstance(edge, LineEdge):
            sp = (p1[0] + u * (p2[0] - p1[0]), p1[1] + u * (p2[1] - p1[1]))
            sp_id = self.add_point(sp[0], sp[1])
            self.edges.pop(eid, None)
            eid_l = self.add_line(edge.start_id, sp_id, construction=constr)
            eid_r = self.add_line(sp_id, edge.end_id, construction=constr)
            self._remap_helper_bindings_on_split(eid, u, eid_l, eid_r)
            return sp_id

        if isinstance(edge, ArcEdge):
            pv = self.points[edge.via_id].to_tuple()
            vl, sp, vr = split_arc_at(p1, pv, p2, u)
            sp_id = self.add_point(sp[0], sp[1])
            self.edges.pop(eid, None)
            self.points.pop(edge.via_id, None)
            eid_l = self.add_arc(edge.start_id, vl, sp_id, construction=constr)
            eid_r = self.add_arc(sp_id, vr, edge.end_id, construction=constr)
            self._remap_helper_bindings_on_split(eid, u, eid_l, eid_r)
            self._cleanup_orphans()
            return sp_id

        if isinstance(edge, BSplineEdge):
            ctrl = [p1] + [self.points[cid].to_tuple() for cid in edge.ctrl_ids] + [p2]
            l_pts, l_w, l_k, r_pts, r_w, r_k, sp = split_bspline_at(
                ctrl, edge.degree, u, edge.weights, edge.knots
            )
            sp_id = self.add_point(sp[0], sp[1])
            self.edges.pop(eid, None)
            for cid in edge.ctrl_ids:
                self.points.pop(cid, None)
            eid_l = self.add_bspline(
                edge.start_id, l_pts[1:-1], sp_id,
                degree=edge.degree, weights=l_w, knots=l_k, construction=constr,
            )
            eid_r = self.add_bspline(
                sp_id, r_pts[1:-1], edge.end_id,
                degree=edge.degree, weights=r_w, knots=r_k, construction=constr,
            )
            self._remap_helper_bindings_on_split(eid, u, eid_l, eid_r)
            self._cleanup_orphans()
            return sp_id

        return None

    def split_edge_near_coords(self, pt: Tuple[float, float], max_dist: float = 12.0) -> Optional[int]:
        """Finds the closest edge within max_dist of `pt` and splits it at the closest point."""
        best_eid = None
        best_u = 0.5
        best_d = max_dist

        for eid, edge in self.edges.items():
            if edge.construction:
                continue
            pts = self.edge_samples(edge, steps=(28 if isinstance(edge, ArcEdge) else 32))
            seg_lens = [math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1)]
            total = sum(seg_lens)
            if total < 1e-12:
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
                u = (cum + t * seg_lens[k]) / total
                if d < best_d and 0.005 <= u <= 0.995:
                    best_d = d
                    best_eid = eid
                    best_u = u
                cum += seg_lens[k]

        if best_eid is not None:
            return self.split_edge_at_u(best_eid, best_u)
        return None

    def add_line_with_intersections(self, start_id: int, end_id: int, construction: bool = False) -> List[int]:
        """Adds a line between start_id and end_id, splitting any crossed edges conformally."""
        if start_id == end_id:
            return []
        for eid, e in self.edges.items():
            if not e.construction and (
                (e.start_id == start_id and e.end_id == end_id)
                or (e.start_id == end_id and e.end_id == start_id)
            ):
                return [eid]

        p1 = self.points[start_id].to_tuple()
        p2 = self.points[end_id].to_tuple()
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        if math.hypot(dx, dy) < 1e-12:
            return []

        crossings: List[Tuple[float, int, float]] = []
        for eid, edge in list(self.edges.items()):
            if edge.construction:
                continue
            if edge.start_id in (start_id, end_id) or edge.end_id in (start_id, end_id):
                continue
            pts = self.edge_samples(edge, steps=(28 if isinstance(edge, ArcEdge) else 32))
            seg_lens = [math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1)]
            total = sum(seg_lens)
            if total < 1e-12:
                continue
            cum = 0.0
            for k in range(len(pts) - 1):
                ax, ay = pts[k]
                bx, by = pts[k + 1]
                ex, ey = bx - ax, by - ay
                denom = dx * ey - dy * ex
                if abs(denom) > 1e-15:
                    rx, ry = ax - p1[0], ay - p1[1]
                    t_new = (rx * ey - ry * ex) / denom
                    u_seg = (rx * dy - ry * dx) / denom
                    if 0.005 <= t_new <= 0.995 and -1e-4 <= u_seg <= 1.0 + 1e-4:
                        u_edge = (cum + max(0.0, min(1.0, u_seg)) * seg_lens[k]) / total
                        if 0.002 <= u_edge <= 0.998:
                            crossings.append((t_new, eid, u_edge))
                cum += seg_lens[k]

        crossings.sort(key=lambda item: item[0])
        chain_pids = [start_id]
        last_t = 0.0
        for t_new, eid, u_edge in crossings:
            if t_new - last_t < 0.02 or eid not in self.edges:
                continue
            mid_pid = self.split_edge_at_u(eid, u_edge)
            if mid_pid is not None and mid_pid not in chain_pids and mid_pid != end_id:
                chain_pids.append(mid_pid)
                last_t = t_new
        chain_pids.append(end_id)

        out_eids = []
        for k in range(len(chain_pids) - 1):
            out_eids.append(self.add_line(chain_pids[k], chain_pids[k + 1], construction=construction))
        return out_eids

    def free_helper_points(self) -> List[Tuple[float, float]]:
        """Returns (x, y) of helper/free points not attached to any non-construction edge."""
        used_real = set()
        for e in self.edges.values():
            if not e.construction:
                used_real.add(e.start_id)
                used_real.add(e.end_id)
        return [
            p.to_tuple()
            for pid, p in self.points.items()
            if not p.is_ctrl and (p.is_helper or pid not in used_real)
        ]

    def helper_lines_coords(self) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Returns (p_start, p_end) for all construction/helper lines used for block cuts."""
        lines: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for e in self.edges.values():
            if e.construction and e.start_id in self.points and e.end_id in self.points:
                lines.append((self.points[e.start_id].to_tuple(), self.points[e.end_id].to_tuple()))
        return lines

    def merge_points(self, pid1: int, pid2: int) -> Optional[int]:
        """Merges two vertices into one shared vertex, rewiring edges and constraints."""
        if pid1 not in self.points or pid2 not in self.points:
            return None
        if pid1 == pid2:
            return pid1

        p1, p2 = self.points[pid1], self.points[pid2]
        keep_id, drop_id = pid1, pid2
        if p2.fixed and not p1.fixed:
            keep_id, drop_id = pid2, pid1
        elif p1.is_helper and not p2.is_helper and not p1.fixed:
            keep_id, drop_id = pid2, pid1

        pk, pd = self.points[keep_id], self.points[drop_id]
        if not pk.fixed:
            if pd.fixed:
                pk.x, pk.y, pk.fixed = pd.x, pd.y, True
            elif math.hypot(pk.x - pd.x, pk.y - pd.y) > 1e-12:
                pk.x = 0.5 * (pk.x + pd.x)
                pk.y = 0.5 * (pk.y + pd.y)

        for eid, e in list(self.edges.items()):
            if e.start_id == drop_id:
                e.start_id = keep_id
            if e.end_id == drop_id:
                e.end_id = keep_id
            if isinstance(e, ArcEdge) and e.via_id == drop_id:
                e.via_id = keep_id
            elif isinstance(e, BSplineEdge):
                e.ctrl_ids = [keep_id if cid == drop_id else cid for cid in e.ctrl_ids]
            if e.start_id == e.end_id:
                self.edges.pop(eid, None)

        # Deduplicate coincident edges that share endpoints and midpoint
        diag = self._model_diag()
        mid_tol = max(1e-8, 1e-3 * diag)
        by_pair: Dict[Tuple[int, int], List[int]] = {}
        for eid, e in self.edges.items():
            key = (min(e.start_id, e.end_id), max(e.start_id, e.end_id))
            by_pair.setdefault(key, []).append(eid)

        for key, eids in by_pair.items():
            if len(eids) <= 1:
                continue

            def _edge_rank(eid_val: int) -> Tuple[int, int, int]:
                ed = self.edges[eid_val]
                is_real = 0 if not ed.construction else 1
                is_curved = 0 if not isinstance(ed, LineEdge) else 1
                return (is_real, is_curved, eid_val)

            eids.sort(key=_edge_rank)
            kept_mids: List[Tuple[int, Tuple[float, float], bool]] = []
            for eid_val in eids:
                ed = self.edges[eid_val]
                is_line = isinstance(ed, LineEdge)
                mp = self._edge_to_boundary(ed).eval_u(0.5)
                dup_of = None
                for k_eid, k_mp, k_line in kept_mids:
                    if (is_line and k_line) or math.hypot(mp[0] - k_mp[0], mp[1] - k_mp[1]) <= mid_tol:
                        dup_of = k_eid
                        break
                if dup_of is not None:
                    self.edges.pop(eid_val, None)
                    for hp in self.points.values():
                        if hp.is_helper and hp.bind_edge_id == eid_val:
                            hp.bind_edge_id = dup_of
                else:
                    kept_mids.append((eid_val, mp, is_line))

        # Rewire constraints and prune degenerate / duplicate constraints
        seen_cons = set()
        for cid, c in list(self.constraints.items()):
            c.points = [keep_id if p == drop_id else p for p in c.points]
            pts = c.points
            if c.ctype == "fix":
                sig = ("fix", pts[0]) if pts else None
            elif c.ctype in ("horizontal", "vertical", "distance", "h_dist", "v_dist"):
                if len(pts) < 2 or pts[0] == pts[1]:
                    sig = None
                elif c.ctype in ("horizontal", "vertical", "distance"):
                    sig = (c.ctype, min(pts[0], pts[1]), max(pts[0], pts[1]), round(c.value, 6))
                else:
                    sig = (c.ctype, pts[0], pts[1], round(c.value, 6))
            elif c.ctype in ("angle", "tangent", "radius"):
                if len(pts) < 3 or len(set(pts[:3])) < 3:
                    sig = None
                else:
                    sig = (c.ctype, tuple(pts[:3]), round(c.value, 6))
            elif c.ctype == "equal":
                if len(pts) < 4 or pts[0] == pts[1] or pts[2] == pts[3]:
                    sig = None
                else:
                    s1 = (min(pts[0], pts[1]), max(pts[0], pts[1]))
                    s2 = (min(pts[2], pts[3]), max(pts[2], pts[3]))
                    if s1 == s2:
                        sig = None
                    else:
                        sig = ("equal", min(s1, s2), max(s1, s2))
            else:
                sig = (c.ctype, tuple(pts), round(c.value, 6))

            if sig is None or sig in seen_cons:
                self.constraints.pop(cid, None)
            else:
                seen_cons.add(sig)

        for hp in self.points.values():
            if hp.is_helper and hp.bind_ref:
                new_anc = []
                seen_anc = set()
                for apid, ax0, ay0 in hp.bind_ref.get("anchors", []):
                    npid = keep_id if apid == drop_id else apid
                    if npid not in seen_anc:
                        seen_anc.add(npid)
                        new_anc.append([npid, ax0, ay0])
                hp.bind_ref["anchors"] = new_anc

        self.points.pop(drop_id, None)
        self._cleanup_orphans()
        if keep_id in self.points and self.points[keep_id].is_helper:
            self.rebind_helper_point(keep_id)
        return keep_id

    def merge_edges(self, eid1: int, eid2: int) -> Optional[int]:
        """Makes two edges coincident and merges them into one shared conformal edge."""
        if eid1 == eid2 or eid1 not in self.edges or eid2 not in self.edges:
            return None
        e1, e2 = self.edges[eid1], self.edges[eid2]
        s1, t1 = e1.start_id, e1.end_id
        s2, t2 = e2.start_id, e2.end_id

        shared = {s1, t1} & {s2, t2}
        if len(shared) == 2:
            k1, k2 = min(s1, t1), max(s1, t1)
        elif len(shared) == 1:
            sh = next(iter(shared))
            o1 = t1 if s1 == sh else s1
            o2 = t2 if s2 == sh else s2
            k_other = self.merge_points(o1, o2)
            k1, k2 = (sh, k_other) if k_other is not None else (s1, t1)
        else:
            p1s, p1t = self.points[s1].to_tuple(), self.points[t1].to_tuple()
            p2s, p2t = self.points[s2].to_tuple(), self.points[t2].to_tuple()
            d_same = math.hypot(p1s[0] - p2s[0], p1s[1] - p2s[1]) + math.hypot(p1t[0] - p2t[0], p1t[1] - p2t[1])
            d_flip = math.hypot(p1s[0] - p2t[0], p1s[1] - p2t[1]) + math.hypot(p1t[0] - p2s[0], p1t[1] - p2s[1])
            if d_same <= d_flip:
                k1 = self.merge_points(s1, s2)
                k2 = self.merge_points(t1, t2)
            else:
                k1 = self.merge_points(s1, t2)
                k2 = self.merge_points(t1, s2)

        if k1 is None or k2 is None:
            return None
        target_pair = {k1, k2}
        for eid, e in self.edges.items():
            if {e.start_id, e.end_id} == target_pair:
                return eid
        return None

    def merge_point_into_edge(self, pid: int, eid: int) -> Optional[int]:
        """Merges vertex `pid` onto edge `eid` (snapping to endpoint or splitting conformally)."""
        if pid not in self.points or eid not in self.edges:
            return None
        edge = self.edges[eid]
        if pid in (edge.start_id, edge.end_id):
            return pid

        pt = self.points[pid].to_tuple()
        pts = self.edge_samples(edge, steps=40)
        seg_lens = [math.hypot(pts[k + 1][0] - pts[k][0], pts[k + 1][1] - pts[k][1]) for k in range(len(pts) - 1)]
        total = sum(seg_lens)
        if total < 1e-12:
            return None

        best_u = 0.5
        best_d = float("inf")
        best_proj = pt
        cum = 0.0
        for k in range(len(pts) - 1):
            ax, ay = pts[k]
            bx, by = pts[k + 1]
            vx, vy = bx - ax, by - ay
            l2 = vx * vx + vy * vy
            t = max(0.0, min(1.0, ((pt[0] - ax) * vx + (pt[1] - ay) * vy) / l2)) if l2 > 1e-9 else 0.0
            px, py = ax + t * vx, ay + t * vy
            d = math.hypot(pt[0] - px, pt[1] - py)
            if d < best_d:
                best_d = d
                best_u = (cum + t * seg_lens[k]) / total
                best_proj = (px, py)
            cum += seg_lens[k]

        if best_u <= 0.03:
            return self.merge_points(edge.start_id, pid)
        if best_u >= 0.97:
            return self.merge_points(edge.end_id, pid)

        if not self.points[pid].fixed:
            self.points[pid].x, self.points[pid].y = best_proj
        sp_id = self.split_edge_at_u(eid, best_u)
        if sp_id is None:
            return None
        return self.merge_points(pid, sp_id)

    def _cleanup_orphans(self):
        for eid, e in list(self.edges.items()):
            if e.start_id not in self.points or e.end_id not in self.points:
                self.edges.pop(eid, None)
            elif isinstance(e, ArcEdge) and e.via_id not in self.points:
                self.edges.pop(eid, None)

        used_pts = set()
        for e in self.edges.values():
            used_pts.add(e.start_id)
            used_pts.add(e.end_id)
            if isinstance(e, ArcEdge):
                used_pts.add(e.via_id)
            elif isinstance(e, BSplineEdge):
                e.ctrl_ids = [cid for cid in e.ctrl_ids if cid in self.points]
                used_pts.update(e.ctrl_ids)

        to_del = [pid for pid, p in self.points.items() if p.is_ctrl and pid not in used_pts]
        for pid in to_del:
            self.points.pop(pid, None)

        bad_c = [
            cid for cid, c in self.constraints.items()
            if any(pid not in self.points for pid in c.points)
        ]
        for cid in bad_c:
            self.constraints.pop(cid, None)

    def solve(self, drag_pin: Optional[Tuple[int, float, float]] = None) -> Tuple[bool, float, int]:
        self._ensure_helper_bindings()
        res = solve_constraints(self.points, list(self.constraints.values()), drag_pin=drag_pin)
        constrained_helpers = {
            pid
            for c in self.constraints.values()
            for pid in c.points
            if pid in self.points and self.points[pid].is_helper
        }
        if drag_pin is not None and drag_pin[0] in self.points and self.points[drag_pin[0]].is_helper:
            constrained_helpers.add(drag_pin[0])
        self.update_helper_points(exclude_pids=constrained_helpers)
        return res

    def edge_samples(self, edge: Any, steps: int = 28) -> List[Tuple[float, float]]:
        if edge.start_id not in self.points or edge.end_id not in self.points:
            return []
        p1 = self.points[edge.start_id].to_tuple()
        p2 = self.points[edge.end_id].to_tuple()
        if isinstance(edge, LineEdge):
            return [p1, p2]
        if isinstance(edge, ArcEdge):
            if edge.via_id not in self.points:
                return [p1, p2]
            pv = self.points[edge.via_id].to_tuple()
            return sample_arc(p1, pv, p2, steps=steps)
        if isinstance(edge, BSplineEdge):
            full = [p1] + [self.points[cid].to_tuple() for cid in edge.ctrl_ids if cid in self.points] + [p2]
            return sample_bspline(full, edge.degree, edge.weights, edge.knots, steps=steps)
        return [p1, p2]

    def edge_length(self, edge: Any) -> float:
        pts = self.edge_samples(edge, steps=32)
        return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))

    def _edge_to_boundary(self, e: Any):
        from mesher.geometry import BoundaryEdge

        p1 = self.points[e.start_id].to_tuple()
        p2 = self.points[e.end_id].to_tuple()
        if isinstance(e, LineEdge):
            return BoundaryEdge(p_start=p1, p_end=p2, kind="line", samples=[p1, p2], source_id=e.id)
        if isinstance(e, ArcEdge):
            pv = self.points[e.via_id].to_tuple()
            return BoundaryEdge(
                p_start=p1, p_end=p2, kind="arc",
                samples=sample_arc(p1, pv, p2, steps=28),
                curve_data={"via_pt": pv}, source_id=e.id,
            )
        if isinstance(e, BSplineEdge):
            ctrl = [p1] + [self.points[cid].to_tuple() for cid in e.ctrl_ids] + [p2]
            return BoundaryEdge(
                p_start=p1, p_end=p2, kind="bspline",
                samples=sample_bspline(ctrl, e.degree, e.weights, e.knots, steps=32),
                curve_data={
                    "ctrl_pts": ctrl, "degree": e.degree,
                    "weights": list(e.weights) if e.weights else None,
                    "knots": list(e.knots) if e.knots else None,
                },
                source_id=e.id,
            )
        return BoundaryEdge(p_start=p1, p_end=p2, kind="line", samples=[p1, p2], source_id=e.id)

    def extract_planar_regions(self) -> List[Tuple[List[Any], List[List[Any]]]]:
        """
        Planar half-edge region extractor supporting 1-edge/2-edge closed loops
        and nested internal cavities (holes).
        Returns list of (outer_ccw_edges, [hole_cw_edges, ...]).
        """
        from mesher.geometry import dist as _dist, on_segment, point_in_poly, signed_area

        real_edges = {
            eid: e
            for eid, e in self.edges.items()
            if not e.construction and e.start_id in self.points and e.end_id in self.points
        }
        if not real_edges:
            return []

        active = dict(real_edges)
        changed = True
        while changed:
            changed = False
            deg: Dict[int, int] = {}
            for e in active.values():
                deg[e.start_id] = deg.get(e.start_id, 0) + 1
                deg[e.end_id] = deg.get(e.end_id, 0) + 1
            for eid, e in list(active.items()):
                if deg.get(e.start_id, 0) < 2 or deg.get(e.end_id, 0) < 2:
                    active.pop(eid)
                    changed = True

        if not active:
            return []

        dir_out: Dict[Tuple[int, int], Tuple[float, float]] = {}
        secant_out: Dict[Tuple[int, int], Tuple[float, float]] = {}
        out_he: Dict[int, List[Tuple[int, int]]] = {}
        for eid, e in active.items():
            p1 = self.points[e.start_id].to_tuple()
            p2 = self.points[e.end_id].to_tuple()
            if isinstance(e, ArcEdge):
                t_s, t_e = arc_tangents(p1, self.points[e.via_id].to_tuple(), p2)
            elif isinstance(e, BSplineEdge):
                ctrl = [p1] + [self.points[cid].to_tuple() for cid in e.ctrl_ids] + [p2]
                t_s, t_e = bspline_tangents(ctrl, e.degree, e.weights, e.knots)
            else:
                dx, dy = p2[0] - p1[0], p2[1] - p1[1]
                m = math.hypot(dx, dy) or 1.0
                t_s = t_e = (dx / m, dy / m)

            pts = self.edge_samples(e, steps=16)
            s_fwd = pts[min(1, len(pts) - 1)]
            dx_f, dy_f = s_fwd[0] - p1[0], s_fwd[1] - p1[1]
            mf = math.hypot(dx_f, dy_f) or 1.0
            s_bwd = pts[max(0, len(pts) - 2)]
            dx_b, dy_b = s_bwd[0] - p2[0], s_bwd[1] - p2[1]
            mb = math.hypot(dx_b, dy_b) or 1.0

            dir_out[(eid, 1)] = t_s
            dir_out[(eid, -1)] = (-t_e[0], -t_e[1])
            secant_out[(eid, 1)] = (dx_f / mf, dy_f / mf)
            secant_out[(eid, -1)] = (dx_b / mb, dy_b / mb)
            out_he.setdefault(e.start_id, []).append((eid, 1))
            out_he.setdefault(e.end_id, []).append((eid, -1))

        def he_end(h):
            e = active[h[0]]
            return e.end_id if h[1] > 0 else e.start_id

        def next_he(h):
            v = he_end(h)
            rev_h = (h[0], -h[1])
            dr = dir_out[rev_h]
            sr = secant_out[rev_h]
            cands = [c for c in out_he.get(v, []) if c != rev_h]
            if not cands:
                return rev_h

            def _cw_angle(dc, ref):
                cross = dc[0] * ref[1] - dc[1] * ref[0]
                dot = dc[0] * ref[0] + dc[1] * ref[1]
                ang = math.atan2(cross, dot)
                if ang < 0.0:
                    ang += 2.0 * math.pi
                return ang

            best = None
            best_key = None
            for c in cands:
                ang1 = _cw_angle(dir_out[c], dr)
                ang2 = _cw_angle(secant_out[c], sr)
                key = (round(ang1, 3), ang2)
                if best_key is None or key < best_key:
                    best = c
                    best_key = key
            return best

        visited = set()
        raw_cycles: List[Tuple[List[Any], List[Tuple[float, float]], float]] = []

        # 1) Handle isolated 1-edge closed self-loops (e.g. closed B-spline airfoil)
        for eid, e in active.items():
            if e.start_id == e.end_id and len(out_he.get(e.start_id, [])) == 2:
                visited.add((eid, 1))
                visited.add((eid, -1))
                be = self._edge_to_boundary(e)
                dense = list(be.samples[:-1])
                ar = signed_area(dense)
                if ar < 0.0:
                    be = be.reversed()
                    dense = list(be.samples[:-1])
                    ar = -ar
                if len(dense) >= 3:
                    xs_d = [p[0] for p in dense]
                    ys_d = [p[1] for p in dense]
                    fdiag = max(1e-12, math.hypot(max(xs_d) - min(xs_d), max(ys_d) - min(ys_d)))
                    if ar > 1e-8 * fdiag * fdiag:
                        raw_cycles.append(([be], dense, ar))

        # 2) Half-edge walk for multi-edge cycles (2+ edges)
        hes = [(eid, 1) for eid in active] + [(eid, -1) for eid in active]
        max_steps = len(active) * 2 + 4

        for h0 in hes:
            if h0 in visited:
                continue
            loop = []
            h = h0
            steps = 0
            while h is not None and h not in visited and steps < max_steps:
                visited.add(h)
                loop.append(h)
                h = next_he(h)
                steps += 1
            if h != h0 or len(loop) < 2:
                continue
            if any((eid, -s) in loop for (eid, s) in loop):
                continue

            b_edges = []
            dense = []
            for eid, s in loop:
                be = self._edge_to_boundary(active[eid])
                if s < 0:
                    be = be.reversed()
                b_edges.append(be)
                dense.extend(be.samples[:-1])
            if len(dense) < 3:
                continue
            area = signed_area(dense)
            xs_d = [p[0] for p in dense]
            ys_d = [p[1] for p in dense]
            fdiag = max(1e-12, math.hypot(max(xs_d) - min(xs_d), max(ys_d) - min(ys_d)))
            if area > 1e-8 * fdiag * fdiag:
                raw_cycles.append((b_edges, dense, area))

        if not raw_cycles:
            return []

        def _cycle_inside_cycle(dense_in: List[Tuple[float, float]], dense_out: List[Tuple[float, float]]) -> bool:
            m_out = len(dense_out)
            xs_o = [p[0] for p in dense_out]
            ys_o = [p[1] for p in dense_out]
            tol_b = max(1e-12, 1e-4 * math.hypot(max(xs_o) - min(xs_o), max(ys_o) - min(ys_o)))
            step_s = max(1, len(dense_in) // 8)
            for idx_p in range(0, len(dense_in), step_s):
                pt = dense_in[idx_p]
                on_b = False
                for k in range(m_out):
                    if _dist(pt, dense_out[k]) <= tol_b or on_segment(dense_out[k], dense_out[(k + 1) % m_out], pt, tol=tol_b):
                        on_b = True
                        break
                if not on_b:
                    return point_in_poly(pt, dense_out)
            return False

        n_cyc = len(raw_cycles)
        parents: List[Optional[int]] = [None] * n_cyc
        depths: List[int] = [0] * n_cyc

        for i in range(n_cyc):
            _be_i, dense_i, area_i = raw_cycles[i]
            containers = []
            for j in range(n_cyc):
                if i == j or raw_cycles[j][2] <= area_i:
                    continue
                if _cycle_inside_cycle(dense_i, raw_cycles[j][1]):
                    containers.append(j)
            depths[i] = len(containers)
            if containers:
                parents[i] = min(containers, key=lambda j: raw_cycles[j][2])

        children: Dict[int, List[int]] = {}
        for i, p_idx in enumerate(parents):
            if p_idx is not None:
                children.setdefault(p_idx, []).append(i)

        regions: List[Tuple[List[Any], List[List[Any]]]] = []
        for i in range(n_cyc):
            if depths[i] % 2 == 0:
                outer_edges = raw_cycles[i][0]
                if len(outer_edges) < 3 and not children.get(i):
                    continue
                holes_cw: List[List[Any]] = []
                for h_idx in children.get(i, []):
                    h_ccw = raw_cycles[h_idx][0]
                    holes_cw.append([e.reversed() for e in reversed(h_ccw)])
                regions.append((outer_edges, holes_cw))

        return regions

    def extract_planar_faces(self) -> List[List[Any]]:
        """
        Planar half-edge face extractor over real (non-construction) sketch edges.
        Returns list of CCW outer face boundary edge lists.
        """
        return [outer for outer, _holes in self.extract_planar_regions()]

    def to_dict(self) -> Dict[str, Any]:
        pts_out = [
            {
                "id": p.id,
                "x": p.x,
                "y": p.y,
                "fixed": p.fixed,
                "is_ctrl": p.is_ctrl,
                "is_helper": p.is_helper,
                "bind_edge_id": p.bind_edge_id,
                "bind_u": p.bind_u,
                "bind_ref": p.bind_ref,
            }
            for p in self.points.values()
        ]
        edges_out = []
        for e in self.edges.values():
            d: Dict[str, Any] = {
                "id": e.id,
                "kind": e.kind,
                "start_id": e.start_id,
                "end_id": e.end_id,
                "construction": e.construction,
            }
            if isinstance(e, ArcEdge):
                d["via_id"] = e.via_id
            elif isinstance(e, BSplineEdge):
                d["ctrl_ids"] = list(e.ctrl_ids)
                d["degree"] = e.degree
                d["weights"] = e.weights
                d["knots"] = e.knots
            edges_out.append(d)

        cons_out = [
            {
                "id": c.id,
                "ctype": c.ctype,
                "points": list(c.points),
                "value": c.value,
                "label_offset": list(c.label_offset),
            }
            for c in self.constraints.values()
        ]
        return {
            "next_pt_id": self._next_pt_id,
            "next_edge_id": self._next_edge_id,
            "next_con_id": self._next_con_id,
            "points": pts_out,
            "edges": edges_out,
            "constraints": cons_out,
        }

    def from_dict(self, data: Dict[str, Any]):
        self.clear()
        self._next_pt_id = data.get("next_pt_id", 1)
        self._next_edge_id = data.get("next_edge_id", 1)
        self._next_con_id = data.get("next_con_id", 1)

        for pd in data.get("points", []):
            p = SketchPoint(
                id=pd["id"],
                x=float(pd["x"]),
                y=float(pd["y"]),
                fixed=bool(pd.get("fixed", False)),
                is_ctrl=bool(pd.get("is_ctrl", False)),
                is_helper=bool(pd.get("is_helper", False)),
                bind_edge_id=pd.get("bind_edge_id"),
                bind_u=pd.get("bind_u"),
                bind_ref=pd.get("bind_ref"),
            )
            self.points[p.id] = p

        for ed in data.get("edges", []):
            kind = ed.get("kind", "line")
            if kind == "line":
                e = LineEdge(
                    id=ed["id"],
                    start_id=ed["start_id"],
                    end_id=ed["end_id"],
                    construction=bool(ed.get("construction", False)),
                )
            elif kind == "arc":
                e = ArcEdge(
                    id=ed["id"],
                    start_id=ed["start_id"],
                    end_id=ed["end_id"],
                    via_id=ed["via_id"],
                    construction=bool(ed.get("construction", False)),
                )
            elif kind == "bspline":
                e = BSplineEdge(
                    id=ed["id"],
                    start_id=ed["start_id"],
                    end_id=ed["end_id"],
                    ctrl_ids=list(ed.get("ctrl_ids", [])),
                    degree=int(ed.get("degree", 3)),
                    weights=ed.get("weights"),
                    knots=ed.get("knots"),
                    construction=bool(ed.get("construction", False)),
                )
            else:
                continue
            self.edges[e.id] = e

        for cd in data.get("constraints", []):
            c = Constraint(
                id=cd["id"],
                ctype=cd["ctype"],
                points=list(cd.get("points", [])),
                value=float(cd.get("value", 0.0)),
                label_offset=tuple(cd.get("label_offset", (0.0, 14.0))),
            )
            self.constraints[c.id] = c
        self._ensure_helper_bindings()
