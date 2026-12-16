import json
import math
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from mesher.block_solver import _edge_undirected_key, morph_blocks_to_sketch, solve_blocks
from mesher.fluent_exporter import export_direct_fluent_msh
from mesher.geometry import (
    BoundaryEdge,
    QuadBlock,
    dist,
    flatten_edges_with_corner_map,
    point_in_poly,
    segments_properly_intersect,
)
from mesher.gmsh_exporter import build_geo, clean_name, open_in_gmsh_gui
from mesher.transfinite import (
    MeshTopology,
    edge_cell_stats,
    solve_all,
    solve_n_from_h1_growth,
    solve_ratio_from_h1_n,
)
from sketcher.entities import ArcEdge, BSplineEdge, LineEdge, chord_length_knots
from sketcher.model import Sketch

UNIT_TO_METERS = {
    "um": 1e-6,
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
    "in": 0.0254,
    "ft": 0.3048,
}


def _pt_to_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-15:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _be_to_dict(be: BoundaryEdge) -> dict:
    return {
        "p_start": [be.p_start[0], be.p_start[1]],
        "p_end": [be.p_end[0], be.p_end[1]],
        "kind": be.kind,
        "samples": [[p[0], p[1]] for p in be.samples],
        "curve_data": be.curve_data,
        "source_id": be.source_id,
        "is_internal_cut": bool(be.is_internal_cut),
    }


def _be_from_dict(d: dict) -> BoundaryEdge:
    cd = d.get("curve_data")
    if cd is not None:
        cd = dict(cd)
        if "via_pt" in cd and cd["via_pt"] is not None:
            cd["via_pt"] = (float(cd["via_pt"][0]), float(cd["via_pt"][1]))
        if "ctrl_pts" in cd and cd["ctrl_pts"] is not None:
            cd["ctrl_pts"] = [(float(p[0]), float(p[1])) for p in cd["ctrl_pts"]]
    return BoundaryEdge(
        p_start=(float(d["p_start"][0]), float(d["p_start"][1])),
        p_end=(float(d["p_end"][0]), float(d["p_end"][1])),
        kind=str(d.get("kind", "line")),
        samples=[(float(p[0]), float(p[1])) for p in d.get("samples", [])],
        curve_data=cd,
        source_id=d.get("source_id"),
        is_internal_cut=bool(d.get("is_internal_cut", False)),
    )


def _shift_pt(pt: Tuple[float, float], dx: float, dy: float) -> Tuple[float, float]:
    return (pt[0] + dx, pt[1] + dy)


def _shift_boundary_edge(
    be: BoundaryEdge,
    dx: float,
    dy: float,
    source_id: Optional[int],
) -> BoundaryEdge:
    cd = None
    if be.kind == "arc" and be.curve_data:
        cd = {"via_pt": _shift_pt(be.curve_data["via_pt"], dx, dy)}
    elif be.kind == "bspline" and be.curve_data:
        cd = {
            "ctrl_pts": [_shift_pt(p, dx, dy) for p in be.curve_data["ctrl_pts"]],
            "degree": be.curve_data.get("degree", 3),
            "weights": list(be.curve_data["weights"]) if be.curve_data.get("weights") is not None else None,
            "knots": list(be.curve_data["knots"]) if be.curve_data.get("knots") is not None else None,
        }
    return BoundaryEdge(
        p_start=_shift_pt(be.p_start, dx, dy),
        p_end=_shift_pt(be.p_end, dx, dy),
        kind=be.kind,
        samples=[_shift_pt(p, dx, dy) for p in be.samples],
        curve_data=cd,
        source_id=source_id,
        is_internal_cut=be.is_internal_cut,
    )


class MeshProject:
    """
    General-purpose parametric Sketcher + Block Mesher + Exporter scripting API.
    All `.json` files saved by MeshProject open directly in the GUI and vice versa.
    """

    def __init__(self, sketch_unit: str = "mm", export_unit: str = "mm"):
        if sketch_unit not in UNIT_TO_METERS:
            raise ValueError(f"Unsupported sketch_unit '{sketch_unit}'")
        if export_unit not in UNIT_TO_METERS:
            raise ValueError(f"Unsupported export_unit '{export_unit}'")
        self.sketch = Sketch()
        self.sketch_unit = sketch_unit
        self.export_unit = export_unit

        self.allow_raycast = True
        self.manual_only = False
        self.block_cut_mode = "Straight Blocks"

        self.blocks: List[QuadBlock] = []
        self.splits: List[Tuple[float, float]] = []
        self.cuts: List[BoundaryEdge] = []
        self._blocks_topo_sig = None
        self._morph_ref = None

        self.mesh_topo: Optional[MeshTopology] = None
        self.mesh_sol: Optional[dict] = None
        self.user_n: Dict[int, int] = {}
        self.user_grad: Dict[int, float] = {}
        self.user_bias_type: Dict[int, str] = {}
        self.orig_edge_mesh_params: Dict[int, Tuple[int, float, str]] = {}
        self.boundary_names: Dict[int, str] = {}
        self.sketch_boundary_names: Dict[int, str] = {}

        self.export_mode = "revolve"
        self.export_length = 90.0
        self.export_layers = 12
        self.export_axis = "Z"
        self.include_caps = True

    # -----------------------------------------------------------------
    # SKETCHING & CONSTRAINTS
    # -----------------------------------------------------------------

    def add_point(self, x: float, y: float, fixed: bool = False, helper: bool = False) -> int:
        return self.sketch.add_point(x, y, fixed=fixed, is_helper=helper)

    def add_helper_point(self, x: float, y: float) -> int:
        return self.sketch.add_point(x, y, is_helper=True)

    def add_helper_on_edge(self, edge_id: int, u: float = 0.5) -> int:
        if edge_id not in self.sketch.edges:
            raise KeyError(f"Unknown sketch edge id {edge_id}")
        be = self.sketch._edge_to_boundary(self.sketch.edges[edge_id])
        px, py = be.eval_u(u)
        pid = self.sketch.add_point(px, py, is_helper=True)
        self.sketch.rebind_helper_point(pid, edge_id=edge_id, u_param=u)
        return pid

    def _resolve_pt_id(self, pt_or_id: Union[int, Tuple[float, float]], helper: bool = False) -> int:
        if isinstance(pt_or_id, int):
            return pt_or_id
        return self.sketch.add_point(float(pt_or_id[0]), float(pt_or_id[1]), is_helper=helper)

    def add_line(
        self,
        p1: Union[int, Tuple[float, float]],
        p2: Union[int, Tuple[float, float]],
        construction: bool = False,
        boundary: Optional[str] = None,
    ) -> int:
        id1 = self._resolve_pt_id(p1, helper=construction)
        id2 = self._resolve_pt_id(p2, helper=construction)
        eid = self.sketch.add_line(id1, id2, construction=construction)
        if boundary and not construction:
            self.sketch_boundary_names[eid] = clean_name(boundary)
        return eid

    def add_helper_line(
        self,
        p1: Union[int, Tuple[float, float]],
        p2: Union[int, Tuple[float, float]],
    ) -> int:
        return self.add_line(p1, p2, construction=True)

    def add_polyline(
        self,
        pts: Sequence[Union[int, Tuple[float, float]]],
        closed: bool = True,
        fix_first: bool = False,
        boundaries: Optional[Sequence[Optional[str]]] = None,
    ) -> Tuple[List[int], List[int]]:
        pids: List[int] = []
        for idx, p in enumerate(pts):
            if isinstance(p, int):
                pids.append(p)
            else:
                pids.append(self.add_point(float(p[0]), float(p[1]), fixed=(fix_first and idx == 0)))
        eids: List[int] = []
        n = len(pids)
        m = n if closed else max(0, n - 1)
        for i in range(m):
            bname = boundaries[i] if boundaries and i < len(boundaries) else None
            eids.append(self.add_line(pids[i], pids[(i + 1) % n], boundary=bname))
        return pids, eids

    def add_arc(
        self,
        p1: Union[int, Tuple[float, float]],
        via_pt: Tuple[float, float],
        p2: Union[int, Tuple[float, float]],
        construction: bool = False,
        boundary: Optional[str] = None,
    ) -> int:
        id1 = self._resolve_pt_id(p1, helper=construction)
        id2 = self._resolve_pt_id(p2, helper=construction)
        eid = self.sketch.add_arc(id1, (float(via_pt[0]), float(via_pt[1])), id2, construction=construction)
        if boundary and not construction:
            self.sketch_boundary_names[eid] = clean_name(boundary)
        return eid

    def add_bspline(
        self,
        p1: Union[int, Tuple[float, float]],
        ctrl_pts: Sequence[Tuple[float, float]],
        p2: Union[int, Tuple[float, float]],
        degree: int = 3,
        chord_knots: bool = False,
        construction: bool = False,
        boundary: Optional[str] = None,
    ) -> int:
        id1 = self._resolve_pt_id(p1, helper=construction)
        id2 = self._resolve_pt_id(p2, helper=construction)
        c_list = [(float(p[0]), float(p[1])) for p in ctrl_pts]
        knots = None
        if chord_knots:
            all_pts = [self.sketch.points[id1].to_tuple()] + c_list + [self.sketch.points[id2].to_tuple()]
            knots = chord_length_knots(all_pts, degree)
        eid = self.sketch.add_bspline(
            id1, c_list, id2, degree=degree, knots=knots, construction=construction
        )
        if boundary and not construction:
            self.sketch_boundary_names[eid] = clean_name(boundary)
        return eid

    def split_edge(self, edge_id: int, u: float = 0.5) -> Optional[int]:
        bname = self.sketch_boundary_names.pop(edge_id, None)
        before_eids = set(self.sketch.edges.keys())
        pid = self.sketch.split_edge_at_u(edge_id, u)
        if bname:
            for new_eid in set(self.sketch.edges.keys()) - before_eids:
                self.sketch_boundary_names[new_eid] = bname
        return pid

    def merge_points(self, pid1: int, pid2: int) -> Optional[int]:
        return self.sketch.merge_points(pid1, pid2)

    def merge_edges(self, eid1: int, eid2: int) -> Optional[int]:
        return self.sketch.merge_edges(eid1, eid2)

    def fix(self, pid: int) -> int:
        return self.sketch.add_constraint("fix", [pid])

    def horizontal(self, p1: int, p2: int) -> int:
        return self.sketch.add_constraint("horizontal", [p1, p2])

    def vertical(self, p1: int, p2: int) -> int:
        return self.sketch.add_constraint("vertical", [p1, p2])

    def distance(self, p1: int, p2: int, value: float) -> int:
        return self.sketch.add_constraint("distance", [p1, p2], value=float(value))

    def h_dist(self, p1: int, p2: int, value: float) -> int:
        return self.sketch.add_constraint("h_dist", [p1, p2], value=float(value))

    def v_dist(self, p1: int, p2: int, value: float) -> int:
        return self.sketch.add_constraint("v_dist", [p1, p2], value=float(value))

    def angle(self, p_prev: int, p_vertex: int, p_next: int, deg: float) -> int:
        return self.sketch.add_constraint("angle", [p_prev, p_vertex, p_next], value=float(deg))

    def radius(self, arc_edge_id: int, value: float) -> int:
        e = self.sketch.edges[arc_edge_id]
        if not isinstance(e, ArcEdge):
            raise TypeError(f"Edge {arc_edge_id} is not an ArcEdge")
        return self.sketch.add_constraint("radius", [e.start_id, e.via_id, e.end_id], value=float(value))

    def tangent(self, p_prev: int, p_vertex: int, p_next: int) -> int:
        return self.sketch.add_constraint("tangent", [p_prev, p_vertex, p_next])

    def equal(self, edge1_id: int, edge2_id: int) -> int:
        e1 = self.sketch.edges[edge1_id]
        e2 = self.sketch.edges[edge2_id]
        return self.sketch.add_constraint("equal", [e1.start_id, e1.end_id, e2.start_id, e2.end_id])

    def set_constraint(self, cid: int, value: float, morph_if_blocked: bool = True) -> Tuple[bool, float, int]:
        if cid not in self.sketch.constraints:
            raise KeyError(f"Unknown constraint id {cid}")
        self.sketch.constraints[cid].value = float(value)
        return self.solve(morph_if_blocked=morph_if_blocked)

    def set_point(self, pid: int, x: float, y: float, morph_if_blocked: bool = True):
        self.sketch.set_point_location(pid, x, y)
        if morph_if_blocked and self.blocks:
            self._morph_or_invalidate()

    def scale(self, factor: float, origin: Tuple[float, float] = (0.0, 0.0)):
        had_blocks = bool(self.blocks)
        self.sketch.scale_geometry(factor, origin=origin)
        if had_blocks:
            self._morph_or_invalidate()

    def solve(self, morph_if_blocked: bool = True) -> Tuple[bool, float, int]:
        res = self.sketch.solve()
        if morph_if_blocked and self.blocks:
            self._morph_or_invalidate()
        return res

    # -----------------------------------------------------------------
    # BLOCKING, MORPHING & RESET
    # -----------------------------------------------------------------

    def _sketch_topo_signature(self):
        return (
            tuple(sorted(pid for pid, p in self.sketch.points.items() if not p.is_helper)),
            tuple(
                (
                    eid,
                    e.kind,
                    e.start_id,
                    e.end_id,
                    e.construction,
                    getattr(e, "via_id", None),
                    tuple(getattr(e, "ctrl_ids", ())),
                    getattr(e, "degree", 0),
                )
                for eid, e in sorted(self.sketch.edges.items())
            ),
        )

    def _capture_morph_ref(self):
        ref_edges = {
            eid: self.sketch._edge_to_boundary(e)
            for eid, e in self.sketch.edges.items()
            if not e.construction and e.start_id in self.sketch.points and e.end_id in self.sketch.points
        }
        ref_pts = {
            pid: p.to_tuple()
            for pid, p in self.sketch.points.items()
            if not p.is_ctrl
        }
        self._blocks_topo_sig = self._sketch_topo_signature()
        self._morph_ref = (ref_edges, ref_pts, list(self.blocks), list(self.splits), list(self.cuts))

    def _morph_or_invalidate(self):
        cur_topo = self._sketch_topo_signature()
        if (
            self._morph_ref is not None
            and self._blocks_topo_sig is not None
            and cur_topo == self._blocks_topo_sig
            and self.blocks
        ):
            ref_edges, ref_pts, ref_blocks, ref_splits, ref_cuts = self._morph_ref
            new_edges = {
                eid: self.sketch._edge_to_boundary(e)
                for eid, e in self.sketch.edges.items()
                if not e.construction and e.start_id in self.sketch.points and e.end_id in self.sketch.points
            }
            new_pts = {
                pid: p.to_tuple()
                for pid, p in self.sketch.points.items()
                if not p.is_ctrl
            }
            mb, msp, mct = morph_blocks_to_sketch(
                ref_edges, ref_pts, ref_blocks, ref_splits, ref_cuts, new_edges, new_pts
            )
            self.blocks = mb
            self.splits = msp
            self.cuts = mct
            self.mesh_topo = MeshTopology(mb)
            self.solve_mesh()
        else:
            self.blocks = []
            self.splits = []
            self.cuts = []
            self._blocks_topo_sig = None
            self._morph_ref = None
            self.mesh_topo = None
            self.mesh_sol = None

    def reset_mesh(self):
        """Clears helper points/lines, blocks, and mesh settings while preserving the real sketch."""
        self.sketch.reset_helpers()
        self.blocks = []
        self.splits = []
        self.cuts = []
        self._blocks_topo_sig = None
        self._morph_ref = None
        self.mesh_topo = None
        self.mesh_sol = None
        self.user_n.clear()
        self.user_grad.clear()
        self.user_bias_type.clear()
        self.orig_edge_mesh_params.clear()
        self.boundary_names.clear()
        self.sketch_boundary_names.clear()

    def _sync_boundaries_from_sketch(self):
        if self.mesh_topo is None or not self.sketch_boundary_names:
            return
        self.sketch_boundary_names = {
            sid: nm for sid, nm in self.sketch_boundary_names.items()
            if sid in self.sketch.edges and nm
        }
        for e_idx in range(len(self.mesh_topo.edges)):
            if not self.mesh_topo.is_outer_edge(e_idx):
                continue
            sid = self.mesh_topo.edge_source[e_idx]
            if sid is not None and sid in self.sketch_boundary_names:
                self.boundary_names[e_idx] = self.sketch_boundary_names[sid]

    def block(
        self,
        curved: Optional[bool] = None,
        raycast: Optional[bool] = None,
        manual_only: Optional[bool] = None,
    ) -> int:
        if curved is not None:
            self.block_cut_mode = "Curved Blocks" if curved else "Straight Blocks"
        if raycast is not None:
            self.allow_raycast = bool(raycast)
        if manual_only is not None:
            self.manual_only = bool(manual_only)

        if self.sketch.constraints:
            self.sketch.solve()

        regions = self.sketch.extract_planar_regions()
        if not regions:
            raise ValueError("No closed planar region found in sketch. Close the boundary loop first.")

        face_edge_counts: Dict[Tuple, int] = {}
        for face_edges, _hole_loops in regions:
            for e in face_edges:
                uk = _edge_undirected_key(e)
                face_edge_counts[uk] = face_edge_counts.get(uk, 0) + 1
        for face_edges, _hole_loops in regions:
            for e in face_edges:
                if face_edge_counts.get(_edge_undirected_key(e), 0) > 1:
                    e.is_internal_cut = True

        use_curved = (self.block_cut_mode == "Curved Blocks")
        free_pts = self.sketch.free_helper_points()
        all_helper_lines = self.sketch.helper_lines_coords()

        def _pt_in_or_on_face(pt, dense_poly, tol):
            if point_in_poly(pt, dense_poly):
                return True
            m = len(dense_poly)
            for k in range(m):
                ax, ay = dense_poly[k]
                bx, by = dense_poly[(k + 1) % m]
                if _pt_to_seg_dist(pt[0], pt[1], ax, ay, bx, by) <= tol:
                    return True
            return False

        blocks: List[QuadBlock] = []
        splits: List[Tuple[float, float]] = []
        cuts: List[BoundaryEdge] = []
        for face_edges, hole_loops in regions:
            dense_f, _ = flatten_edges_with_corner_map(face_edges)
            if dense_f:
                fxs = [p[0] for p in dense_f]
                fys = [p[1] for p in dense_f]
                fdiag = max(1e-12, math.hypot(max(fxs) - min(fxs), max(fys) - min(fys)))
            else:
                fdiag = 100.0
            ftol = max(1e-12, 1e-3 * fdiag)
            face_helpers = [hp for hp in free_pts if _pt_in_or_on_face(hp, dense_f, ftol)]
            face_hlines = [
                (pa, pb)
                for pa, pb in all_helper_lines
                if _pt_in_or_on_face(pa, dense_f, ftol)
                or _pt_in_or_on_face(pb, dense_f, ftol)
                or _pt_in_or_on_face((0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])), dense_f, ftol)
                or any(
                    segments_properly_intersect(pa, pb, dense_f[k], dense_f[(k + 1) % len(dense_f)])
                    for k in range(len(dense_f))
                )
            ]
            b, sp, ct = solve_blocks(
                face_edges,
                allow_raycast=self.allow_raycast,
                curved_cuts=use_curved,
                helper_pts=face_helpers or None,
                helper_lines=face_hlines or None,
                manual_only=self.manual_only,
                hole_loops=hole_loops or None,
            )
            blocks.extend(b)
            splits.extend(sp)
            cuts.extend(ct)

        self.blocks = blocks
        self.splits = splits
        self.cuts = cuts
        self._capture_morph_ref()
        self.mesh_topo = MeshTopology(blocks)
        n_me = len(self.mesh_topo.edges)
        self.user_n = {k: v for k, v in self.user_n.items() if k < n_me}
        self.user_grad = {k: v for k, v in self.user_grad.items() if k < n_me}
        self.user_bias_type = {k: v for k, v in self.user_bias_type.items() if k < n_me}
        self.boundary_names = {
            k: v for k, v in self.boundary_names.items()
            if k < n_me and self.mesh_topo.is_outer_edge(k)
        }
        self._sync_boundaries_from_sketch()
        self.solve_mesh()
        return len(self.blocks)

    # -----------------------------------------------------------------
    # MESH DISCRETIZATION, LOOKUP & BOUNDARIES
    # -----------------------------------------------------------------

    def _compute_effective_mesh_inputs(
        self, topo: MeshTopology
    ) -> Tuple[Dict[int, int], Dict[int, float], Dict[int, str]]:
        eff_n = dict(self.user_n)
        eff_grad = dict(self.user_grad)
        eff_type = dict(self.user_bias_type)

        sol = solve_all(len(topo.edges), topo.block_sides, eff_n, eff_grad, eff_type)
        cell_sz = max(1e-9, topo.diag / 26.0)
        for e in sorted(sol["used"]):
            if sol["n"][e] is None:
                pts = topo.edges[e].samples
                e_len = sum(dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
                eff_n[e] = max(4, min(40, int(round(e_len / cell_sz))))
                sol = solve_all(len(topo.edges), topo.block_sides, eff_n, eff_grad, eff_type)
        return eff_n, eff_grad, eff_type

    def solve_mesh(self) -> dict:
        if self.mesh_topo is None:
            raise ValueError("Call block() first.")
        n_me = len(self.mesh_topo.edges)
        eff_n, eff_grad, eff_type = self._compute_effective_mesh_inputs(self.mesh_topo)
        self.mesh_sol = solve_all(n_me, self.mesh_topo.block_sides, eff_n, eff_grad, eff_type)
        return self.mesh_sol

    def _edge_length(self, e_idx: int) -> float:
        assert self.mesh_topo is not None
        pts = self.mesh_topo.edges[e_idx].samples
        return sum(dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))

    def _parse_edge_ref(self, ref: Union[int, str]) -> int:
        if isinstance(ref, int):
            return ref - 1
        m = re.fullmatch(r"\s*[mM](\d+)\s*", str(ref))
        if m:
            return int(m.group(1)) - 1
        raise ValueError(f"Invalid mesh edge reference '{ref}'. Use e.g. 'M1' or 1.")

    def find_mesh_edges(
        self,
        edge: Optional[Union[int, str, Sequence[Union[int, str]]]] = None,
        *,
        sketch_edge: Optional[Union[int, Sequence[int]]] = None,
        boundary: Optional[str] = None,
        near: Optional[Tuple[float, float]] = None,
        outer_only: bool = False,
    ) -> List[int]:
        if self.mesh_topo is None:
            raise ValueError("Call block() first.")
        n_me = len(self.mesh_topo.edges)
        out: List[int] = []

        if edge is not None:
            if isinstance(edge, str) and not re.fullmatch(r"\s*[mM]\d+\s*", edge):
                boundary = edge
            else:
                refs = [edge] if isinstance(edge, (int, str)) else list(edge)
                for r in refs:
                    idx = self._parse_edge_ref(r)
                    if 0 <= idx < n_me:
                        out.append(idx)

        if sketch_edge is not None:
            sids = {sketch_edge} if isinstance(sketch_edge, int) else set(sketch_edge)
            for idx in range(n_me):
                if self.mesh_topo.is_outer_edge(idx) and self.mesh_topo.edge_source[idx] in sids:
                    out.append(idx)

        if boundary is not None:
            target_nm = clean_name(boundary)
            for idx in range(n_me):
                if self.boundary_names.get(idx, "") == target_nm:
                    out.append(idx)

        if near is not None:
            px, py = float(near[0]), float(near[1])
            best_idx = None
            best_d = float("inf")
            for idx, me in enumerate(self.mesh_topo.edges):
                if outer_only and not self.mesh_topo.is_outer_edge(idx):
                    continue
                pts = me.samples
                for k in range(len(pts) - 1):
                    d = _pt_to_seg_dist(px, py, pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1])
                    if d < best_d:
                        best_d = d
                        best_idx = idx
            if best_idx is not None:
                out.append(best_idx)

        dedup: List[int] = []
        seen: Set[int] = set()
        for idx in out:
            if idx not in seen and (not outer_only or self.mesh_topo.is_outer_edge(idx)):
                seen.add(idx)
                dedup.append(idx)
        return dedup

    def set_edge_mesh(
        self,
        edge: Optional[Union[int, str, Sequence[Union[int, str]]]] = None,
        *,
        sketch_edge: Optional[Union[int, Sequence[int]]] = None,
        boundary: Optional[str] = None,
        near: Optional[Tuple[float, float]] = None,
        n: Optional[int] = None,
        ratio: Optional[float] = None,
        h1: Optional[float] = None,
        growth: Optional[float] = None,
        bias_type: str = "Progression",
        reverse: bool = False,
        symmetric: bool = False,
    ) -> List[int]:
        if self.mesh_topo is None:
            raise ValueError("Call block() first.")
        if self.mesh_sol is None:
            self.solve_mesh()
        assert self.mesh_sol is not None

        rows = self.find_mesh_edges(edge, sketch_edge=sketch_edge, boundary=boundary, near=near)
        if not rows:
            raise ValueError("No matching mesh edges found.")

        btype = "Bump" if (symmetric or bias_type == "Bump") else "Progression"
        target_set = set(rows)
        roots = {self.mesh_sol["root"][e] for e in target_set}
        for store in (self.user_n, self.user_grad, self.user_bias_type):
            for e in list(store):
                if e not in target_set and self.mesh_sol["root"][e] in roots:
                    del store[e]

        is_rev = (btype == "Progression" and bool(reverse))
        for ei in rows:
            e_len = self._edge_length(ei)
            if h1 is not None and growth is not None:
                n_val, r_val = solve_n_from_h1_growth(e_len, float(h1), float(growth), btype)
            elif h1 is not None and n is not None:
                n_val = max(1, int(n))
                r_val = solve_ratio_from_h1_n(e_len, float(h1), n_val, btype)
            elif n is not None:
                n_val = max(1, int(n))
                r_val = float(ratio) if ratio is not None else 1.0
            elif ratio is not None:
                cur_n = self.mesh_sol["n"][ei]
                n_val = max(1, int(cur_n if cur_n is not None else 10))
                r_val = float(ratio)
            else:
                raise ValueError("Specify (n), (n, ratio), (h1, growth), or (n, h1).")

            if is_rev and abs(r_val) > 1e-9:
                r_val = 1.0 / r_val

            self.user_n[ei] = n_val
            if abs(r_val - 1.0) > 1e-12:
                self.user_grad[ei] = r_val
                self.user_bias_type[ei] = btype
            else:
                self.user_grad.pop(ei, None)
                self.user_bias_type.pop(ei, None)

        self.solve_mesh()
        return rows

    def reset_auto_n(self):
        self.user_n.clear()
        self.user_grad.clear()
        self.user_bias_type.clear()
        self.orig_edge_mesh_params.clear()
        if self.mesh_topo is not None:
            self.solve_mesh()

    def set_boundary(
        self,
        name: str,
        *,
        sketch_edge: Optional[Union[int, Sequence[int]]] = None,
        edge: Optional[Union[int, str, Sequence[Union[int, str]]]] = None,
        near: Optional[Tuple[float, float]] = None,
    ) -> List[int]:
        nm = clean_name(name)
        if not nm:
            raise ValueError("Boundary name cannot be empty.")

        if sketch_edge is not None:
            sids = [sketch_edge] if isinstance(sketch_edge, int) else list(sketch_edge)
            for sid in sids:
                self.sketch_boundary_names[sid] = nm

        if self.mesh_topo is None:
            if near is not None and sketch_edge is None:
                px, py = float(near[0]), float(near[1])
                best_eid = None
                best_d = float("inf")
                for eid, se in self.sketch.edges.items():
                    if se.construction:
                        continue
                    pts = self.sketch.edge_samples(se, steps=28)
                    for k in range(len(pts) - 1):
                        d = _pt_to_seg_dist(px, py, pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1])
                        if d < best_d:
                            best_d = d
                            best_eid = eid
                if best_eid is not None:
                    self.sketch_boundary_names[best_eid] = nm
            return []

        targets = self.find_mesh_edges(edge, sketch_edge=sketch_edge, near=near, outer_only=True)
        affected_sids: Set[int] = set()
        for e_idx in targets:
            self.boundary_names[e_idx] = nm
            sid = self.mesh_topo.edge_source[e_idx]
            if sid is not None:
                affected_sids.add(sid)
        for sid in affected_sids:
            same_sid = [
                i for i in range(len(self.mesh_topo.edges))
                if self.mesh_topo.is_outer_edge(i) and self.mesh_topo.edge_source[i] == sid
            ]
            if same_sid and all(self.boundary_names.get(i) == nm for i in same_sid):
                self.sketch_boundary_names[sid] = nm
            else:
                self.sketch_boundary_names.pop(sid, None)
        self._sync_boundaries_from_sketch()
        return targets

    def edge_info(self) -> List[dict]:
        if self.mesh_topo is None:
            return []
        if self.mesh_sol is None:
            self.solve_mesh()
        assert self.mesh_sol is not None

        rows = []
        for e_idx, me in enumerate(self.mesh_topo.edges):
            e_len = self._edge_length(e_idx)
            n = self.mesh_sol["n"][e_idx]
            ratio = float(self.mesh_sol["grad"][e_idx])
            btype = str(self.mesh_sol["dist_type"][e_idx])
            h1, h_last, growth = edge_cell_stats(e_len, int(n), ratio, btype) if (n and e_len > 1e-12) else (0.0, 0.0, 1.0)
            rows.append({
                "tag": f"M{e_idx + 1}",
                "index": e_idx,
                "outer": self.mesh_topo.is_outer_edge(e_idx),
                "source_edge": self.mesh_topo.edge_source[e_idx],
                "boundary": self.boundary_names.get(e_idx, ""),
                "length": e_len,
                "n": n,
                "ratio": ratio,
                "bias_type": btype,
                "h1": h1,
                "h_last": h_last,
                "growth": growth,
                "p_start": me.p_start,
                "p_end": me.p_end,
            })
        return rows

    def quality_summary(self) -> dict:
        skews = [b.skewness()[0] for b in self.blocks if len(b.edges) == 4]
        return {
            "blocks": len(self.blocks),
            "mesh_edges": len(self.mesh_topo.edges) if self.mesh_topo else 0,
            "worst_skew": max(skews) if skews else 0.0,
            "avg_skew": (sum(skews) / len(skews)) if skews else 0.0,
        }

    # -----------------------------------------------------------------
    # GENERAL PARAMETRIC REPLICATION (SKETCH + BLOCKS + MESH INTACT)
    # -----------------------------------------------------------------

    def replicate_linear(
        self,
        count: int,
        dx: float,
        dy: float = 0.0,
        merge_tol: Optional[float] = None,
    ):
        """
        Replicates the current unit (sketch, constraints, helper points/lines,
        and solved blocks + edge N/grading/bias/boundaries) `count` times
        along `(dx, dy)` while keeping the mesh completely intact and conformal.
        """
        count = int(count)
        if count <= 1:
            return
        if abs(dx) < 1e-15 and abs(dy) < 1e-15:
            raise ValueError("Replication step (dx, dy) cannot be zero.")

        # Snapshot unit state before mutating
        unit_pts = {pid: pt for pid, pt in sorted(self.sketch.points.items())}
        unit_edges = {eid: e for eid, e in sorted(self.sketch.edges.items())}
        unit_cons = [c for c in self.sketch.constraints.values()]
        unit_s_bnds = dict(self.sketch_boundary_names)

        diag = self.sketch._model_diag()
        mtol = merge_tol if merge_tol is not None else max(1e-9, 1e-4 * diag)

        has_blocks = bool(self.blocks and self.mesh_topo is not None)
        unit_blocks = list(self.blocks)
        unit_splits = list(self.splits)
        unit_cuts = list(self.cuts)
        unit_edge_records: List[dict] = []

        if has_blocks:
            assert self.mesh_topo is not None
            if self.mesh_sol is None:
                self.solve_mesh()
            assert self.mesh_sol is not None

            root_has_user_n = {self.mesh_sol["root"][e] for e in self.user_n if e < len(self.mesh_topo.edges)}
            pinned_roots: Set[int] = set()
            for e_idx, me in enumerate(self.mesh_topo.edges):
                r = self.mesh_sol["root"][e_idx]
                explicit_n = self.user_n.get(e_idx)
                if explicit_n is None and r not in root_has_user_n and r not in pinned_roots:
                    explicit_n = self.mesh_sol["n"][e_idx]
                    pinned_roots.add(r)
                unit_edge_records.append({
                    "p_start": me.p_start,
                    "p_end": me.p_end,
                    "mid": self.mesh_topo.edge_mid[e_idx],
                    "is_outer": self.mesh_topo.is_outer_edge(e_idx),
                    "user_n": explicit_n,
                    "user_grad": self.user_grad.get(e_idx),
                    "user_bias_type": self.user_bias_type.get(e_idx),
                    "bnd": self.boundary_names.get(e_idx, ""),
                })

        # 1) Replicate Sketch & merge coincident interface vertices/edges
        eid_maps: List[Dict[int, int]] = [{eid: eid for eid in unit_edges}]
        for k in range(1, count):
            sx, sy = k * dx, k * dy
            pid_map: Dict[int, int] = {}

            for old_pid, pt in unit_pts.items():
                if pt.is_ctrl:
                    new_pid = self.sketch.add_point(pt.x + sx, pt.y + sy, fixed=False, is_ctrl=True, is_helper=False)
                elif pt.is_helper:
                    new_pid = self.sketch.add_point(pt.x + sx, pt.y + sy, fixed=False, is_ctrl=False, is_helper=True)
                else:
                    new_pid = self.sketch.add_point(pt.x + sx, pt.y + sy, fixed=False, is_ctrl=False, is_helper=False)
                pid_map[old_pid] = new_pid

            eid_map: Dict[int, int] = {}
            for old_eid, e in unit_edges.items():
                ns = pid_map[e.start_id]
                ne = pid_map[e.end_id]
                if isinstance(e, LineEdge):
                    new_eid = self.sketch.add_line(ns, ne, construction=e.construction)
                elif isinstance(e, ArcEdge):
                    nv = pid_map[e.via_id]
                    new_eid = self.sketch._next_edge_id
                    self.sketch._next_edge_id += 1
                    self.sketch.edges[new_eid] = ArcEdge(
                        id=new_eid, start_id=ns, end_id=ne, via_id=nv, construction=e.construction
                    )
                elif isinstance(e, BSplineEdge):
                    new_eid = self.sketch._next_edge_id
                    self.sketch._next_edge_id += 1
                    self.sketch.edges[new_eid] = BSplineEdge(
                        id=new_eid,
                        start_id=ns,
                        end_id=ne,
                        ctrl_ids=[pid_map[c] for c in e.ctrl_ids],
                        degree=e.degree,
                        weights=list(e.weights) if e.weights is not None else None,
                        knots=list(e.knots) if e.knots is not None else None,
                        construction=e.construction,
                    )
                else:
                    continue
                eid_map[old_eid] = new_eid
                if old_eid in unit_s_bnds:
                    self.sketch_boundary_names[new_eid] = unit_s_bnds[old_eid]

            # Update helper point edge bindings to point to copy-k edges
            for old_pid, pt in unit_pts.items():
                if pt.is_helper:
                    np = self.sketch.points[pid_map[old_pid]]
                    if pt.bind_edge_id is not None and pt.bind_edge_id in eid_map:
                        np.bind_edge_id = eid_map[pt.bind_edge_id]
                        np.bind_u = pt.bind_u
                        np.bind_ref = None
                    else:
                        self.sketch.rebind_helper_point(np.id)

            for c in unit_cons:
                if c.ctype == "fix":
                    continue
                if all(p in pid_map for p in c.points):
                    self.sketch.add_constraint(c.ctype, [pid_map[p] for p in c.points], value=c.value)

            # Merge copy-k vertices onto existing coincident vertices from copies 0..k-1
            created_set = set(pid_map.values())
            existing_non_ctrl = [
                pid for pid, p in self.sketch.points.items()
                if pid not in created_set and not p.is_ctrl
            ]
            for old_pid, new_pid in pid_map.items():
                if new_pid not in self.sketch.points:
                    continue
                np = self.sketch.points[new_pid]
                if np.is_ctrl:
                    continue
                for ex_pid in existing_non_ctrl:
                    if ex_pid not in self.sketch.points:
                        continue
                    ep = self.sketch.points[ex_pid]
                    if math.hypot(np.x - ep.x, np.y - ep.y) <= mtol:
                        self.sketch.merge_points(ex_pid, new_pid)
                        break

            # Remap eid_map entries that were deduplicated during merge
            for old_eid, new_eid in list(eid_map.items()):
                if new_eid not in self.sketch.edges:
                    # Find surviving edge matching shifted endpoints
                    orig_e = unit_edges[old_eid]
                    pa = _shift_pt(unit_pts[orig_e.start_id].to_tuple(), sx, sy)
                    pb = _shift_pt(unit_pts[orig_e.end_id].to_tuple(), sx, sy)
                    for cand_eid, cand_e in self.sketch.edges.items():
                        ca = self.sketch.points[cand_e.start_id].to_tuple()
                        cb = self.sketch.points[cand_e.end_id].to_tuple()
                        if (
                            (dist(ca, pa) <= mtol and dist(cb, pb) <= mtol)
                            or (dist(ca, pb) <= mtol and dist(cb, pa) <= mtol)
                        ):
                            eid_map[old_eid] = cand_eid
                            break
            eid_maps.append(eid_map)

        # Clean sketch_boundary_names for any edge that is now internal (shared by 2 faces)
        regions = self.sketch.extract_planar_regions()
        edge_face_counts: Dict[int, int] = {}
        for face_edges, _ in regions:
            for be in face_edges:
                if be.source_id is not None:
                    edge_face_counts[be.source_id] = edge_face_counts.get(be.source_id, 0) + 1
        for sid in list(self.sketch_boundary_names):
            if sid not in self.sketch.edges or edge_face_counts.get(sid, 0) > 1:
                self.sketch_boundary_names.pop(sid, None)

        if not has_blocks:
            return

        # 2) Replicate Blocks, Splits, Cuts & Edge Mesh Settings Intact
        new_blocks: List[QuadBlock] = []
        new_splits: List[Tuple[float, float]] = []
        new_cuts: List[BoundaryEdge] = []

        for k in range(count):
            sx, sy = k * dx, k * dy
            emap = eid_maps[k]
            for blk in unit_blocks:
                shifted_edges = [
                    _shift_boundary_edge(
                        e,
                        sx,
                        sy,
                        emap.get(e.source_id, e.source_id) if e.source_id is not None else None,
                    )
                    for e in blk.edges
                ]
                new_blocks.append(QuadBlock(shifted_edges))
            for sp in unit_splits:
                new_splits.append(_shift_pt(sp, sx, sy))
            for ct in unit_cuts:
                new_cuts.append(_shift_boundary_edge(ct, sx, sy, None))

        new_topo = MeshTopology(new_blocks)
        new_user_n: Dict[int, int] = {}
        new_user_grad: Dict[int, float] = {}
        new_user_bias: Dict[int, str] = {}
        new_bnds: Dict[int, str] = {}

        match_tol = max(mtol, new_topo.mid_tol)
        # Spatial lookup over new_topo edges
        for k in range(count):
            sx, sy = k * dx, k * dy
            for rec in unit_edge_records:
                ps = _shift_pt(rec["p_start"], sx, sy)
                pe = _shift_pt(rec["p_end"], sx, sy)
                pm = _shift_pt(rec["mid"], sx, sy)

                matched_idx = None
                rev_dir = False
                for ne_idx, nme in enumerate(new_topo.edges):
                    if dist(pm, new_topo.edge_mid[ne_idx]) > match_tol:
                        continue
                    if dist(ps, nme.p_start) <= match_tol and dist(pe, nme.p_end) <= match_tol:
                        matched_idx = ne_idx
                        rev_dir = False
                        break
                    if dist(ps, nme.p_end) <= match_tol and dist(pe, nme.p_start) <= match_tol:
                        matched_idx = ne_idx
                        rev_dir = True
                        break

                if matched_idx is None:
                    continue

                if rec["user_n"] is not None and matched_idx not in new_user_n:
                    new_user_n[matched_idx] = int(rec["user_n"])
                if rec["user_grad"] is not None and matched_idx not in new_user_grad:
                    btype = rec["user_bias_type"] or "Progression"
                    g = float(rec["user_grad"])
                    if rev_dir and btype != "Bump" and abs(g) > 1e-9:
                        g = 1.0 / g
                    new_user_grad[matched_idx] = g
                    new_user_bias[matched_idx] = btype
                if rec["bnd"] and rec["is_outer"] and new_topo.is_outer_edge(matched_idx):
                    new_bnds[matched_idx] = rec["bnd"]

        self.blocks = new_blocks
        self.splits = new_splits
        self.cuts = new_cuts
        self.mesh_topo = new_topo
        self.user_n = new_user_n
        self.user_grad = new_user_grad
        self.user_bias_type = new_user_bias
        self.boundary_names = new_bnds
        self._capture_morph_ref()
        self.solve_mesh()

    # -----------------------------------------------------------------
    # PERSISTENCE & EXPORT
    # -----------------------------------------------------------------

    def _prepare_export_args(
        self,
        mode: Optional[str] = None,
        length: Optional[float] = None,
        angle: Optional[float] = None,
        layers: Optional[int] = None,
        axis: Optional[str] = None,
        include_caps: Optional[bool] = None,
    ) -> Tuple[List[dict], dict]:
        if self.mesh_topo is None:
            raise ValueError("No blocks to export. Call block() first.")
        sol = self.solve_mesh()
        if sol["conflicts"]:
            raise ValueError("Resolve N conflicts:\n" + "\n".join(sol["conflicts"]))
        missing = [e + 1 for e in sorted(sol["used"]) if sol["n"][e] is None]
        if missing:
            raise ValueError("Unassigned mesh edges: M%s" % ", M".join(str(m) for m in missing))

        settings = [
            {
                "name": self.boundary_names.get(e, ""),
                "n": int(sol["n"][e]) if sol["n"][e] is not None else 10,
                "ratio": float(sol["grad"][e]),
                "type": str(sol["dist_type"][e]),
            }
            for e in range(len(self.mesh_topo.edges))
        ]

        m = mode or self.export_mode
        if angle is not None:
            ang_or_len = float(angle)
        elif length is not None:
            ang_or_len = float(length)
        else:
            ang_or_len = float(self.export_length)
        lay = max(1, int(layers if layers is not None else self.export_layers))
        ax = axis or self.export_axis
        is_full_360 = (m == "revolve" and abs(abs(ang_or_len) - 360.0) < 1e-3)
        caps = False if is_full_360 else (self.include_caps if include_caps is None else bool(include_caps))
        scale = UNIT_TO_METERS[self.sketch_unit] / UNIT_TO_METERS[self.export_unit]

        opts = {
            "mode": m,
            "length": ang_or_len,
            "angle": ang_or_len,
            "layers": lay,
            "axis": ax,
            "include_caps": caps,
            "export_scale": scale,
            "sketch_unit": self.sketch_unit,
            "export_unit": self.export_unit,
        }
        return settings, opts

    def export_geo(
        self,
        path: str,
        mode: Optional[str] = None,
        length: Optional[float] = None,
        angle: Optional[float] = None,
        layers: Optional[int] = None,
        axis: Optional[str] = None,
        include_caps: Optional[bool] = None,
    ) -> str:
        settings, opts = self._prepare_export_args(mode, length, angle, layers, axis, include_caps)
        geo_txt = build_geo(self.mesh_topo, settings, opts)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(geo_txt)
        return path

    def export_fluent_msh(
        self,
        path: str,
        mode: Optional[str] = None,
        length: Optional[float] = None,
        angle: Optional[float] = None,
        layers: Optional[int] = None,
        axis: Optional[str] = None,
        include_caps: Optional[bool] = None,
        verbose: bool = True,
    ) -> dict:
        settings, opts = self._prepare_export_args(mode, length, angle, layers, axis, include_caps)
        return export_direct_fluent_msh(self.mesh_topo, settings, opts, path, verbose=verbose)

    def open_in_gmsh(self, gmsh_exe: str = "", **export_kwargs) -> str:
        settings, opts = self._prepare_export_args(**export_kwargs)
        return open_in_gmsh_gui(self.mesh_topo, settings, opts, gmsh_exe=gmsh_exe)

    def save_json(self, path: str):
        data = self.sketch.to_dict()
        data["gmsh"] = {
            "user_n": {str(k): v for k, v in self.user_n.items()},
            "user_grad": {str(k): v for k, v in self.user_grad.items()},
            "user_bias_type": {str(k): v for k, v in self.user_bias_type.items()},
            "orig_edge_mesh_params": {str(k): list(v) for k, v in self.orig_edge_mesh_params.items()},
            "boundary_names": {str(k): v for k, v in self.boundary_names.items()},
            "sketch_boundary_names": {str(k): v for k, v in self.sketch_boundary_names.items()},
            "manual_blocking": bool(self.manual_only),
            "allow_raycast": bool(self.allow_raycast),
            "block_cut_mode": self.block_cut_mode,
            "mode": self.export_mode,
            "length": float(self.export_length),
            "layers": int(self.export_layers),
            "axis": self.export_axis,
            "include_caps": bool(self.include_caps),
            "sketch_unit": self.sketch_unit,
            "export_unit": self.export_unit,
        }
        data["blocking"] = {
            "blocks": [[_be_to_dict(e) for e in blk.edges] for blk in self.blocks],
            "splits": [[p[0], p[1]] for p in self.splits],
            "cuts": [_be_to_dict(c) for c in self.cuts],
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load_json(cls, path: str) -> "MeshProject":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        proj = cls()
        proj.sketch.from_dict(data)
        g = data.get("gmsh", {})
        if "manual_blocking" in g:
            proj.manual_only = bool(g["manual_blocking"])
        if "allow_raycast" in g:
            proj.allow_raycast = bool(g["allow_raycast"])
        if "block_cut_mode" in g:
            proj.block_cut_mode = str(g["block_cut_mode"])
        if "mode" in g:
            proj.export_mode = str(g["mode"])
        if "length" in g:
            proj.export_length = float(g["length"])
        if "layers" in g:
            proj.export_layers = int(g["layers"])
        if "axis" in g:
            proj.export_axis = str(g["axis"])
        if "include_caps" in g:
            proj.include_caps = bool(g["include_caps"])
        if g.get("sketch_unit") in UNIT_TO_METERS:
            proj.sketch_unit = str(g["sketch_unit"])
        if g.get("export_unit") in UNIT_TO_METERS:
            proj.export_unit = str(g["export_unit"])

        proj.user_n = {int(k): int(v) for k, v in g.get("user_n", {}).items()}
        proj.user_grad = {int(k): float(v) for k, v in g.get("user_grad", {}).items()}
        proj.user_bias_type = {int(k): str(v) for k, v in g.get("user_bias_type", {}).items()}
        proj.orig_edge_mesh_params = {
            int(k): (int(v[0]), float(v[1]), str(v[2]))
            for k, v in g.get("orig_edge_mesh_params", {}).items()
            if len(v) == 3
        }
        proj.boundary_names = {int(k): str(v) for k, v in g.get("boundary_names", {}).items()}
        proj.sketch_boundary_names = {int(k): str(v) for k, v in g.get("sketch_boundary_names", {}).items()}

        blk_data = data.get("blocking") or {}
        raw_blocks = blk_data.get("blocks", [])
        if raw_blocks:
            proj.blocks = [QuadBlock([_be_from_dict(ed) for ed in b_edges]) for b_edges in raw_blocks]
            proj.splits = [(float(p[0]), float(p[1])) for p in blk_data.get("splits", [])]
            proj.cuts = [_be_from_dict(cd) for cd in blk_data.get("cuts", [])]
            proj._capture_morph_ref()
            proj.mesh_topo = MeshTopology(proj.blocks)
            proj._sync_boundaries_from_sketch()
            proj.solve_mesh()
        return proj
