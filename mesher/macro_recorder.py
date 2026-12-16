import os
from typing import Any, Dict, List, Optional, Set, Tuple

from mesher.geometry import dist
from mesher.transfinite import edge_cell_stats, solve_all
from sketcher.entities import ArcEdge, BSplineEdge, LineEdge

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fmt(v: float) -> str:
    if abs(v) < 1e-12:
        return "0.0"
    return f"{float(v):.6g}"


def _script_header(sketch_unit: str, export_unit: str) -> List[str]:
    return [
        '"""AutoHexMesher Parametric Script"""',
        "import os",
        "import sys",
        "",
        f'_MESH_ROOT = r"{_REPO_ROOT}"',
        "if os.path.isdir(_MESH_ROOT) and _MESH_ROOT not in sys.path:",
        "    sys.path.insert(0, _MESH_ROOT)",
        "",
        "from mesher.api import MeshProject",
        "",
        f'proj = MeshProject(sketch_unit="{sketch_unit}", export_unit="{export_unit}")',
        "",
    ]


def _pt_var(pid: int, is_helper: bool) -> str:
    return f"h{pid}" if is_helper else f"p{pid}"


def _edge_var(eid: int) -> str:
    return f"e{eid}"


def _con_var(cid: int) -> str:
    return f"c{cid}"


def _emit_constraint(cid: int, c, pt_is_helper: Dict[int, bool], edge_by_arc_via: Dict[Tuple[int, int, int], int]) -> Optional[str]:
    cv = _con_var(cid)
    t = c.ctype
    pts = c.points
    pv = lambda pid: _pt_var(pid, pt_is_helper.get(pid, False))

    if t == "fix" and len(pts) >= 1:
        return f"{cv} = proj.fix({pv(pts[0])})"
    if t == "horizontal" and len(pts) >= 2:
        return f"{cv} = proj.horizontal({pv(pts[0])}, {pv(pts[1])})"
    if t == "vertical" and len(pts) >= 2:
        return f"{cv} = proj.vertical({pv(pts[0])}, {pv(pts[1])})"
    if t == "distance" and len(pts) >= 2:
        return f"{cv} = proj.distance({pv(pts[0])}, {pv(pts[1])}, {_fmt(c.value)})"
    if t == "h_dist" and len(pts) >= 2:
        return f"{cv} = proj.h_dist({pv(pts[0])}, {pv(pts[1])}, {_fmt(c.value)})"
    if t == "v_dist" and len(pts) >= 2:
        return f"{cv} = proj.v_dist({pv(pts[0])}, {pv(pts[1])}, {_fmt(c.value)})"
    if t == "angle" and len(pts) >= 3:
        return f"{cv} = proj.angle({pv(pts[0])}, {pv(pts[1])}, {pv(pts[2])}, {_fmt(c.value)})"
    if t == "tangent" and len(pts) >= 3:
        return f"{cv} = proj.tangent({pv(pts[0])}, {pv(pts[1])}, {pv(pts[2])})"
    if t == "radius" and len(pts) >= 3:
        aeid = edge_by_arc_via.get((pts[0], pts[1], pts[2]))
        if aeid is not None:
            return f"{cv} = proj.radius({_edge_var(aeid)}, {_fmt(c.value)})"
    if t == "equal" and len(pts) >= 4:
        return f"{cv} = proj.sketch.add_constraint('equal', [{pv(pts[0])}, {pv(pts[1])}, {pv(pts[2])}, {pv(pts[3])}])"
    return None


def _copy_meta(m: Optional[dict]) -> Optional[dict]:
    if m is None:
        return None
    out = {}
    for k, v in m.items():
        if isinstance(v, list):
            out[k] = list(v)
        elif isinstance(v, dict):
            out[k] = dict(v)
        else:
            out[k] = v
    return out


class MacroRecorder:
    """
    Records GUI sketching, constraints, blocking, meshing, and export actions
    into clean, editable `MeshProject` Python code.
    Updates edge refinements, boundaries, and repeated edits in place instead
    of accumulating obsolete duplicate lines.
    """

    def __init__(self):
        self.recording: bool = False
        self.lines: List[str] = []
        self.line_meta: List[Optional[dict]] = []
        self._mesh_epoch: int = 0
        self.known_pts: Set[int] = set()
        self.known_edges: Set[int] = set()
        self.known_cons: Dict[int, float] = {}
        self.pt_is_helper: Dict[int, bool] = {}
        self.pt_coords: Dict[int, Tuple[float, float]] = {}
        self.edge_endpoints: Dict[int, Tuple[int, int]] = {}
        self.arc_via_map: Dict[Tuple[int, int, int], int] = {}
        self._undo_stack: List[Tuple[Any, ...]] = []

    def has_steps(self) -> bool:
        return len(self.lines) > 0

    def step_count(self) -> int:
        return len(self.lines)

    def _append_line(self, line: str, meta: Optional[dict] = None):
        self.lines.append(line)
        self.line_meta.append(meta)

    def _insert_before_trailing_exports(self, line: str, meta: Optional[dict] = None):
        pos = len(self.lines)
        while pos > 0 and self.line_meta[pos - 1] and self.line_meta[pos - 1].get("kind") == "export":
            pos -= 1
        self.lines.insert(pos, line)
        self.line_meta.insert(pos, meta)

    def _delete_indices(self, indices: Set[int]):
        if not indices:
            return
        self.lines = [ln for i, ln in enumerate(self.lines) if i not in indices]
        self.line_meta = [m for i, m in enumerate(self.line_meta) if i not in indices]

    def _snapshot_state(self) -> Tuple[Any, ...]:
        return (
            list(self.lines),
            [_copy_meta(m) for m in self.line_meta],
            self._mesh_epoch,
            set(self.known_pts),
            set(self.known_edges),
            dict(self.known_cons),
            dict(self.pt_is_helper),
            dict(self.pt_coords),
            dict(self.edge_endpoints),
            dict(self.arc_via_map),
        )

    def _restore_state(self, snap: Tuple[Any, ...]):
        (
            self.lines,
            self.line_meta,
            self._mesh_epoch,
            self.known_pts,
            self.known_edges,
            self.known_cons,
            self.pt_is_helper,
            self.pt_coords,
            self.edge_endpoints,
            self.arc_via_map,
        ) = (
            list(snap[0]),
            [_copy_meta(m) for m in snap[1]],
            int(snap[2]),
            set(snap[3]),
            set(snap[4]),
            dict(snap[5]),
            dict(snap[6]),
            dict(snap[7]),
            dict(snap[8]),
            dict(snap[9]),
        )

    def push_undo(self):
        if not self.recording:
            return
        self._undo_stack.append(self._snapshot_state())
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)

    def undo(self):
        if not self.recording or not self._undo_stack:
            return
        self._restore_state(self._undo_stack.pop())

    def reset_buffer(self):
        self.lines.clear()
        self.line_meta.clear()
        self._mesh_epoch = 0
        self.known_pts.clear()
        self.known_edges.clear()
        self.known_cons.clear()
        self.pt_is_helper.clear()
        self.pt_coords.clear()
        self.edge_endpoints.clear()
        self.arc_via_map.clear()
        self._undo_stack.clear()

    def start(self, sketch):
        self.reset_buffer()
        self.recording = True
        self.sync_sketch(sketch)

    def stop(self):
        self.recording = False

    def on_clear(self, sketch):
        if not self.recording:
            return
        self.lines.clear()
        self.line_meta.clear()
        self._mesh_epoch = 0
        self.known_pts.clear()
        self.known_edges.clear()
        self.known_cons.clear()
        self.pt_is_helper.clear()
        self.pt_coords.clear()
        self.edge_endpoints.clear()
        self.arc_via_map.clear()
        self.sync_sketch(sketch)

    def sync_sketch(self, sketch):
        if not self.recording:
            return

        cur_pts = {pid for pid, p in sketch.points.items() if not p.is_ctrl}
        cur_edges = set(sketch.edges.keys())
        cur_cons = set(sketch.constraints.keys())

        added_pts = sorted(cur_pts - self.known_pts)
        removed_pts = sorted(self.known_pts - cur_pts)
        added_edges = sorted(cur_edges - self.known_edges)
        removed_edges = sorted(self.known_edges - cur_edges)
        added_cons = sorted(cur_cons - set(self.known_cons.keys()))
        removed_cons = sorted(set(self.known_cons.keys()) - cur_cons)

        handled_split = False
        if len(removed_edges) == 1 and len(added_edges) == 2 and len(added_pts) == 1:
            old_eid = removed_edges[0]
            sp_id = added_pts[0]
            e_l, e_r = added_edges[0], added_edges[1]
            el_obj, er_obj = sketch.edges[e_l], sketch.edges[e_r]
            old_pair = self.edge_endpoints.get(old_eid)
            if (
                old_pair is not None
                and not sketch.points[sp_id].is_helper
                and sp_id in (el_obj.start_id, el_obj.end_id)
                and sp_id in (er_obj.start_id, er_obj.end_id)
            ):
                p_start = self.pt_coords.get(old_pair[0], sketch.points[old_pair[0]].to_tuple() if old_pair[0] in sketch.points else (0.0, 0.0))
                p_end = self.pt_coords.get(old_pair[1], sketch.points[old_pair[1]].to_tuple() if old_pair[1] in sketch.points else (0.0, 0.0))
                sp_pt = sketch.points[sp_id].to_tuple()
                d1 = ((sp_pt[0] - p_start[0]) ** 2 + (sp_pt[1] - p_start[1]) ** 2) ** 0.5
                d2 = ((p_end[0] - sp_pt[0]) ** 2 + (p_end[1] - sp_pt[1]) ** 2) ** 0.5
                u_est = d1 / (d1 + d2) if (d1 + d2) > 1e-12 else 0.5
                u_est = max(0.002, min(0.998, u_est))

                self._append_line("_pe = set(proj.sketch.edges)")
                self._append_line(f"{_pt_var(sp_id, False)} = proj.split_edge({_edge_var(old_eid)}, {_fmt(u_est)})")
                self._append_line(f"{_edge_var(e_l)}, {_edge_var(e_r)} = sorted(set(proj.sketch.edges) - _pe)")

                self.known_pts.add(sp_id)
                self.pt_is_helper[sp_id] = False
                self.pt_coords[sp_id] = sp_pt
                self.known_edges.discard(old_eid)
                self.known_edges.add(e_l)
                self.known_edges.add(e_r)
                self.edge_endpoints[e_l] = (el_obj.start_id, el_obj.end_id)
                self.edge_endpoints[e_r] = (er_obj.start_id, er_obj.end_id)
                handled_split = True

        if not handled_split:
            for pid in added_pts:
                pt = sketch.points[pid]
                if pt.is_helper:
                    continue
                fix_arg = ", fixed=True" if pt.fixed else ""
                self._append_line(f"{_pt_var(pid, False)} = proj.add_point({_fmt(pt.x)}, {_fmt(pt.y)}{fix_arg})")
                self.known_pts.add(pid)
                self.pt_is_helper[pid] = False
                self.pt_coords[pid] = pt.to_tuple()

            for eid in added_edges:
                e = sketch.edges[eid]
                if e.construction:
                    continue
                self._emit_add_edge(eid, e, sketch)

            for pid in added_pts:
                pt = sketch.points[pid]
                if not pt.is_helper:
                    continue
                if pt.bind_edge_id is not None and pt.bind_edge_id in self.known_edges and pt.bind_u is not None:
                    self._append_line(
                        f"{_pt_var(pid, True)} = proj.add_helper_on_edge({_edge_var(pt.bind_edge_id)}, {_fmt(pt.bind_u)})"
                    )
                else:
                    self._append_line(f"{_pt_var(pid, True)} = proj.add_helper_point({_fmt(pt.x)}, {_fmt(pt.y)})")
                self.known_pts.add(pid)
                self.pt_is_helper[pid] = True
                self.pt_coords[pid] = pt.to_tuple()

            for eid in added_edges:
                e = sketch.edges[eid]
                if not e.construction:
                    continue
                self._emit_add_edge(eid, e, sketch)

            for cid in removed_cons:
                self.known_cons.pop(cid, None)
                self._append_line(f"proj.sketch.remove_constraint({_con_var(cid)})")
            for eid in removed_edges:
                self.known_edges.discard(eid)
                self.edge_endpoints.pop(eid, None)
                self._append_line(f"proj.sketch.delete_edge({_edge_var(eid)})")
            for pid in removed_pts:
                is_h = self.pt_is_helper.pop(pid, False)
                self.known_pts.discard(pid)
                self.pt_coords.pop(pid, None)
                self._append_line(f"proj.sketch.delete_vertex({_pt_var(pid, is_h)})")

        if added_cons:
            for cid in added_cons:
                c = sketch.constraints[cid]
                stmt = _emit_constraint(cid, c, self.pt_is_helper, self.arc_via_map)
                if stmt:
                    self._append_line(stmt)
                self.known_cons[cid] = float(c.value)
            self._append_line("proj.solve()")

        for pid in list(self.known_pts):
            if pid in sketch.points:
                self.pt_coords[pid] = sketch.points[pid].to_tuple()

    def _emit_add_edge(self, eid: int, e, sketch):
        p1v = _pt_var(e.start_id, self.pt_is_helper.get(e.start_id, False))
        p2v = _pt_var(e.end_id, self.pt_is_helper.get(e.end_id, False))
        ev = _edge_var(eid)
        if isinstance(e, LineEdge):
            if e.construction:
                self._append_line(f"{ev} = proj.add_helper_line({p1v}, {p2v})")
            else:
                self._append_line(f"{ev} = proj.add_line({p1v}, {p2v})")
        elif isinstance(e, ArcEdge):
            vp = sketch.points[e.via_id].to_tuple()
            constr = ", construction=True" if e.construction else ""
            self._append_line(f"{ev} = proj.add_arc({p1v}, ({_fmt(vp[0])}, {_fmt(vp[1])}), {p2v}{constr})")
            self.arc_via_map[(e.start_id, e.via_id, e.end_id)] = eid
        elif isinstance(e, BSplineEdge):
            c_pts = [sketch.points[c].to_tuple() for c in e.ctrl_ids if c in sketch.points]
            c_str = "[" + ", ".join(f"({_fmt(x)}, {_fmt(y)})" for x, y in c_pts) + "]"
            extras = [f"degree={e.degree}"]
            if e.knots is not None:
                extras.append("chord_knots=True")
            if e.construction:
                extras.append("construction=True")
            self._append_line(f"{ev} = proj.add_bspline({p1v}, {c_str}, {p2v}, {', '.join(extras)})")
        self.known_edges.add(eid)
        self.edge_endpoints[eid] = (e.start_id, e.end_id)

    def record_set_point(self, pid: int, x: float, y: float):
        if not self.recording or pid not in self.known_pts:
            return
        pv = _pt_var(pid, self.pt_is_helper.get(pid, False))
        stmt = f"proj.set_point({pv}, {_fmt(x)}, {_fmt(y)})"
        if self.line_meta and self.line_meta[-1] == {"kind": "set_pt", "pid": pid}:
            self.lines[-1] = stmt
        else:
            self._append_line(stmt, {"kind": "set_pt", "pid": pid})
        self.pt_coords[pid] = (float(x), float(y))

    def record_set_constraint(self, cid: int, value: float):
        if not self.recording or cid not in self.known_cons:
            return
        stmt = f"proj.set_constraint({_con_var(cid)}, {_fmt(value)})"
        for i in range(len(self.lines) - 1, -1, -1):
            m = self.line_meta[i]
            if m and m.get("kind") == "block":
                break
            if m == {"kind": "set_con", "cid": cid}:
                self.lines[i] = stmt
                self.known_cons[cid] = float(value)
                return
        self._append_line(stmt, {"kind": "set_con", "cid": cid})
        self.known_cons[cid] = float(value)

    def record_merge(self, kind: str, id1: int, id2: int, sketch):
        if not self.recording:
            return
        if kind == "edges":
            self._append_line(f"proj.merge_edges({_edge_var(id1)}, {_edge_var(id2)})")
        elif kind == "points":
            v1 = _pt_var(id1, self.pt_is_helper.get(id1, False))
            v2 = _pt_var(id2, self.pt_is_helper.get(id2, False))
            self._append_line(f"proj.merge_points({v1}, {v2})")
        elif kind == "point_edge":
            v1 = _pt_var(id1, self.pt_is_helper.get(id1, False))
            self._append_line(f"proj.sketch.merge_point_into_edge({v1}, {_edge_var(id2)})")
        self._resync_known_quiet(sketch)

    def _resync_known_quiet(self, sketch):
        self.known_pts = {pid for pid, p in sketch.points.items() if not p.is_ctrl}
        self.pt_is_helper = {pid: sketch.points[pid].is_helper for pid in self.known_pts}
        self.pt_coords = {pid: sketch.points[pid].to_tuple() for pid in self.known_pts}
        self.known_edges = set(sketch.edges.keys())
        self.edge_endpoints = {eid: (e.start_id, e.end_id) for eid, e in sketch.edges.items()}
        self.known_cons = {cid: float(c.value) for cid, c in sketch.constraints.items()}

    def record_scale(self, factor: float):
        if not self.recording:
            return
        self._append_line(f"proj.scale({_fmt(factor)})")

    def record_convert_spline(self, eids: List[int], target_mode: str, sketch):
        if not self.recording:
            return
        for eid in eids:
            self._append_line(f'proj.sketch.convert_bspline_edge({_edge_var(eid)}, "{target_mode}")')
        self._resync_known_quiet(sketch)

    def record_block(self, curved: bool, raycast: bool, manual_only: bool):
        if not self.recording:
            return
        self._mesh_epoch += 1
        self._append_line(
            f"proj.block(curved={curved}, raycast={raycast}, manual_only={manual_only})",
            {"kind": "block", "epoch": self._mesh_epoch},
        )

    def record_reset_mesh(self, sketch):
        if not self.recording:
            return
        self._mesh_epoch += 1
        self._append_line("proj.reset_mesh()", {"kind": "reset_mesh", "epoch": self._mesh_epoch})
        self._resync_known_quiet(sketch)

    @staticmethod
    def _format_set_mesh_stmt(edge_indices: List[int], kw: dict) -> str:
        if len(edge_indices) == 1:
            e_arg = f'"M{edge_indices[0] + 1}"'
        else:
            e_arg = "[" + ", ".join(f'"M{i + 1}"' for i in edge_indices) + "]"

        imode = kw["imode"]
        n_val = int(kw["n"])
        btype = kw["bias_type"]
        rev_arg = ", reverse=True" if (btype == "Progression" and kw["reverse"]) else ""

        if abs(kw["ratio"] - 1.0) <= 1e-9:
            return f"proj.set_edge_mesh(edge={e_arg}, n={n_val})"
        if imode == "N + Ratio":
            return f'proj.set_edge_mesh(edge={e_arg}, n={n_val}, ratio={_fmt(kw["ratio"])}, bias_type="{btype}"{rev_arg})'
        return f'proj.set_edge_mesh(edge={e_arg}, n={n_val}, h1={_fmt(kw["h1"])}, bias_type="{btype}"{rev_arg})'

    def record_set_mesh(
        self,
        edge_indices: List[int],
        imode: str,
        n_val: int,
        ratio_val: float,
        h1_val: float,
        growth_val: float,
        bias_type: str,
        reverse: bool,
        cleared_edges: Optional[List[int]] = None,
    ):
        if not self.recording or not edge_indices:
            return

        kw = {
            "imode": imode,
            "n": int(n_val),
            "ratio": float(ratio_val),
            "h1": float(h1_val),
            "growth": float(growth_val),
            "bias_type": bias_type,
            "reverse": bool(reverse),
        }
        new_stmt = self._format_set_mesh_stmt(list(edge_indices), kw)
        new_meta = {
            "kind": "mesh",
            "epoch": self._mesh_epoch,
            "edges": list(edge_indices),
            "kw": kw,
        }

        remove_set = set(edge_indices) | set(cleared_edges or ())
        replaced_idx: Optional[int] = None
        to_delete: Set[int] = set()

        for i, m in enumerate(self.line_meta):
            if not m or m.get("kind") != "mesh" or m.get("epoch") != self._mesh_epoch:
                continue
            rem = [e for e in m["edges"] if e not in remove_set]
            if len(rem) == len(m["edges"]):
                continue
            if not rem:
                if replaced_idx is None and set(m["edges"]).issubset(set(edge_indices)):
                    replaced_idx = i
                else:
                    to_delete.add(i)
            else:
                m["edges"] = rem
                self.lines[i] = self._format_set_mesh_stmt(rem, m["kw"])

        if replaced_idx is not None:
            self.lines[replaced_idx] = new_stmt
            self.line_meta[replaced_idx] = new_meta
            self._delete_indices(to_delete)
        else:
            self._delete_indices(to_delete)
            self._insert_before_trailing_exports(new_stmt, new_meta)

    def record_reset_auto_n(self):
        if not self.recording:
            return
        to_delete = {
            i for i, m in enumerate(self.line_meta)
            if m and m.get("kind") == "mesh" and m.get("epoch") == self._mesh_epoch
        }
        self._delete_indices(to_delete)
        self._insert_before_trailing_exports("proj.reset_auto_n()")

    @staticmethod
    def _format_bnd_stmt(name: str, sids: List[int], me: List[int]) -> List[str]:
        stmts = []
        for sid in sids:
            stmts.append(f'proj.set_boundary("{name}", sketch_edge={_edge_var(sid)})')
        if not sids and me:
            if len(me) == 1:
                stmts.append(f'proj.set_boundary("{name}", edge="M{me[0] + 1}")')
            else:
                el = "[" + ", ".join(f'"M{i + 1}"' for i in me) + "]"
                stmts.append(f'proj.set_boundary("{name}", edge={el})')
        return stmts

    def _prune_boundary_refs(self, sids_rm: Set[int], me_rm: Set[int]) -> Optional[int]:
        first_emptied: Optional[int] = None
        to_delete: Set[int] = set()
        for i, m in enumerate(self.line_meta):
            if not m or m.get("kind") != "bnd" or m.get("epoch") != self._mesh_epoch:
                continue
            old_s = m["sids"]
            old_m = m["me"]
            new_s = [s for s in old_s if s not in sids_rm]
            new_m = [e for e in old_m if e not in me_rm]
            if new_s == old_s and new_m == old_m:
                continue
            if not new_s and not new_m:
                if first_emptied is None:
                    first_emptied = i
                else:
                    to_delete.add(i)
            else:
                m["sids"] = new_s
                m["me"] = new_m
                rebuilt = self._format_bnd_stmt(m["name"], new_s, new_m)
                if len(rebuilt) == 1:
                    self.lines[i] = rebuilt[0]
                else:
                    to_delete.add(i)
        self._delete_indices(to_delete)
        return first_emptied

    def record_boundary(self, name: str, mesh_edges: List[int], sketch_edges: List[int]):
        if not self.recording:
            return
        valid_sids = list(dict.fromkeys(sid for sid in sketch_edges if sid in self.known_edges))
        valid_me = list(dict.fromkeys(mesh_edges))
        if not valid_sids and not valid_me:
            return

        self._prune_boundary_refs(set(valid_sids), set(valid_me))
        # Also remove any emptied single placeholder left at first_emptied
        to_del = {
            i for i, m in enumerate(self.line_meta)
            if m and m.get("kind") == "bnd" and m.get("epoch") == self._mesh_epoch
            and not set(m["sids"]).isdisjoint(set(valid_sids)) or (m and m.get("kind") == "bnd" and not m["sids"] and not m["me"])
        }
        self._delete_indices(to_del)

        if valid_sids:
            for sid in valid_sids:
                stmt = f'proj.set_boundary("{name}", sketch_edge={_edge_var(sid)})'
                self._insert_before_trailing_exports(
                    stmt,
                    {"kind": "bnd", "epoch": self._mesh_epoch, "name": name, "sids": [sid], "me": []},
                )
        elif valid_me:
            stmt = self._format_bnd_stmt(name, [], valid_me)[0]
            self._insert_before_trailing_exports(
                stmt,
                {"kind": "bnd", "epoch": self._mesh_epoch, "name": name, "sids": [], "me": valid_me},
            )

    def record_clear_boundary(self, mesh_edges: List[int], sketch_edges: List[int]):
        if not self.recording:
            return
        s_rm = set(sketch_edges)
        m_rm = set(mesh_edges)
        emptied = self._prune_boundary_refs(s_rm, m_rm)
        if emptied is not None:
            self._delete_indices({emptied})
        for e in mesh_edges:
            self._insert_before_trailing_exports(f"proj.boundary_names.pop({e}, None)")
        for sid in sketch_edges:
            if sid in self.known_edges:
                self._insert_before_trailing_exports(f"proj.sketch_boundary_names.pop({_edge_var(sid)}, None)")

    def record_export(self, kind: str, out_path: str, opts: dict):
        if not self.recording:
            return
        su = opts.get("sketch_unit", "mm")
        eu = opts.get("export_unit", "mm")
        mode = opts.get("mode", "revolve")
        layers = int(opts.get("layers", 12))
        axis = opts.get("axis", "Z")
        caps = bool(opts.get("include_caps", True))
        if mode == "2d":
            ex_args = 'mode="2d"'
        elif mode == "extrude":
            ex_args = f'mode="extrude", length={_fmt(opts.get("length", 50.0))}, layers={layers}, include_caps={caps}'
        else:
            ex_args = f'mode="revolve", angle={_fmt(opts.get("angle", 90.0))}, layers={layers}, axis="{axis}", include_caps={caps}'

        p_lit = out_path.replace("\\", "/")
        exp_key = (kind, os.path.normpath(out_path))
        to_del = {
            i for i, m in enumerate(self.line_meta)
            if m and m.get("kind") == "export" and m.get("key") == exp_key
        }
        self._delete_indices(to_del)

        self._append_line(f'proj.sketch_unit = "{su}"', {"kind": "export", "key": exp_key})
        self._append_line(f'proj.export_unit = "{eu}"', {"kind": "export", "key": exp_key})
        if kind == "geo":
            self._append_line(f'proj.export_geo(r"{p_lit}", {ex_args})', {"kind": "export", "key": exp_key})
        else:
            self._append_line(f'proj.export_fluent_msh(r"{p_lit}", {ex_args})', {"kind": "export", "key": exp_key})

    def build_script(
        self,
        sketch_unit: str = "mm",
        export_unit: str = "mm",
        json_path: Optional[str] = None,
    ) -> str:
        out = _script_header(sketch_unit, export_unit)
        out.extend(self.lines)
        if json_path:
            out.append("")
            out.append(f'proj.save_json(r"{json_path}")')
        return "\n".join(out) + "\n"


def generate_script_from_state(
    sketch,
    has_blocks: bool,
    curved_cuts: bool,
    allow_raycast: bool,
    manual_only: bool,
    user_n: Dict[int, int],
    user_grad: Dict[int, float],
    user_bias_type: Dict[int, str],
    boundary_names: Dict[int, str],
    sketch_boundary_names: Dict[int, str],
    mesh_topo,
    opts: dict,
    json_path: Optional[str] = None,
    msh_path: Optional[str] = None,
) -> str:
    """Builds a complete, clean MeshProject script from the current GUI state."""
    su = opts.get("sketch_unit", "mm")
    eu = opts.get("export_unit", "mm")
    out = _script_header(su, eu)

    pt_is_helper: Dict[int, bool] = {}
    arc_via_map: Dict[Tuple[int, int, int], int] = {}

    for pid, pt in sorted(sketch.points.items()):
        if pt.is_ctrl or pt.is_helper:
            continue
        fix_arg = ", fixed=True" if pt.fixed else ""
        out.append(f"{_pt_var(pid, False)} = proj.add_point({_fmt(pt.x)}, {_fmt(pt.y)}{fix_arg})")
        pt_is_helper[pid] = False

    real_eids: Set[int] = set()
    for eid, e in sorted(sketch.edges.items()):
        if e.construction:
            continue
        p1v = _pt_var(e.start_id, False)
        p2v = _pt_var(e.end_id, False)
        b_name = sketch_boundary_names.get(eid)
        b_arg = f', boundary="{b_name}"' if b_name else ""
        if isinstance(e, LineEdge):
            out.append(f"{_edge_var(eid)} = proj.add_line({p1v}, {p2v}{b_arg})")
        elif isinstance(e, ArcEdge):
            vp = sketch.points[e.via_id].to_tuple()
            out.append(f"{_edge_var(eid)} = proj.add_arc({p1v}, ({_fmt(vp[0])}, {_fmt(vp[1])}), {p2v}{b_arg})")
            arc_via_map[(e.start_id, e.via_id, e.end_id)] = eid
        elif isinstance(e, BSplineEdge):
            c_pts = [sketch.points[c].to_tuple() for c in e.ctrl_ids if c in sketch.points]
            c_str = "[" + ", ".join(f"({_fmt(x)}, {_fmt(y)})" for x, y in c_pts) + "]"
            ck = ", chord_knots=True" if e.knots is not None else ""
            out.append(f"{_edge_var(eid)} = proj.add_bspline({p1v}, {c_str}, {p2v}, degree={e.degree}{ck}{b_arg})")
        real_eids.add(eid)

    for pid, pt in sorted(sketch.points.items()):
        if not pt.is_helper:
            continue
        pt_is_helper[pid] = True
        if pt.bind_edge_id is not None and pt.bind_edge_id in real_eids and pt.bind_u is not None:
            out.append(f"{_pt_var(pid, True)} = proj.add_helper_on_edge({_edge_var(pt.bind_edge_id)}, {_fmt(pt.bind_u)})")
        else:
            out.append(f"{_pt_var(pid, True)} = proj.add_helper_point({_fmt(pt.x)}, {_fmt(pt.y)})")

    for eid, e in sorted(sketch.edges.items()):
        if not e.construction:
            continue
        p1v = _pt_var(e.start_id, pt_is_helper.get(e.start_id, False))
        p2v = _pt_var(e.end_id, pt_is_helper.get(e.end_id, False))
        out.append(f"{_edge_var(eid)} = proj.add_helper_line({p1v}, {p2v})")

    if sketch.constraints:
        out.append("")
        for cid, c in sorted(sketch.constraints.items()):
            stmt = _emit_constraint(cid, c, pt_is_helper, arc_via_map)
            if stmt:
                out.append(stmt)
        out.append("proj.solve()")

    if has_blocks and mesh_topo is not None:
        out.append("")
        out.append(f"proj.block(curved={curved_cuts}, raycast={allow_raycast}, manual_only={manual_only})")

        n_me = len(mesh_topo.edges)
        eff_n = {k: v for k, v in user_n.items() if k < n_me}
        eff_grad = {k: v for k, v in user_grad.items() if k < n_me}
        eff_type = {k: v for k, v in user_bias_type.items() if k < n_me}
        sol = solve_all(n_me, mesh_topo.block_sides, eff_n, eff_grad, eff_type)
        cell_sz = max(1e-9, mesh_topo.diag / 26.0)
        for e in sorted(sol["used"]):
            if sol["n"][e] is None:
                pts = mesh_topo.edges[e].samples
                e_len = sum(dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
                eff_n[e] = max(4, min(40, int(round(e_len / cell_sz))))
                sol = solve_all(n_me, mesh_topo.block_sides, eff_n, eff_grad, eff_type)

        # Emit all user-configured edges plus 1 representative per remaining strip so every strip's N is clear
        explicit_keys = set(user_n.keys()) | set(user_grad.keys())
        represented_roots = {sol["root"][ei] for ei in explicit_keys if ei < n_me}
        emit_keys = sorted(ei for ei in explicit_keys if ei < n_me)
        for ei in sorted(sol["used"]):
            r = sol["root"][ei]
            if r not in represented_roots:
                represented_roots.add(r)
                emit_keys.append(ei)
        emit_keys.sort()

        for ei in emit_keys:
            n_val = sol["n"][ei]
            if n_val is None:
                continue
            pts = mesh_topo.edges[ei].samples
            e_len = sum(dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))
            ratio = float(sol["grad"][ei])
            btype = str(sol["dist_type"][ei])
            bnd = boundary_names.get(ei, "")
            tag_info = f"{bnd}, L={_fmt(e_len)}" if bnd else f"L={_fmt(e_len)}"

            if abs(ratio - 1.0) <= 1e-6 or n_val <= 1:
                out.append(f'proj.set_edge_mesh(edge="M{ei + 1}", n={int(n_val)})  # {tag_info}')
            else:
                h_first, h_last, _ = edge_cell_stats(e_len, int(n_val), ratio, btype)
                if btype == "Bump":
                    out.append(
                        f'proj.set_edge_mesh(edge="M{ei + 1}", n={int(n_val)}, h1={_fmt(h_first)}, bias_type="Bump")  # {tag_info}'
                    )
                elif ratio < 1.0:
                    out.append(
                        f'proj.set_edge_mesh(edge="M{ei + 1}", n={int(n_val)}, h1={_fmt(h_last)}, bias_type="Progression", reverse=True)  # {tag_info}'
                    )
                else:
                    out.append(
                        f'proj.set_edge_mesh(edge="M{ei + 1}", n={int(n_val)}, h1={_fmt(h_first)}, bias_type="Progression")  # {tag_info}'
                    )

        covered_sids = set(sketch_boundary_names.keys())
        for ei, nm in sorted(boundary_names.items()):
            if not nm or ei >= len(mesh_topo.edges):
                continue
            sid = mesh_topo.edge_source[ei]
            if sid is not None and sid in covered_sids:
                continue
            out.append(f'proj.set_boundary("{nm}", edge="M{ei + 1}")')

    if json_path or msh_path:
        out.append("")
    if json_path:
        out.append(f'proj.save_json(r"{json_path}")')
    if msh_path and has_blocks:
        mode = opts.get("mode", "revolve")
        layers = int(opts.get("layers", 12))
        axis = opts.get("axis", "Z")
        caps = bool(opts.get("include_caps", True))
        if mode == "2d":
            ex_args = 'mode="2d"'
        elif mode == "extrude":
            ex_args = f'mode="extrude", length={_fmt(opts.get("length", 50.0))}, layers={layers}, include_caps={caps}'
        else:
            ex_args = f'mode="revolve", angle={_fmt(opts.get("angle", 90.0))}, layers={layers}, axis="{axis}", include_caps={caps}'
        out.append(f'proj.export_fluent_msh(r"{msh_path}", {ex_args})')

    return "\n".join(out) + "\n"
