import math
from typing import Dict, List, Optional, Set, Tuple
from sketcher.entities import ArcEdge, BSplineEdge, arc_circle_params
from sketcher.model import Sketch
from mesher.geometry import QuadBlock

BLOCK_COLORS = [
    "#cfe8ff", "#d4f5d4", "#ffe4c4", "#f3d9fa",
    "#fff3bf", "#d0ebff", "#ffd8d8", "#c5f6fa",
]

BOUNDARY_PRESET_COLORS = {
    "inlet": "#1971c2",
    "outlet": "#7048e8",
    "hub": "#0ca678",
    "shroud": "#f76707",
    "wall": "#2b8a3e",
    "sym": "#d6336c",
}

BOUNDARY_EXTRA_PALETTE = [
    "#0c8599",
    "#5c940d",
    "#9c36b5",
    "#e67700",
    "#364fc7",
    "#087f5b",
    "#a61e4d",
    "#5f3dc4",
]


def boundary_color(name: str) -> str:
    if not name:
        return "#fab005"
    key = name.strip().lower()
    if key in BOUNDARY_PRESET_COLORS:
        return BOUNDARY_PRESET_COLORS[key]
    for k, col in BOUNDARY_PRESET_COLORS.items():
        if k in key:
            return col
    h = sum((i + 1) * ord(ch) for i, ch in enumerate(key))
    return BOUNDARY_EXTRA_PALETTE[h % len(BOUNDARY_EXTRA_PALETTE)]


def _fmt_coord(v: float) -> str:
    if abs(v) < 1e-12:
        return "0"
    if abs(v) >= 100.0 or (abs(v) >= 1.0 and abs(v - round(v)) < 1e-4):
        return str(int(round(v)))
    return f"{v:.4g}"


class ViewTransform:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.zoom = 1.0
        self.ox = 0.0
        self.oy = 0.0

    def reset(self):
        self.zoom = 1.0
        self.ox = 0.0
        self.oy = 0.0

    def effective_grid_step(self, grid_step: float = 30.0) -> float:
        step = grid_step
        z = max(1e-6, self.zoom)
        for _ in range(40):
            if step * z >= 14.0:
                break
            step *= 2.0
        for _ in range(40):
            if step * z <= 80.0:
                break
            step *= 0.5
        return step

    def fit_points(self, pts: List[Tuple[float, float]], padding: float = 0.82):
        if not pts:
            self.reset()
            return
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx = 0.5 * (min_x + max_x)
        cy = 0.5 * (min_y + max_y)
        dx = max_x - min_x
        dy = max_y - min_y
        w = max(200, self.width)
        h = max(200, self.height)
        if dx < 1e-15 and dy < 1e-15:
            self.zoom = 1.0
        elif dx < 1e-15:
            self.zoom = max(1e-6, min(1e8, (h * padding) / dy))
        elif dy < 1e-15:
            self.zoom = max(1e-6, min(1e8, (w * padding) / dx))
        else:
            self.zoom = max(1e-6, min(1e8, min((w * padding) / dx, (h * padding) / dy)))
        self.ox = cx - (0.5 * w) / self.zoom
        self.oy = cy - (0.5 * h) / self.zoom

    def to_canvas(self, pt: Tuple[float, float]) -> Tuple[float, float]:
        cx = (pt[0] - self.ox) * self.zoom
        cy = self.height - (pt[1] - self.oy) * self.zoom
        return cx, cy

    def to_math(self, cx: float, cy: float) -> Tuple[float, float]:
        mx = self.ox + cx / self.zoom
        my = self.oy + (self.height - cy) / self.zoom
        return mx, my


class CanvasRenderer:
    def __init__(self, canvas, view: ViewTransform):
        self.canvas = canvas
        self.view = view
        self.dim_hitboxes: List[Tuple[float, float, float, float, int]] = []

    def draw_grid(self, grid_step: float = 30.0):
        w, h = self.view.width, self.view.height
        x0, y0 = self.view.to_math(0, h)
        x1, y1 = self.view.to_math(w, 0)

        step = self.view.effective_grid_step(grid_step)

        gx = math.floor(x0 / step) * step
        while gx <= x1:
            cx, _ = self.view.to_canvas((gx, 0))
            col = "#dee2e6" if abs(gx) < 1e-6 else "#f1f3f5"
            lw = 1.5 if abs(gx) < 1e-6 else 1.0
            self.canvas.create_line(cx, 0, cx, h, fill=col, width=lw)
            gx += step

        gy = math.floor(y0 / step) * step
        while gy <= y1:
            _, cy = self.view.to_canvas((0, gy))
            col = "#dee2e6" if abs(gy) < 1e-6 else "#f1f3f5"
            lw = 1.5 if abs(gy) < 1e-6 else 1.0
            self.canvas.create_line(0, cy, w, cy, fill=col, width=lw)
            gy += step

        ox, oy = self.view.to_canvas((0, 0))
        if -50 <= ox <= w + 50 and -50 <= oy <= h + 50:
            self.canvas.create_line(ox, oy, ox + 28, oy, fill="#e03131", width=1.8, arrow="last")
            self.canvas.create_text(ox + 35, oy, text="Z", font=("Consolas", 8, "bold"), fill="#e03131")
            self.canvas.create_line(ox, oy, ox, oy - 28, fill="#2f9e44", width=1.8, arrow="last")
            self.canvas.create_text(ox, oy - 35, text="Y", font=("Consolas", 8, "bold"), fill="#2f9e44")

    def draw_blocks(
        self,
        blocks: List[QuadBlock],
        splits: List[Tuple[float, float]],
        cuts: List[Tuple[Tuple[float, float], Tuple[float, float]]],
        show_tfi: bool = True,
        tfi_density: int = 6,
        mesh_topo=None,
        mesh_sol: Optional[dict] = None,
        boundary_names: Optional[Dict[int, str]] = None,
        highlighted_mesh_edges: Optional[Set[int]] = None,
        mesh_view_mode: bool = False,
    ):
        from mesher.transfinite import graded_params

        for idx, blk in enumerate(blocks):
            poly_pts = blk.polygon_points()
            if len(poly_pts) < 3:
                continue
            c_pts = []
            for p in poly_pts:
                cx, cy = self.view.to_canvas(p)
                c_pts.extend((cx, cy))
            color = BLOCK_COLORS[idx % len(BLOCK_COLORS)]
            self.canvas.create_polygon(c_pts, fill=color, outline="")

            if show_tfi and len(blk.edges) == 4:
                u_params = None
                v_params = None
                if mesh_topo is not None and mesh_sol is not None and idx < len(mesh_topo.block_loops):
                    loop = mesh_topo.block_loops[idx]
                    e_u, s_u = loop[0]
                    e_v, s_v = loop[1]
                    nu = mesh_sol["n"][e_u]
                    nv = mesh_sol["n"][e_v]
                    if nu is not None and nu >= 1:
                        ru = mesh_sol["grad"][e_u]
                        bu = mesh_sol["dist_type"][e_u]
                        if bu != "Bump" and s_u < 0:
                            ru = 1.0 / max(1e-5, ru)
                        u_params = graded_params(nu, ru, bu)
                    if nv is not None and nv >= 1:
                        rv = mesh_sol["grad"][e_v]
                        bv = mesh_sol["dist_type"][e_v]
                        if bv != "Bump" and s_v < 0:
                            rv = 1.0 / max(1e-5, rv)
                        v_params = graded_params(nv, rv, bv)

                u_lines, v_lines = blk.tfi_grid(nx=tfi_density, ny=tfi_density, u_params=u_params, v_params=v_params)
                for line in u_lines + v_lines:
                    coords = []
                    for p in line:
                        cx, cy = self.view.to_canvas(p)
                        coords.extend((cx, cy))
                    if len(coords) >= 4:
                        self.canvas.create_line(coords, fill="#748ffc", width=1.0)

            cx_m, cy_m = blk.centroid()
            tx, ty = self.view.to_canvas((cx_m, cy_m))
            if len(blk.edges) == 4:
                sk, _ = blk.skewness()
                label = f"B{idx+1}\nskew:{sk:.2f}"
            else:
                label = f"B{idx+1}\n({len(blk.edges)}-gon)"
            self.canvas.create_text(tx, ty, text=label, font=("Arial", 9, "bold"), fill="#212529")

        for cut in cuts:
            if hasattr(cut, "samples"):
                coords = []
                for p in cut.samples:
                    cx, cy = self.view.to_canvas(p)
                    coords.extend((cx, cy))
                if len(coords) >= 4:
                    self.canvas.create_line(coords, fill="#0b5ed7", width=2.2, dash=(6, 4))
            else:
                ax, ay = self.view.to_canvas(cut[0])
                bx, by = self.view.to_canvas(cut[1])
                self.canvas.create_line(ax, ay, bx, by, fill="#0b5ed7", width=2.2, dash=(6, 4))

        if mesh_view_mode and mesh_topo is not None and mesh_sol is not None:
            self.draw_mesh_overlay(mesh_topo, mesh_sol, boundary_names, highlighted_mesh_edges)

        for sp in splits:
            sx, sy = self.view.to_canvas(sp)
            self.canvas.create_rectangle(
                sx - 5, sy - 5, sx + 5, sy + 5, fill="#198754", outline="white", width=1.5
            )

    def draw_mesh_overlay(
        self,
        mesh_topo,
        mesh_sol: dict,
        boundary_names: Optional[Dict[int, str]] = None,
        highlighted_mesh_edges: Optional[Set[int]] = None,
    ):
        hl = highlighted_mesh_edges or set()
        bnames = boundary_names or {}

        normal_edges = [i for i in range(len(mesh_topo.edges)) if i not in hl]
        hl_edges = [i for i in range(len(mesh_topo.edges)) if i in hl]

        for e_idx in normal_edges + hl_edges:
            edge = mesh_topo.edges[e_idx]
            is_hl = e_idx in hl
            is_outer = mesh_topo.is_outer_edge(e_idx)
            bname = bnames.get(e_idx, "")

            if is_hl:
                col = "#ff0033"
                w = 5.0
                dash = ()
            elif mesh_sol["n"][e_idx] is None:
                col = "#c92a2a"
                w = 3.2
                dash = (5, 3)
            elif is_outer and bname:
                col = boundary_color(bname)
                w = 3.5
                dash = ()
            elif is_outer:
                col = "#fab005"
                w = 3.0
                dash = ()
            else:
                col = "#495057"
                w = 2.0
                dash = (5, 3)

            coords = []
            for p in edge.samples:
                cx, cy = self.view.to_canvas(p)
                coords.extend((cx, cy))
            if len(coords) >= 4:
                self.canvas.create_line(coords, fill=col, width=w, dash=dash)

            mx, my = self.view.to_canvas(mesh_topo.edge_mid[e_idx])
            n_val = mesh_sol["n"][e_idx]
            tag = f"M{e_idx+1}:{n_val}" if n_val is not None else f"M{e_idx+1}:?"
            hw = max(14, len(tag) * 3.1 + 3)
            pill_bg = "#fff0f3" if is_hl else "#ffffff"
            pill_fg = "#c92a2a" if is_hl else "#212529"
            self.canvas.create_rectangle(mx - hw, my - 7, mx + hw, my + 7, fill=pill_bg, outline=col, width=1.4 if is_hl else 1.0)
            self.canvas.create_text(mx, my, text=tag, font=("Consolas", 7, "bold"), fill=pill_fg)

    def draw_sketch(
        self,
        sketch: Sketch,
        selected_pts: Set[int],
        selected_edges: Set[int],
        show_ctrl_poly: bool = True,
        show_dims: bool = True,
        is_closed: bool = False,
        first_open_pt: Optional[int] = None,
        mesh_mode: bool = False,
    ):
        self.dim_hitboxes.clear()

        if show_ctrl_poly:
            for e in sketch.edges.values():
                if isinstance(e, BSplineEdge):
                    full_ids = [e.start_id] + e.ctrl_ids + [e.end_id]
                    coords = []
                    for pid in full_ids:
                        if pid in sketch.points:
                            cx, cy = self.view.to_canvas(sketch.points[pid].to_tuple())
                            coords.extend((cx, cy))
                    if len(coords) >= 4:
                        self.canvas.create_line(coords, fill="#adb5bd", width=1.2, dash=(3, 3))
                elif isinstance(e, ArcEdge):
                    if (
                        e.start_id not in sketch.points
                        or e.via_id not in sketch.points
                        or e.end_id not in sketch.points
                    ):
                        continue
                    p1 = sketch.points[e.start_id].to_tuple()
                    pv = sketch.points[e.via_id].to_tuple()
                    p2 = sketch.points[e.end_id].to_tuple()
                    info = arc_circle_params(p1, pv, p2)
                    if info is not None:
                        ccx, ccy = self.view.to_canvas((info[0], info[1]))
                        self.canvas.create_line(ccx - 4, ccy, ccx + 4, ccy, fill="#adb5bd", width=1.2)
                        self.canvas.create_line(ccx, ccy - 4, ccx, ccy + 4, fill="#adb5bd", width=1.2)

        if not mesh_mode:
            for eid, e in sketch.edges.items():
                pts = sketch.edge_samples(e, steps=32)
                coords = []
                for p in pts:
                    cx, cy = self.view.to_canvas(p)
                    coords.extend((cx, cy))
                if len(coords) < 4:
                    continue

                is_sel = eid in selected_edges
                if e.construction:
                    color = "#e03131" if is_sel else "#0c8599"
                    dash = (6, 4)
                    width = 3.0 if is_sel else 2.2
                else:
                    if is_sel:
                        color = "#e03131"
                    elif isinstance(e, BSplineEdge):
                        color = "#087f5b"
                    elif isinstance(e, ArcEdge):
                        color = "#5f3dc4"
                    else:
                        color = "#111111"
                    dash = ()
                    width = 3.2 if is_sel else 2.4

                self.canvas.create_line(coords, fill=color, width=width, dash=dash, smooth=False)

            if show_dims:
                self._draw_constraints(sketch)

        if show_ctrl_poly:
            for pid, pt in sketch.points.items():
                if not pt.is_ctrl:
                    continue
                px, py = self.view.to_canvas(pt.to_tuple())
                is_sel = pid in selected_pts
                fill = "#f03e3e" if is_sel else "#845ef7"
                r = 5.5 if is_sel else 4.5
                self.canvas.create_polygon(
                    px, py - r, px + r, py, px, py + r, px - r, py,
                    fill=fill, outline="white", width=1.2,
                )

        for pid, pt in sketch.points.items():
            if pt.is_ctrl:
                continue
            px, py = self.view.to_canvas(pt.to_tuple())
            is_sel = pid in selected_pts
            if pt.is_helper:
                fill = "#e03131" if is_sel else "#0c8599"
                r = 6.0 if is_sel else 5.0
                self.canvas.create_polygon(
                    px, py - r, px + r, py, px, py + r, px - r, py,
                    fill=fill, outline="white", width=1.4,
                )
                self.canvas.create_text(
                    px + 10, py - 10,
                    text=f"h{pid}({_fmt_coord(pt.x)},{_fmt_coord(pt.y)})",
                    font=("Consolas", 8),
                    fill="#0c8599",
                    anchor="w",
                )
                continue

            if is_sel:
                fill = "#e03131"
            elif not is_closed and pid == first_open_pt:
                fill = "#2b8a3e"
            elif pt.fixed:
                fill = "#1971c2"
            else:
                fill = "#d9480f"

            r = 6.0 if is_sel else (3.8 if mesh_mode else 5.0)
            self.canvas.create_oval(px - r, py - r, px + r, py + r, fill=fill, outline="white", width=1.5)
            if not mesh_mode:
                tag = f"v{pid}" + (" [F]" if pt.fixed else "")
                self.canvas.create_text(
                    px + 12, py - 11,
                    text=f"{tag}({_fmt_coord(pt.x)},{_fmt_coord(pt.y)})",
                    font=("Consolas", 8),
                    fill="#495057",
                    anchor="w",
                )

    def _draw_dim_pill(self, x: float, y: float, text: str, cid: int, color: str = "#c92a2a"):
        pad_x = max(18, len(text) * 3.8 + 6)
        pad_y = 9
        self.canvas.create_rectangle(
            x - pad_x, y - pad_y, x + pad_x, y + pad_y,
            fill="#fff9db", outline=color, width=1.0,
        )
        self.canvas.create_text(x, y, text=text, font=("Consolas", 8, "bold"), fill=color)
        self.dim_hitboxes.append((x - pad_x, y - pad_y, x + pad_x, y + pad_y, cid))

    def _draw_constraints(self, sketch: Sketch):
        for cid, c in sketch.constraints.items():
            if any(pid not in sketch.points for pid in c.points):
                continue

            if c.ctype == "fix":
                p = sketch.points[c.points[0]]
                px, py = self.view.to_canvas(p.to_tuple())
                self.canvas.create_text(px - 10, py + 11, text="🔒", font=("Arial", 8), fill="#1971c2")

            elif c.ctype in ("horizontal", "vertical"):
                p1 = sketch.points[c.points[0]].to_tuple()
                p2 = sketch.points[c.points[1]].to_tuple()
                mx, my = self.view.to_canvas((0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])))
                badge = "H" if c.ctype == "horizontal" else "V"
                self.canvas.create_rectangle(mx - 7, my - 7, mx + 7, my + 7, fill="#e7f5ff", outline="#1971c2")
                self.canvas.create_text(mx, my, text=badge, font=("Consolas", 8, "bold"), fill="#1971c2")

            elif c.ctype == "distance":
                p1 = sketch.points[c.points[0]].to_tuple()
                p2 = sketch.points[c.points[1]].to_tuple()
                c1x, c1y = self.view.to_canvas(p1)
                c2x, c2y = self.view.to_canvas(p2)
                dx, dy = c2x - c1x, c2y - c1y
                L = math.hypot(dx, dy) or 1.0
                nx, ny = -dy / L * 22.0, dx / L * 22.0
                d1x, d1y = c1x + nx, c1y + ny
                d2x, d2y = c2x + nx, c2y + ny
                self.canvas.create_line(c1x, c1y, d1x, d1y, fill="#fa5252", dash=(2, 2))
                self.canvas.create_line(c2x, c2y, d2x, d2y, fill="#fa5252", dash=(2, 2))
                self.canvas.create_line(d1x, d1y, d2x, d2y, fill="#c92a2a", width=1.2, arrow="both")
                self._draw_dim_pill(0.5 * (d1x + d2x), 0.5 * (d1y + d2y), f"{c.value:.1f}", cid)

            elif c.ctype == "h_dist":
                p1 = sketch.points[c.points[0]].to_tuple()
                p2 = sketch.points[c.points[1]].to_tuple()
                c1x, c1y = self.view.to_canvas(p1)
                c2x, c2y = self.view.to_canvas(p2)
                y_dim = min(c1y, c2y) - 24.0
                self.canvas.create_line(c1x, c1y, c1x, y_dim, fill="#fa5252", dash=(2, 2))
                self.canvas.create_line(c2x, c2y, c2x, y_dim, fill="#fa5252", dash=(2, 2))
                self.canvas.create_line(c1x, y_dim, c2x, y_dim, fill="#c92a2a", width=1.2, arrow="both")
                self._draw_dim_pill(0.5 * (c1x + c2x), y_dim, f"dx:{abs(c.value):.1f}", cid)

            elif c.ctype == "v_dist":
                p1 = sketch.points[c.points[0]].to_tuple()
                p2 = sketch.points[c.points[1]].to_tuple()
                c1x, c1y = self.view.to_canvas(p1)
                c2x, c2y = self.view.to_canvas(p2)
                x_dim = max(c1x, c2x) + 28.0
                self.canvas.create_line(c1x, c1y, x_dim, c1y, fill="#fa5252", dash=(2, 2))
                self.canvas.create_line(c2x, c2y, x_dim, c2y, fill="#fa5252", dash=(2, 2))
                self.canvas.create_line(x_dim, c1y, x_dim, c2y, fill="#c92a2a", width=1.2, arrow="both")
                self._draw_dim_pill(x_dim, 0.5 * (c1y + c2y), f"dy:{abs(c.value):.1f}", cid)

            elif c.ctype == "angle":
                pa = sketch.points[c.points[0]].to_tuple()
                pv = sketch.points[c.points[1]].to_tuple()
                pb = sketch.points[c.points[2]].to_tuple()
                vx, vy = self.view.to_canvas(pv)
                ax, ay = self.view.to_canvas(pa)
                bx, by = self.view.to_canvas(pb)
                u1 = math.atan2(ay - vy, ax - vx)
                u2 = math.atan2(by - vy, bx - vx)
                r_arc = 28.0
                mx = vx + r_arc * 1.45 * math.cos(0.5 * (u1 + u2))
                my = vy + r_arc * 1.45 * math.sin(0.5 * (u1 + u2))
                self.canvas.create_oval(vx - r_arc, vy - r_arc, vx + r_arc, vy + r_arc, outline="#f08c00", dash=(2, 2))
                self._draw_dim_pill(mx, my, f"{c.value:.1f}°", cid, color="#d9480f")

            elif c.ctype == "radius":
                ps = sketch.points[c.points[0]].to_tuple()
                pv = sketch.points[c.points[1]].to_tuple()
                pe = sketch.points[c.points[2]].to_tuple()
                info = arc_circle_params(ps, pv, pe)
                if info is not None:
                    ccx, ccy = self.view.to_canvas((info[0], info[1]))
                    pvx, pvy = self.view.to_canvas(pv)
                    self.canvas.create_line(ccx, ccy, pvx, pvy, fill="#7950f2", dash=(3, 2), arrow="last")
                    self._draw_dim_pill(0.5 * (ccx + pvx), 0.5 * (ccy + pvy), f"R{c.value:.1f}", cid, color="#5f3dc4")

            elif c.ctype == "tangent":
                pv = sketch.points[c.points[1]].to_tuple()
                vx, vy = self.view.to_canvas(pv)
                self.canvas.create_oval(vx - 9, vy - 9, vx + 9, vy + 9, outline="#0ca678", width=1.4)
                self.canvas.create_text(vx - 13, vy - 13, text="T", font=("Consolas", 8, "bold"), fill="#0ca678")

            elif c.ctype == "equal":
                p1 = sketch.points[c.points[0]].to_tuple()
                p2 = sketch.points[c.points[1]].to_tuple()
                p3 = sketch.points[c.points[2]].to_tuple()
                p4 = sketch.points[c.points[3]].to_tuple()
                for a, b in ((p1, p2), (p3, p4)):
                    mx, my = self.view.to_canvas((0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])))
                    self.canvas.create_text(mx + 8, my - 8, text="=", font=("Consolas", 9, "bold"), fill="#ae3ec9")
