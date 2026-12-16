import json
import math
import os
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Set, Tuple

from sketcher.entities import ArcEdge, BSplineEdge, arc_circle_params, chord_length_knots, effective_degree
from sketcher.model import Sketch
from mesher.block_solver import _edge_undirected_key, morph_blocks_to_sketch, solve_blocks
from mesher.geometry import (
    BoundaryEdge,
    QuadBlock,
    dist,
    flatten_edges_with_corner_map,
    point_in_poly,
    segments_properly_intersect,
)
from mesher.transfinite import (
    MeshTopology,
    edge_cell_stats,
    graded_params,
    solve_all,
    solve_n_from_h1_growth,
    solve_ratio_from_h1_n,
)
from mesher.fluent_exporter import export_direct_fluent_msh
from mesher.gmsh_exporter import (
    DEFAULT_GMSH_EXE,
    build_geo,
    clean_name,
    open_in_gmsh_gui,
)
from mesher.macro_recorder import MacroRecorder, generate_script_from_state
from gui.canvas_renderer import CanvasRenderer, ViewTransform, boundary_color
from gui.project_macro import ProjectMacroMixin

CANVAS_W = 840
CANVAS_H = 580

UNIT_TO_METERS = {
    "um": 1e-6,
    "mm": 1e-3,
    "cm": 1e-2,
    "m": 1.0,
    "in": 0.0254,
    "ft": 0.3048,
}


class BlockMeshGUI(ProjectMacroMixin):
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Meridional Sketcher + Gmsh & Fluent Block Mesher")
        self.root.minsize(1180, 690)

        self.sketch = Sketch()
        self.view = ViewTransform(CANVAS_W, CANVAS_H)
        self.current_json_path: Optional[str] = None

        self.mode = tk.StringVar(value="select")
        self.spline_mode_var = tk.StringVar(value="B-Spline (Deg 3)")

        # Selection state
        self.selected_pts: Set[int] = set()
        self.selected_edges: Set[int] = set()
        self.selected_mesh_edges: Set[int] = set()
        self.highlighted_mesh_edges: Set[int] = set()

        # In-progress drawing state
        self.poly_prev_pt_id: Optional[int] = None
        self.poly_first_pt_id: Optional[int] = None
        self.add_edge_start_pid: Optional[int] = None
        self.bspline_pts: List[Tuple[float, float]] = []
        self.bspline_start_pid: Optional[int] = None
        self.arc_pts: List[Tuple[float, float]] = []
        self.arc_start_pid: Optional[int] = None

        # Drag / Pan state
        self.dragging_pt_id: Optional[int] = None
        self.drag_moved = False
        self._xy_user_edited = False
        self._xy_user_edited = False
        self.pan_anchor: Optional[Tuple[float, float, float, float]] = None
        self.mouse_math: Optional[Tuple[float, float]] = None

        # View & Blocking options
        self.snap_grid = tk.BooleanVar(value=True)
        self.grid_step = 30.0
        self.block_cut_mode = tk.StringVar(value="Straight Blocks")
        self.allow_raycast = tk.BooleanVar(value=True)
        self.manual_blocking = tk.BooleanVar(value=False)
        self.show_dims = tk.BooleanVar(value=True)
        self.show_ctrl_poly = tk.BooleanVar(value=True)
        self.show_tfi = tk.BooleanVar(value=True)

        # Cached Block Solution
        self.cached_blocks: List[QuadBlock] = []
        self.cached_splits: List[Tuple[float, float]] = []
        self.cached_cuts: List[BoundaryEdge] = []
        self._blocks_sig = None
        self._blocks_topo_sig = None
        self._morph_ref = None
        self.last_block_ms: float = 0.0
        self._last_mesh_edge_state: List[dict] = []

        # Mesh / Boundary State
        self.mesh_topo: Optional[MeshTopology] = None
        self.mesh_sol: Optional[dict] = None
        self.user_n: Dict[int, int] = {}
        self.user_grad: Dict[int, float] = {}
        self.user_bias_type: Dict[int, str] = {}
        self.orig_edge_mesh_params: Dict[int, Tuple[int, float, str]] = {}
        self.boundary_names: Dict[int, str] = {}
        self.sketch_boundary_names: Dict[int, str] = {}

        self.m_input_mode_var = tk.StringVar(value="N + 1st Cell")
        self.m_n_var = tk.IntVar(value=10)
        self.m_bias_var = tk.StringVar(value="Progression")
        self.m_ratio_var = tk.DoubleVar(value=1.0)
        self.m_h1_var = tk.DoubleVar(value=3.0)
        self.m_no_h1_var = tk.BooleanVar(value=False)
        self.m_growth_var = tk.DoubleVar(value=1.2)
        self.m_reverse_var = tk.BooleanVar(value=False)
        self.m_symmetric_var = tk.BooleanVar(value=False)

        self.m_bnd_var = tk.StringVar(value="")
        self.m_bnd_group_var = tk.BooleanVar(value=False)
        self.m_mode_var = tk.StringVar(value="revolve")
        self.m_len_var = tk.DoubleVar(value=90.0)
        self.m_layers_var = tk.IntVar(value=12)
        self.m_axis_var = tk.StringVar(value="Z")
        self.m_caps_var = tk.BooleanVar(value=True)
        self.gmsh_exe_var = tk.StringVar(value=DEFAULT_GMSH_EXE)
        self.sketch_unit_var = tk.StringVar(value="mm")
        self.export_unit_var = tk.StringVar(value="mm")

        self._init_project_macro()
        self._build_ui()
        self.load_preset("nozzle")

    # -----------------------------------------------------------------
    # UI CONSTRUCTION
    # -----------------------------------------------------------------

    def _build_ui(self):
        tb1 = ttk.Frame(self.root, padding=(8, 6, 8, 2))
        tb1.pack(fill=tk.X)

        ttk.Label(tb1, text="Draw:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        for label, val in (
            ("Select / Drag", "select"),
            ("Polyline", "polyline"),
            ("B-Spline", "bspline"),
            ("3-Pt Arc", "arc"),
            ("Helper Pt", "add_vertex"),
            ("Helper Line", "add_edge"),
        ):
            ttk.Radiobutton(
                tb1, text=label, value=val, variable=self.mode, command=self._on_mode_change
            ).pack(side=tk.LEFT, padx=2)

        ttk.Separator(tb1, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Button(tb1, text="Undo (Ctrl+Z)", command=self.undo).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb1, text="Scale", command=self.scale_sketch_dialog).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb1, text="Clear", command=self.clear).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb1, text="Zoom to Geo", command=self.zoom_to_geo).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb1, text="Reset View", command=self.reset_view).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb1, text="Save", command=self.save_current_json).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb1, text="Save JSON", command=self.save_json).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb1, text="Load JSON", command=self.load_json).pack(side=tk.LEFT, padx=2)

        tb2 = ttk.Frame(self.root, padding=(8, 2, 8, 2))
        tb2.pack(fill=tk.X)

        ttk.Label(tb2, text="Constraints:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        for text, cmd in (
            ("Fix", lambda: self.apply_constraint("fix")),
            ("H", lambda: self.apply_constraint("horizontal")),
            ("V", lambda: self.apply_constraint("vertical")),
            ("Dist", lambda: self.apply_constraint("distance")),
            ("H-Dist", lambda: self.apply_constraint("h_dist")),
            ("V-Dist", lambda: self.apply_constraint("v_dist")),
            ("Angle", lambda: self.apply_constraint("angle")),
            ("Radius", lambda: self.apply_constraint("radius")),
            ("Tangent", lambda: self.apply_constraint("tangent")),
            ("Equal", lambda: self.apply_constraint("equal")),
            ("Coinc", lambda: self.apply_constraint("coincident")),
        ):
            ttk.Button(tb2, text=text, width=7, command=cmd).pack(side=tk.LEFT, padx=1)

        tb3 = ttk.Frame(self.root, padding=(8, 2, 8, 6))
        tb3.pack(fill=tk.X)

        ttk.Button(tb3, text="Load Preset", command=lambda: self.load_preset("nozzle")).pack(side=tk.LEFT, padx=2)
        ttk.Separator(tb3, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        ttk.Button(tb3, text="Block", command=self.run_blocking).pack(side=tk.LEFT, padx=3)
        ttk.Button(tb3, text="Reset Mesh", command=self.reset_mesh).pack(side=tk.LEFT, padx=2)
        cb_cm = ttk.Combobox(
            tb3,
            textvariable=self.block_cut_mode,
            values=("Straight Blocks", "Curved Blocks"),
            state="readonly",
            width=14,
        )
        cb_cm.pack(side=tk.LEFT, padx=2)
        cb_cm.bind("<<ComboboxSelected>>", lambda _e: self.run_blocking() if self.cached_blocks else None)

        ttk.Checkbutton(tb3, text="Ray-Cast", variable=self.allow_raycast).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(
            tb3,
            text="Manual Only",
            variable=self.manual_blocking,
            command=lambda: self.run_blocking() if self.cached_blocks else None,
        ).pack(side=tk.LEFT, padx=2)

        ttk.Checkbutton(tb3, text="Snap", variable=self.snap_grid).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(tb3, text="Dims", variable=self.show_dims, command=self.redraw).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(tb3, text="Ctrl Poly", variable=self.show_ctrl_poly, command=self.redraw).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(tb3, text="TFI Mesh", variable=self.show_tfi, command=self.redraw).pack(side=tk.LEFT, padx=2)

        self._build_project_macro_bar()
        main_pane = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        main_pane.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            main_pane, width=CANVAS_W, height=CANVAS_H, bg="white", cursor="crosshair",
            highlightthickness=1, highlightbackground="#ced4da",
        )
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.renderer = CanvasRenderer(self.canvas, self.view)

        sidebar = ttk.Frame(main_pane, width=355, padding=(8, 0, 0, 0))
        sidebar.pack(side=tk.RIGHT, fill=tk.Y)
        sidebar.pack_propagate(False)

        self.nb = ttk.Notebook(sidebar)
        self.nb.pack(fill=tk.BOTH, expand=True)
        self.nb.bind("<<NotebookTabChanged>>", lambda _e: self.redraw(refresh_lists=False))

        # =================== TAB 1: SKETCH & BLOCKS ===================
        tab1 = ttk.Frame(self.nb, padding=4)
        self.nb.add(tab1, text="Sketch & Blocks")

        sf = ttk.LabelFrame(tab1, text="Sketch Solver", padding=5)
        sf.pack(fill=tk.X, pady=(0, 5))
        self.solver_lbl = ttk.Label(sf, text="DOF: 0 | Residual: 0.000", font=("Consolas", 9))
        self.solver_lbl.pack(anchor="w")

        ef = ttk.LabelFrame(tab1, text="Vertex & Edge Tools", padding=5)
        ef.pack(fill=tk.X, pady=(0, 5))

        xy_row = ttk.Frame(ef)
        xy_row.pack(fill=tk.X, pady=2)
        ttk.Label(xy_row, text="Z(X):").pack(side=tk.LEFT)
        self.vx_var = tk.StringVar()
        self.vx_entry = ttk.Entry(xy_row, textvariable=self.vx_var, width=8)
        self.vx_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(xy_row, text="Y(R):").pack(side=tk.LEFT)
        self.vy_var = tk.StringVar()
        self.vy_entry = ttk.Entry(xy_row, textvariable=self.vy_var, width=8)
        self.vy_entry.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Button(xy_row, text="Set Z,Y", command=self.set_selected_vertex_xy).pack(side=tk.LEFT, expand=True, fill=tk.X)
        self.vx_entry.bind("<Return>", lambda _e: self.set_selected_vertex_xy())
        self.vy_entry.bind("<Return>", lambda _e: self.set_selected_vertex_xy())
        self.vx_entry.bind("<KeyRelease>", self._on_xy_key_edit)
        self.vy_entry.bind("<KeyRelease>", self._on_xy_key_edit)
        self.vx_entry.bind("<KeyRelease>", self._on_xy_key_edit)
        self.vy_entry.bind("<KeyRelease>", self._on_xy_key_edit)

        act_row = ttk.Frame(ef)
        act_row.pack(fill=tk.X, pady=(4, 2))
        ttk.Button(act_row, text="Add Pt (Z,Y)", command=self.add_exact_point).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(act_row, text="Del Vertex", command=self.delete_selected_vertex).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(act_row, text="Del Edge", command=self.delete_selected_edge).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        act_row2 = ttk.Frame(ef)
        act_row2.pack(fill=tk.X, pady=(0, 2))
        ttk.Button(act_row2, text="Helper Line (2 Pts)", command=self.add_edge_action).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(act_row2, text="Split Edge (Mid)", command=self.split_selected_edge_mid).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        lf = ttk.LabelFrame(tab1, text="Elements (Edges)", padding=5)
        lf.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        self.elem_list = tk.Listbox(lf, height=5, font=("Consolas", 9), exportselection=False)
        self.elem_list.pack(fill=tk.BOTH, expand=True)
        self.elem_list.bind("<<ListboxSelect>>", self.on_elem_select)
        self._elem_id_map: List[int] = []

        s_row = ttk.Frame(lf)
        s_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(s_row, text="Curve:").pack(side=tk.LEFT)
        ttk.Combobox(
            s_row,
            textvariable=self.spline_mode_var,
            values=(
                "Bezier (Full Deg)",
                "B-Spline (Deg 3)",
                "B-Spline (Deg 2)",
                "B-Spline (Deg 5)",
                "B-Spline (Chord)",
                "3-Deg Bezier (Split)",
            ),
            state="readonly",
            width=18,
        ).pack(side=tk.LEFT, padx=(4, 4), fill=tk.X, expand=True)
        ttk.Button(s_row, text="Convert", width=8, command=self.convert_selected_spline).pack(side=tk.LEFT)

        cf = ttk.LabelFrame(tab1, text="Constraints & Dimensions (Dbl-Click Edit)", padding=5)
        cf.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        self.con_list = tk.Listbox(cf, height=6, font=("Consolas", 9), exportselection=False)
        self.con_list.pack(fill=tk.BOTH, expand=True)
        self.con_list.bind("<Double-Button-1>", self.on_con_dbl_click)
        self._con_id_map: List[int] = []

        c_btns = ttk.Frame(cf)
        c_btns.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(c_btns, text="Edit Value", command=self.edit_selected_constraint).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(c_btns, text="Delete Constraint", command=self.delete_selected_constraint).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        bf = ttk.LabelFrame(tab1, text="Quad Block Mesh", padding=5)
        bf.pack(fill=tk.X)
        self.mesh_lbl = ttk.Label(bf, text="Click 'Block' to generate blocks.", font=("Consolas", 9), justify=tk.LEFT)
        self.mesh_lbl.pack(anchor="w")

        # =================== TAB 2: GMSH & 3D MESH ===================
        tab2 = ttk.Frame(self.nb, padding=4)
        self.nb.add(tab2, text="Gmsh & 3D Mesh")

        g_disc = ttk.LabelFrame(tab2, text="Discretization & Bias", padding=5)
        g_disc.pack(fill=tk.X, pady=(0, 5))

        d_mode = ttk.Frame(g_disc)
        d_mode.pack(fill=tk.X, pady=2)
        ttk.Label(d_mode, text="Mode:").pack(side=tk.LEFT)
        cb_im = ttk.Combobox(
            d_mode,
            textvariable=self.m_input_mode_var,
            values=("N + 1st Cell", "1st Cell + Growth"),
            state="readonly",
            width=15,
        )
        cb_im.pack(side=tk.LEFT, padx=(2, 6))
        cb_im.bind("<<ComboboxSelected>>", lambda _e: self._on_input_mode_change())
        ttk.Label(d_mode, text="Type:").pack(side=tk.LEFT)
        cb_bt = ttk.Combobox(
            d_mode, textvariable=self.m_bias_var, values=("Progression", "Bump"), state="readonly", width=11
        )
        cb_bt.pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)
        cb_bt.bind("<<ComboboxSelected>>", lambda _e: self._on_bias_type_change())

        self.d_r_h1 = ttk.Frame(g_disc)
        ttk.Label(self.d_r_h1, text="1st Cell h1:").pack(side=tk.LEFT)
        ttk.Entry(self.d_r_h1, textvariable=self.m_h1_var, width=8).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(self.d_r_h1, text="Growth:").pack(side=tk.LEFT)
        ttk.Entry(self.d_r_h1, textvariable=self.m_growth_var, width=7).pack(side=tk.LEFT, padx=2, fill=tk.X, expand=True)

        self.d_r_nh1 = ttk.Frame(g_disc)
        self.d_r_nh1.pack(fill=tk.X, pady=2)
        ttk.Label(self.d_r_nh1, text="N:").pack(side=tk.LEFT)
        ttk.Spinbox(self.d_r_nh1, from_=1, to=1000, width=5, textvariable=self.m_n_var).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(self.d_r_nh1, text="1st Cell h1:").pack(side=tk.LEFT)
        self.h1_nh1_entry = ttk.Entry(self.d_r_nh1, textvariable=self.m_h1_var, width=8)
        self.h1_nh1_entry.pack(side=tk.LEFT, padx=(2, 4), fill=tk.X, expand=True)
        ttk.Checkbutton(
            self.d_r_nh1, text="None", variable=self.m_no_h1_var, command=self._on_no_h1_toggle
        ).pack(side=tk.LEFT, padx=(2, 0))

        self.d_opts = ttk.Frame(g_disc)
        self.d_opts.pack(fill=tk.X, pady=1)
        self.rev_chk = ttk.Checkbutton(self.d_opts, text="Reverse", variable=self.m_reverse_var)
        self.rev_chk.pack(side=tk.LEFT, padx=(0, 12))
        self.sym_chk = ttk.Checkbutton(
            self.d_opts, text="Symmetric (Bump)", variable=self.m_symmetric_var, command=self._on_symmetric_toggle
        )
        self.sym_chk.pack(side=tk.LEFT)

        self.d_act = ttk.Frame(g_disc)
        self.d_act.pack(fill=tk.X, pady=2)
        ttk.Button(self.d_act, text="Apply Edge", command=self.apply_mesh_params).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(self.d_act, text="Reset Auto-N", command=self.reset_auto_n).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        self.cell_stats_lbl = ttk.Label(
            g_disc,
            text="Select an edge (M1...) to see 1st cell height.",
            font=("Consolas", 8),
            foreground="#0b5ed7",
            wraplength=325,
            justify=tk.LEFT,
        )
        self.cell_stats_lbl.pack(anchor="w", pady=(2, 0))

        g_bnd = ttk.LabelFrame(tab2, text="Boundaries", padding=5)

        b_r1 = ttk.Frame(g_bnd)
        b_r1.pack(fill=tk.X, pady=2)
        ttk.Label(b_r1, text="Name:").pack(side=tk.LEFT)
        ttk.Entry(b_r1, textvariable=self.m_bnd_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        b_pre = ttk.Frame(g_bnd)
        b_pre.pack(fill=tk.X, pady=2)
        for p_name in ("inlet", "outlet", "hub", "shroud", "wall", "sym"):
            ttk.Button(b_pre, text=p_name, width=6, command=lambda p=p_name: self.m_bnd_var.set(p)).pack(
                side=tk.LEFT, expand=True, fill=tk.X, padx=1
            )

        b_act = ttk.Frame(g_bnd)
        b_act.pack(fill=tk.X, pady=2)
        ttk.Button(b_act, text="Assign", command=self.apply_boundary_name).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(b_act, text="Clear", command=self.clear_boundary_name).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(b_act, text="Auto-Assign", command=self.auto_assign_boundaries).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        ttk.Checkbutton(
            g_bnd, text="Group split edges (by original sketch edge)", variable=self.m_bnd_group_var
        ).pack(anchor="w", pady=(1, 0))

        self.caps_chk = ttk.Checkbutton(
            g_bnd, text="Include start & end cap surfaces (disabled for 360)", variable=self.m_caps_var
        )
        self.caps_chk.pack(anchor="w", pady=2)

        self.bnd_list = tk.Listbox(g_bnd, height=3, font=("Consolas", 9), exportselection=False)
        self.bnd_list.pack(fill=tk.BOTH, expand=True, pady=(2, 0))
        self.bnd_list.bind("<<ListboxSelect>>", self.on_bnd_select)
        self._bnd_name_map: List[str] = []

        g_3d = ttk.LabelFrame(tab2, text="2D / 3D Extrude / Revolve", padding=5)

        m_r1 = ttk.Frame(g_3d)
        m_r1.pack(fill=tk.X, pady=2)
        for lbl, val in (("2D", "2d"), ("Extrude", "extrude"), ("Revolve", "revolve")):
            ttk.Radiobutton(
                m_r1, text=lbl, value=val, variable=self.m_mode_var, command=self._on_3d_mode_change
            ).pack(side=tk.LEFT, padx=4)

        m_r2 = ttk.Frame(g_3d)
        m_r2.pack(fill=tk.X, pady=2)
        self.m_len_lbl = ttk.Label(m_r2, text="Angle:")
        self.m_len_lbl.pack(side=tk.LEFT)
        ang_ent = ttk.Entry(m_r2, textvariable=self.m_len_var, width=7)
        ang_ent.pack(side=tk.LEFT, padx=(2, 6))
        ang_ent.bind("<FocusOut>", lambda _e: self._on_3d_mode_change())
        ang_ent.bind("<Return>", lambda _e: self._on_3d_mode_change())
        ttk.Label(m_r2, text="Z-Layers:").pack(side=tk.LEFT)
        ttk.Spinbox(m_r2, from_=1, to=500, width=5, textvariable=self.m_layers_var).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(m_r2, text="Axis:").pack(side=tk.LEFT)
        ttk.Combobox(
            m_r2, textvariable=self.m_axis_var, values=("Z", "Y", "X"), state="readonly", width=5
        ).pack(side=tk.LEFT)

        g_exp = ttk.LabelFrame(tab2, text="Gmsh Path & Export", padding=5)
        g_exp.pack(side=tk.BOTTOM, fill=tk.X)
        g_3d.pack(side=tk.BOTTOM, fill=tk.X, pady=(0, 5))
        g_bnd.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 5))

        gp_row = ttk.Frame(g_exp)
        gp_row.pack(fill=tk.X, pady=(0, 3))
        ttk.Label(gp_row, text="gmsh.exe:").pack(side=tk.LEFT)
        ttk.Entry(gp_row, textvariable=self.gmsh_exe_var, font=("Consolas", 8)).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
        ttk.Button(gp_row, text="...", width=3, command=self.browse_gmsh_exe).pack(side=tk.LEFT)

        u_row = ttk.Frame(g_exp)
        u_row.pack(fill=tk.X, pady=(0, 3))
        ttk.Label(u_row, text="Sketch:").pack(side=tk.LEFT)
        cb_su = ttk.Combobox(
            u_row,
            textvariable=self.sketch_unit_var,
            values=("um", "mm", "cm", "m", "in", "ft"),
            state="readonly",
            width=4,
        )
        cb_su.pack(side=tk.LEFT, padx=(2, 6))
        cb_su.bind("<<ComboboxSelected>>", lambda _e: self._on_units_change())
        ttk.Label(u_row, text="Export:").pack(side=tk.LEFT)
        cb_eu = ttk.Combobox(
            u_row,
            textvariable=self.export_unit_var,
            values=("m", "mm", "cm", "um", "in", "ft"),
            state="readonly",
            width=4,
        )
        cb_eu.pack(side=tk.LEFT, padx=(2, 6))
        cb_eu.bind("<<ComboboxSelected>>", lambda _e: self._on_units_change())
        self.unit_scale_lbl = ttk.Label(u_row, text="x1", font=("Consolas", 8), foreground="#0b5ed7")
        self.unit_scale_lbl.pack(side=tk.LEFT)

        e_btns = ttk.Frame(g_exp)
        e_btns.pack(fill=tk.X, pady=2)
        ttk.Button(e_btns, text="Export .geo", command=self.export_geo_dialog).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(e_btns, text="Open in Gmsh", command=self.open_gmsh_gui_action).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(e_btns, text="Fluent .msh", command=self.export_fluent_dialog).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        self.gmsh_status_lbl = ttk.Label(
            g_exp, text="Click mesh edges (M1, M2...) in canvas.", font=("Consolas", 8), wraplength=325, justify=tk.LEFT
        )
        self.gmsh_status_lbl.pack(anchor="w", pady=(3, 0))

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var, padding=(8, 4), font=("Consolas", 9)).pack(fill=tk.X)

        # Bindings
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.canvas.bind("<Button-1>", self.on_left_down)
        self.canvas.bind("<B1-Motion>", self.on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_left_up)
        self.canvas.bind("<Double-Button-1>", self.on_canvas_dbl_click)
        self.canvas.bind("<Button-3>", self.on_right_click)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Button-2>", self.on_pan_start)
        self.canvas.bind("<B2-Motion>", self.on_pan_drag)
        self.canvas.bind("<Shift-Button-3>", self.on_pan_start)
        self.canvas.bind("<Shift-B3-Motion>", self.on_pan_drag)
        self.canvas.bind("<MouseWheel>", self.on_mouse_wheel)
        self.canvas.bind("<Button-4>", lambda e: self.zoom_at(e.x, e.y, 1.12))
        self.canvas.bind("<Button-5>", lambda e: self.zoom_at(e.x, e.y, 1.0 / 1.12))
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-s>", lambda e: self.save_current_json())
        self.root.bind("<Control-f>", lambda e: self.zoom_to_geo())
        self.root.bind("<Escape>", lambda e: self.cancel_drawing())
        self.root.bind("<Delete>", lambda e: self.delete_selected())
        for _k in ("h", "H"):
            self.root.bind(f"<{_k}>", lambda e: self._shortcut_constraint("horizontal", e))
        for _k in ("v", "V"):
            self.root.bind(f"<{_k}>", lambda e: self._shortcut_constraint("vertical", e))
        for _k in ("c", "C"):
            self.root.bind(f"<{_k}>", lambda e: self._shortcut_constraint("coincident", e))
        for _k in ("l", "L"):
            self.root.bind(f"<{_k}>", self._shortcut_polyline)

    def _is_mesh_tab(self) -> bool:
        return self.nb.index(self.nb.select()) == 1

    def _on_3d_mode_change(self):
        m = self.m_mode_var.get()
        if m == "extrude":
            self.m_len_lbl.config(text="Len:")
            if abs(self.m_len_var.get() - 90.0) < 1e-6:
                self.m_len_var.set(50.0)
            if hasattr(self, "caps_chk"):
                self.caps_chk.state(["!disabled"])
        elif m == "revolve":
            self.m_len_lbl.config(text="Angle:")
            if abs(self.m_len_var.get() - 50.0) < 1e-6:
                self.m_len_var.set(90.0)
            if hasattr(self, "caps_chk"):
                try:
                    is_360 = abs(abs(float(self.m_len_var.get())) - 360.0) < 1e-3
                except (ValueError, tk.TclError):
                    is_360 = False
                if is_360:
                    self.m_caps_var.set(False)
                    self.caps_chk.state(["disabled"])
                else:
                    self.caps_chk.state(["!disabled"])
        else:
            self.m_len_lbl.config(text="(2D):")
            if hasattr(self, "caps_chk"):
                self.caps_chk.state(["!disabled"])

    def _shortcut_allowed(self, event=None) -> bool:
        if event is not None and (event.state & 0x0004 or event.state & 0x0008 or event.state & 0x20000):
            return False
        w = self.root.focus_get()
        if w is not None and w.winfo_class() in ("Entry", "TEntry", "Spinbox", "TSpinbox", "Text"):
            return False
        return True

    def _shortcut_constraint(self, ctype: str, event=None):
        if not self._shortcut_allowed(event):
            return
        self.apply_constraint(ctype)

    def _shortcut_polyline(self, event=None):
        if not self._shortcut_allowed(event):
            return
        self.cancel_drawing(keep_mode=True)
        self.mode.set("polyline")
        self.status_var.set("Polyline mode: click vertices (click start pt or Right-Click to finish).")

    def _on_no_h1_toggle(self):
        if not hasattr(self, "h1_nh1_entry"):
            return
        if self.m_no_h1_var.get():
            self.h1_nh1_entry.state(["disabled"])
        else:
            self.h1_nh1_entry.state(["!disabled"])

    def _on_input_mode_change(self):
        mode = self.m_input_mode_var.get()
        self.d_r_h1.pack_forget()
        self.d_r_nh1.pack_forget()
        if mode == "1st Cell + Growth":
            self.d_r_h1.pack(fill=tk.X, pady=2, before=self.d_opts)
        else:
            self.d_r_nh1.pack(fill=tk.X, pady=2, before=self.d_opts)

    def _on_bias_type_change(self):
        is_bump = (self.m_bias_var.get() == "Bump")
        self.m_symmetric_var.set(is_bump)
        if not hasattr(self, "rev_chk"):
            return
        if is_bump:
            self.m_reverse_var.set(False)
            self.rev_chk.state(["disabled"])
        else:
            self.rev_chk.state(["!disabled"])

    def _on_symmetric_toggle(self):
        is_sym = bool(self.m_symmetric_var.get())
        self.m_bias_var.set("Bump" if is_sym else "Progression")
        if hasattr(self, "rev_chk"):
            if is_sym:
                self.m_reverse_var.set(False)
                self.rev_chk.state(["disabled"])
            else:
                self.rev_chk.state(["!disabled"])

    def _export_scale(self) -> float:
        su = self.sketch_unit_var.get()
        eu = self.export_unit_var.get()
        return UNIT_TO_METERS.get(su, 1e-3) / UNIT_TO_METERS.get(eu, 1e-3)

    def _on_units_change(self):
        sc = self._export_scale()
        if hasattr(self, "unit_scale_lbl"):
            self.unit_scale_lbl.config(text=f"x{sc:g}")

    # -----------------------------------------------------------------
    # COORDINATE & HIT HELPERS
    # -----------------------------------------------------------------

    def on_canvas_resize(self, event):
        self.view.width = max(200, event.width)
        self.view.height = max(200, event.height)
        self.redraw(refresh_lists=False)

    def snap_pt(self, pt: Tuple[float, float]) -> Tuple[float, float]:
        if not self.snap_grid.get():
            return pt
        s = self.view.effective_grid_step(self.grid_step)
        return (round(pt[0] / s) * s, round(pt[1] / s) * s)

    def find_hit_point(self, cx: float, cy: float, tol_px: float = 12.0) -> Optional[int]:
        best_pid = None
        best_d = tol_px
        for pid, pt in self.sketch.points.items():
            px, py = self.view.to_canvas(pt.to_tuple())
            d = math.hypot(px - cx, py - cy)
            if d < best_d:
                best_d = d
                best_pid = pid
        return best_pid

    def find_hit_edge(self, cx: float, cy: float, tol_px: float = 9.0) -> Optional[int]:
        best_eid = None
        best_d = tol_px
        for eid, edge in self.sketch.edges.items():
            pts = self.sketch.edge_samples(edge, steps=28)
            for i in range(len(pts) - 1):
                ax, ay = self.view.to_canvas(pts[i])
                bx, by = self.view.to_canvas(pts[i + 1])
                d = self._pt_to_seg_dist(cx, cy, ax, ay, bx, by)
                if d < best_d:
                    best_d = d
                    best_eid = eid
        return best_eid

    def find_hit_mesh_edge(self, cx: float, cy: float, tol_px: float = 10.0) -> Optional[int]:
        if self.mesh_topo is None:
            return None
        best_idx = None
        best_d = tol_px
        for e_idx, edge in enumerate(self.mesh_topo.edges):
            pts = edge.samples
            for i in range(len(pts) - 1):
                ax, ay = self.view.to_canvas(pts[i])
                bx, by = self.view.to_canvas(pts[i + 1])
                d = self._pt_to_seg_dist(cx, cy, ax, ay, bx, by)
                if d < best_d:
                    best_d = d
                    best_idx = e_idx
        return best_idx

    @staticmethod
    def _pt_to_seg_dist(px, py, ax, ay, bx, by) -> float:
        vx, vy = bx - ax, by - ay
        l2 = vx * vx + vy * vy
        if l2 < 1e-9:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
        return math.hypot(px - (ax + t * vx), py - (ay + t * vy))

    def find_hit_dim(self, cx: float, cy: float) -> Optional[int]:
        for x1, y1, x2, y2, cid in self.renderer.dim_hitboxes:
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                return cid
        return None

    # -----------------------------------------------------------------
    # MOUSE / DRAWING INTERACTION
    # -----------------------------------------------------------------

    def _on_mode_change(self):
        self.cancel_drawing(keep_mode=True)

    def cancel_drawing(self, keep_mode: bool = False):
        self.poly_prev_pt_id = None
        self.poly_first_pt_id = None
        self.add_edge_start_pid = None
        self.bspline_pts.clear()
        self.bspline_start_pid = None
        self.arc_pts.clear()
        self.arc_start_pid = None
        if not keep_mode:
            self.mode.set("select")
        self.redraw()

    def _get_or_create_vertex(self, cx: float, cy: float) -> int:
        hit = self.find_hit_point(cx, cy, tol_px=14.0)
        if hit is not None and not self.sketch.points[hit].is_ctrl:
            return hit
        raw_math = self.view.to_math(cx, cy)
        tol_math = 10.0 / max(1e-6, self.view.zoom)
        split_pid = self.sketch.split_edge_near_coords(raw_math, max_dist=tol_math)
        if split_pid is not None:
            return split_pid
        mx, my = self.snap_pt(raw_math)
        return self.sketch.add_point(mx, my)

    def _get_or_create_helper_point(self, cx: float, cy: float) -> int:
        pt_tol = 6.0 if self.mode.get() == "add_vertex" else 12.0
        hit = self.find_hit_point(cx, cy, tol_px=pt_tol)
        if hit is not None and not self.sketch.points[hit].is_ctrl:
            if self.mode.get() != "add_vertex" or self.sketch.points[hit].is_helper:
                return hit
        raw_math = self.view.to_math(cx, cy)
        tol_math = 12.0 / max(1e-6, self.view.zoom)
        snapped_edge_pt = self.sketch.snap_point_to_real_edge(raw_math, max_dist=tol_math)
        if snapped_edge_pt is not None:
            return self.sketch.add_point(snapped_edge_pt[0], snapped_edge_pt[1], is_helper=True)
        mx, my = self.snap_pt(raw_math)
        return self.sketch.add_point(mx, my, is_helper=True)

    def on_left_down(self, event):
        self.canvas.focus_set()
        mode = self.mode.get()
        cx, cy = event.x, event.y

        if mode == "select":
            shift = bool(event.state & 0x0001)

            if self._is_mesh_tab() and self.mesh_topo is not None:
                hit_me = self.find_hit_mesh_edge(cx, cy)
                if hit_me is not None:
                    if shift:
                        if hit_me in self.selected_mesh_edges:
                            self.selected_mesh_edges.remove(hit_me)
                        else:
                            self.selected_mesh_edges.add(hit_me)
                    else:
                        self.selected_mesh_edges = {hit_me}
                    self.highlighted_mesh_edges = set(self.selected_mesh_edges)
                    self._sync_mesh_fields_from_selection()
                    self.redraw(refresh_lists=False)
                    return

            cid = self.find_hit_dim(cx, cy)
            if cid is not None:
                self._edit_constraint_value(cid)
                return

            hit_pt = self.find_hit_point(cx, cy)
            if hit_pt is not None:
                if shift:
                    if hit_pt in self.selected_pts:
                        self.selected_pts.remove(hit_pt)
                    else:
                        self.selected_pts.add(hit_pt)
                else:
                    if hit_pt not in self.selected_pts:
                        self.selected_pts = {hit_pt}
                        self.selected_edges.clear()
                self.dragging_pt_id = hit_pt
                self.drag_moved = False
                self.redraw()
                return

            hit_edge = self.find_hit_edge(cx, cy)
            if hit_edge is not None:
                if shift:
                    if hit_edge in self.selected_edges:
                        self.selected_edges.remove(hit_edge)
                    else:
                        self.selected_edges.add(hit_edge)
                else:
                    self.selected_edges = {hit_edge}
                    self.selected_pts.clear()
                self.redraw()
                return

            self.selected_pts.clear()
            self.selected_edges.clear()
            self.selected_mesh_edges.clear()
            self.highlighted_mesh_edges.clear()
            self.redraw()
            return

        if mode == "add_vertex":
            self.sketch.push_undo()
            pid = self._get_or_create_helper_point(cx, cy)
            self.selected_pts = {pid}
            self.selected_edges.clear()
            self.status_var.set(f"Added helper point h{pid} (sketch edges untouched). Right-Click to finish.")
            self.redraw()
            return

        if mode == "add_edge":
            if self.add_edge_start_pid is None or self.add_edge_start_pid not in self.sketch.points:
                self.sketch.push_undo()
                self.add_edge_start_pid = self._get_or_create_helper_point(cx, cy)
                self.selected_pts = {self.add_edge_start_pid}
                self.status_var.set("Helper Line: click 2nd point or sketch edge (Right-Click to finish).")
            else:
                end_pid = self._get_or_create_helper_point(cx, cy)
                if end_pid != self.add_edge_start_pid:
                    self.sketch.add_line(self.add_edge_start_pid, end_pid, construction=True)
                    self.status_var.set(
                        f"Added block helper line p{self.add_edge_start_pid}->p{end_pid} (sketch untouched)."
                    )
                self.add_edge_start_pid = None
                self.selected_pts.clear()
            self.redraw()
            return

        if mode == "polyline":
            self.sketch.push_undo()
            hit = self.find_hit_point(cx, cy, tol_px=14.0)
            if self.poly_first_pt_id is not None and hit == self.poly_first_pt_id and self.poly_prev_pt_id is not None:
                if self.poly_prev_pt_id != self.poly_first_pt_id:
                    self.sketch.add_line(self.poly_prev_pt_id, self.poly_first_pt_id)
                self.poly_prev_pt_id = None
                self.poly_first_pt_id = None
                self.mode.set("select")
                self.redraw()
                return

            pid = self._get_or_create_vertex(cx, cy)
            if self.poly_first_pt_id is None or self.poly_first_pt_id not in self.sketch.points:
                self.poly_first_pt_id = pid
            if (
                self.poly_prev_pt_id is not None
                and self.poly_prev_pt_id in self.sketch.points
                and self.poly_prev_pt_id != pid
            ):
                self.sketch.add_line(self.poly_prev_pt_id, pid)
            self.poly_prev_pt_id = pid
            self.redraw()
            return

        if mode == "bspline":
            hit = self.find_hit_point(cx, cy, tol_px=14.0)
            if not self.bspline_pts and self.bspline_start_pid is None:
                self.sketch.push_undo()
                self.bspline_start_pid = self._get_or_create_vertex(cx, cy)
                self.bspline_pts.append(self.sketch.points[self.bspline_start_pid].to_tuple())
                self.status_var.set("B-Spline: click control points, then click existing vertex/edge or Right-Click to finish.")
            else:
                raw_math = self.view.to_math(cx, cy)
                tol_math = 10.0 / max(1e-6, self.view.zoom)
                hit_edge = self.find_hit_edge(cx, cy, tol_px=9.0) if len(self.bspline_pts) >= 2 else None
                if (
                    hit is not None
                    and not self.sketch.points[hit].is_ctrl
                    and hit != self.bspline_start_pid
                    and len(self.bspline_pts) >= 2
                ):
                    ctrl = self.bspline_pts[1:]
                    self._add_bspline_with_mode(self.bspline_start_pid, ctrl, hit)
                    self.bspline_pts.clear()
                    self.bspline_start_pid = None
                    self.mode.set("select")
                elif hit_edge is not None and len(self.bspline_pts) >= 2:
                    end_pid = self.sketch.split_edge_near_coords(raw_math, max_dist=tol_math)
                    if end_pid is not None:
                        ctrl = self.bspline_pts[1:]
                        self._add_bspline_with_mode(self.bspline_start_pid, ctrl, end_pid)
                        self.bspline_pts.clear()
                        self.bspline_start_pid = None
                        self.mode.set("select")
                    else:
                        self.bspline_pts.append(self.snap_pt(raw_math))
                else:
                    self.bspline_pts.append(self.snap_pt(raw_math))
            self.redraw()
            return

        if mode == "arc":
            hit = self.find_hit_point(cx, cy, tol_px=14.0)
            if len(self.arc_pts) == 0:
                self.sketch.push_undo()
                self.arc_start_pid = self._get_or_create_vertex(cx, cy)
                self.arc_pts.append(self.sketch.points[self.arc_start_pid].to_tuple())
                self.status_var.set("3-Pt Arc: click via-point on arc.")
            elif len(self.arc_pts) == 1:
                mx, my = self.snap_pt(self.view.to_math(cx, cy))
                self.arc_pts.append((mx, my))
                self.status_var.set("3-Pt Arc: click end vertex.")
            elif len(self.arc_pts) == 2:
                if hit is not None and not self.sketch.points[hit].is_ctrl and hit != self.arc_start_pid:
                    end_pid = hit
                else:
                    end_pid = self._get_or_create_vertex(cx, cy)
                self.sketch.add_arc(self.arc_start_pid, self.arc_pts[1], end_pid)
                self.arc_pts.clear()
                self.arc_start_pid = None
                self.mode.set("select")
            self.redraw()
            return

    def on_left_drag(self, event):
        if self.mode.get() != "select" or self.dragging_pt_id is None:
            return
        pt = self.sketch.points.get(self.dragging_pt_id)
        if pt is None:
            return
        if not self.drag_moved:
            self.sketch.push_undo()
            self.drag_moved = True
        raw_math = self.view.to_math(event.x, event.y)
        if pt.is_helper:
            tol_math = 10.0 / max(1e-6, self.view.zoom)
            on_edge = self.sketch.snap_point_to_real_edge(raw_math, max_dist=tol_math)
            mx, my = on_edge if on_edge is not None else self.snap_pt(raw_math)
        else:
            mx, my = self.snap_pt(raw_math)
        if not pt.fixed:
            pt.x, pt.y = mx, my
            if pt.is_helper:
                self.sketch.rebind_helper_point(self.dragging_pt_id)
            else:
                self.sketch.solve(drag_pin=(self.dragging_pt_id, mx, my))
        self.redraw(refresh_lists=False)

    def on_left_up(self, event):
        moved_pid = self.dragging_pt_id if self.drag_moved else None
        if self.dragging_pt_id is not None and self.drag_moved:
            pt = self.sketch.points.get(self.dragging_pt_id)
            if pt is not None and pt.is_helper:
                self.sketch.rebind_helper_point(self.dragging_pt_id)
            self.sketch.solve()
            if moved_pid is not None and moved_pid in self.sketch.points:
                mp = self.sketch.points[moved_pid]
                self.macro.record_set_point(moved_pid, mp.x, mp.y)
        self.dragging_pt_id = None
        self.drag_moved = False
        if moved_pid is not None:
            self.redraw()

    def on_canvas_dbl_click(self, event):
        cid = self.find_hit_dim(event.x, event.y)
        if cid is not None:
            self._edit_constraint_value(cid)
            return
        pid = self.find_hit_point(event.x, event.y)
        if pid is not None and pid in self.sketch.points:
            pt = self.sketch.points[pid]
            res = simpledialog.askstring(
                "Exact Vertex Location",
                f"Enter exact Z, Y for v{pid}:",
                initialvalue=f"{pt.x:.6g}, {pt.y:.6g}",
                parent=self.root,
            )
            if res:
                try:
                    parts = [float(s.strip()) for s in res.replace(";", ",").split(",")]
                    if len(parts) == 2:
                        self.sketch.push_undo()
                        self.sketch.set_point_location(pid, parts[0], parts[1])
                        self.macro.record_set_point(pid, parts[0], parts[1])
                        self.selected_pts = {pid}
                        self.redraw()
                except ValueError:
                    messagebox.showerror("Invalid Input", "Please enter two numbers like: 240, 180")

    def on_right_click(self, event):
        mode = self.mode.get()
        if mode == "bspline" and len(self.bspline_pts) >= 3 and self.bspline_start_pid is not None:
            end_pt = self.bspline_pts[-1]
            ctrl = self.bspline_pts[1:-1]
            end_pid = self.sketch.add_point(end_pt[0], end_pt[1])
            self._add_bspline_with_mode(self.bspline_start_pid, ctrl, end_pid)
            self.bspline_pts.clear()
            self.bspline_start_pid = None
            self.mode.set("select")
            self.redraw()
            return
        self.cancel_drawing()

    def _bspline_params_for_mode(self, all_pts: List[Tuple[float, float]]) -> Tuple[int, Optional[List[float]]]:
        n = len(all_pts)
        smode = self.spline_mode_var.get()
        if smode == "Bezier (Full Deg)":
            return max(1, n - 1), None
        if smode == "B-Spline (Deg 2)":
            return min(2, max(1, n - 1)), None
        if smode == "B-Spline (Deg 5)":
            return min(5, max(1, n - 1)), None
        if smode == "B-Spline (Chord)":
            p = min(3, max(1, n - 1))
            return p, chord_length_knots(all_pts, p)
        return min(3, max(1, n - 1)), None

    def _add_bspline_with_mode(self, start_pid: int, ctrl_pts: List[Tuple[float, float]], end_pid: int):
        p_start = self.sketch.points[start_pid].to_tuple()
        p_end = self.sketch.points[end_pid].to_tuple()
        all_pts = [p_start] + list(ctrl_pts) + [p_end]
        deg, knots = self._bspline_params_for_mode(all_pts)
        eid = self.sketch.add_bspline(start_pid, ctrl_pts, end_pid, degree=deg, knots=knots)
        if self.spline_mode_var.get() == "3-Deg Bezier (Split)" and len(all_pts) > 4:
            self.sketch.convert_bspline_edge(eid, "3-Deg Bezier (Split)")

    def convert_selected_spline(self):
        bs_eids = [
            eid for eid in sorted(self.selected_edges)
            if eid in self.sketch.edges and isinstance(self.sketch.edges[eid], BSplineEdge)
        ]
        if not bs_eids:
            messagebox.showinfo(
                "Convert Curve",
                "Select one or more B-Spline / Bezier edges first (click on canvas or Elements list).",
                parent=self.root,
            )
            return
        target = self.spline_mode_var.get()
        self.sketch.push_undo()
        new_sel: Set[int] = set()
        for eid in bs_eids:
            new_sel.update(self.sketch.convert_bspline_edge(eid, target))
        self.macro.record_convert_spline(bs_eids, target, self.sketch)
        self.selected_edges = new_sel
        self.selected_pts.clear()
        self.redraw()
        self.status_var.set(f"Converted {len(bs_eids)} curve(s) to {target}.")

    def on_motion(self, event):
        self.mouse_math = self.snap_pt(self.view.to_math(event.x, event.y))
        if self.mode.get() in ("polyline", "bspline", "arc", "add_edge"):
            self.redraw(refresh_lists=False)
        elif self.mouse_math:
            self.status_var.set(
                f"Cursor (Z, Y): ({self.mouse_math[0]:.4g}, {self.mouse_math[1]:.4g}) {self.sketch_unit_var.get()} | Zoom: {self.view.zoom:.3g}x"
            )

    def on_pan_start(self, event):
        self.pan_anchor = (event.x, event.y, self.view.ox, self.view.oy)

    def on_pan_drag(self, event):
        if self.pan_anchor is None:
            return
        ax, ay, ox0, oy0 = self.pan_anchor
        self.view.ox = ox0 - (event.x - ax) / self.view.zoom
        self.view.oy = oy0 + (event.y - ay) / self.view.zoom
        self.redraw(refresh_lists=False)

    def on_mouse_wheel(self, event):
        factor = 1.12 if event.delta > 0 else 1.0 / 1.12
        self.zoom_at(event.x, event.y, factor)

    def zoom_at(self, cx: float, cy: float, factor: float):
        mx_before, my_before = self.view.to_math(cx, cy)
        self.view.zoom = max(1e-6, min(1e8, self.view.zoom * factor))
        mx_after, my_after = self.view.to_math(cx, cy)
        self.view.ox += mx_before - mx_after
        self.view.oy += my_before - my_after
        self.redraw(refresh_lists=False)

    def scale_sketch_dialog(self):
        if not self.sketch.points:
            messagebox.showinfo("Scale Geometry", "No geometry to scale.", parent=self.root)
            return
        res = simpledialog.askstring(
            "Scale Geometry (Origin 0,0)",
            "Enter scale factor (e.g. 0.001 for um->mm, or 0.05/540):",
            initialvalue="0.001",
            parent=self.root,
        )
        if not res:
            return
        try:
            parts = [float(p.strip()) for p in res.split("/")]
            if len(parts) == 1:
                factor = parts[0]
            elif len(parts) == 2 and abs(parts[1]) > 1e-18:
                factor = parts[0] / parts[1]
            else:
                raise ValueError
            if factor <= 0.0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Scale", "Enter a positive number or ratio like 0.001 or 50/540.", parent=self.root)
            return

        had_blocks = bool(self.cached_blocks)
        self.sketch.push_undo()
        self.sketch.scale_geometry(factor, origin=(0.0, 0.0))
        self.macro.record_scale(factor)
        if had_blocks:
            self.run_blocking(preserve_existing=True)
        else:
            self.redraw()
        self.zoom_to_geo()
        self.status_var.set(f"Scaled geometry by {factor:g}x around origin (0, 0).")

    def zoom_to_geo(self):
        pts = [pt.to_tuple() for pt in self.sketch.points.values()]
        if not pts and self.cached_blocks:
            pts = [p for b in self.cached_blocks for p in b.corners]
        if not pts:
            self.view.reset()
            self.redraw(refresh_lists=False)
            return
        self.view.fit_points(pts)
        self.redraw(refresh_lists=False)

    def reset_view(self):
        self.view.reset()
        self.redraw(refresh_lists=False)

    # -----------------------------------------------------------------
    # CONSTRAINTS, EXACT X,Y & VERTEX/EDGE TOOLS
    # -----------------------------------------------------------------

    def _selected_point_pair(self) -> Optional[Tuple[int, int]]:
        if len(self.selected_pts) == 2:
            pts = sorted(self.selected_pts)
            return pts[0], pts[1]
        if len(self.selected_edges) == 1:
            e = self.sketch.edges[next(iter(self.selected_edges))]
            return e.start_id, e.end_id
        return None

    def _shared_three_points(self) -> Optional[Tuple[int, int, int]]:
        if len(self.selected_edges) == 2:
            eids = list(self.selected_edges)
            e1, e2 = self.sketch.edges[eids[0]], self.sketch.edges[eids[1]]
            s1 = {e1.start_id, e1.end_id}
            s2 = {e2.start_id, e2.end_id}
            shared = s1 & s2
            if len(shared) == 1:
                v = next(iter(shared))

                def _neighbor_pt(e, vert):
                    if isinstance(e, BSplineEdge) and e.ctrl_ids:
                        return e.ctrl_ids[0] if e.start_id == vert else e.ctrl_ids[-1]
                    if isinstance(e, ArcEdge):
                        return e.via_id
                    return e.end_id if e.start_id == vert else e.start_id

                return (_neighbor_pt(e1, v), v, _neighbor_pt(e2, v))
        if len(self.selected_pts) == 3:
            pts = list(self.selected_pts)
            return (pts[0], pts[1], pts[2])
        return None

    def apply_constraint(self, ctype: str):
        if ctype == "fix":
            if not self.selected_pts:
                messagebox.showinfo("Fix Constraint", "Select 1 or more vertices first.")
                return
            self.sketch.push_undo()
            for pid in self.selected_pts:
                self.sketch.add_constraint("fix", [pid])
            self.sketch.solve()
            self.redraw()
            return

        if ctype in ("horizontal", "vertical"):
            pair = self._selected_point_pair()
            if pair is None:
                messagebox.showinfo("Constraint", f"Select 1 edge or 2 points for {ctype}.")
                return
            self.sketch.push_undo()
            self.sketch.add_constraint(ctype, [pair[0], pair[1]])
            self.sketch.solve()
            self.redraw()
            return

        if ctype in ("distance", "h_dist", "v_dist"):
            pair = self._selected_point_pair()
            if pair is None:
                messagebox.showinfo("Dimension", "Select 1 edge or 2 points first.")
                return
            p1 = self.sketch.points[pair[0]].to_tuple()
            p2 = self.sketch.points[pair[1]].to_tuple()
            if ctype == "distance":
                cur = dist(p1, p2)
                prompt = "Distance:"
            elif ctype == "h_dist":
                cur = p2[0] - p1[0]
                prompt = "Horizontal dZ (signed):"
            else:
                cur = p2[1] - p1[1]
                prompt = "Vertical dY (signed):"
            val = simpledialog.askfloat("Dimension Value", prompt, initialvalue=round(cur, 2), parent=self.root)
            if val is None:
                return
            self.sketch.push_undo()
            self.sketch.add_constraint(ctype, [pair[0], pair[1]], value=val)
            self.sketch.solve()
            self.redraw()
            return

        if ctype == "angle":
            tri = self._shared_three_points()
            if tri is None:
                messagebox.showinfo("Angle", "Select 2 connected edges (or 3 vertices) first.")
                return
            pa, pv, pb = [self.sketch.points[i].to_tuple() for i in tri]
            ux, uy = pa[0] - pv[0], pa[1] - pv[1]
            vx, vy = pb[0] - pv[0], pb[1] - pv[1]
            ang = math.degrees(abs(math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)))
            val = simpledialog.askfloat("Angle Constraint", "Angle (degrees):", initialvalue=round(ang, 2), minvalue=1.0, maxvalue=359.0, parent=self.root)
            if val is None:
                return
            self.sketch.push_undo()
            self.sketch.add_constraint("angle", list(tri), value=val)
            self.sketch.solve()
            self.redraw()
            return

        if ctype == "radius":
            if len(self.selected_edges) != 1:
                messagebox.showinfo("Radius", "Select 1 Arc edge first.")
                return
            e = self.sketch.edges[next(iter(self.selected_edges))]
            if not isinstance(e, ArcEdge):
                messagebox.showinfo("Radius", "Selected edge must be a 3-Pt Arc.")
                return
            info = arc_circle_params(
                self.sketch.points[e.start_id].to_tuple(),
                self.sketch.points[e.via_id].to_tuple(),
                self.sketch.points[e.end_id].to_tuple(),
            )
            cur_r = info[2] if info else 50.0
            val = simpledialog.askfloat("Arc Radius", "Radius:", initialvalue=round(cur_r, 2), minvalue=1.0, parent=self.root)
            if val is None:
                return
            self.sketch.push_undo()
            self.sketch.add_constraint("radius", [e.start_id, e.via_id, e.end_id], value=val)
            self.sketch.solve()
            self.redraw()
            return

        if ctype == "tangent":
            tri = self._shared_three_points()
            if tri is None:
                messagebox.showinfo("Tangent (G1)", "Select 2 connected edges sharing a vertex.")
                return
            self.sketch.push_undo()
            self.sketch.add_constraint("tangent", list(tri))
            self.sketch.solve()
            self.redraw()
            return

        if ctype == "equal":
            if len(self.selected_edges) != 2:
                messagebox.showinfo("Equal Length", "Shift-click to select 2 edges.")
                return
            e1, e2 = [self.sketch.edges[eid] for eid in self.selected_edges]
            self.sketch.push_undo()
            self.sketch.add_constraint("equal", [e1.start_id, e1.end_id, e2.start_id, e2.end_id])
            self.sketch.solve()
            self.redraw()
            return

        if ctype == "coincident":
            if len(self.selected_edges) == 2 and not self.selected_pts:
                e1_id, e2_id = sorted(self.selected_edges)
                self.sketch.push_undo()
                merged_eid = self.sketch.merge_edges(e1_id, e2_id)
                self.macro.record_merge("edges", e1_id, e2_id, self.sketch)
                self.selected_edges = {merged_eid} if merged_eid is not None else set()
                self.selected_pts.clear()
                self.sketch.solve()
                self.redraw()
                self.status_var.set("Merged 2 coincident edges into 1 shared edge.")
                return
            if len(self.selected_pts) == 2 and not self.selected_edges:
                p1, p2 = sorted(self.selected_pts)
                self.sketch.push_undo()
                keep = self.sketch.merge_points(p1, p2)
                self.macro.record_merge("points", p1, p2, self.sketch)
                self.selected_pts = {keep} if keep is not None else set()
                self.selected_edges.clear()
                self.sketch.solve()
                self.redraw()
                self.status_var.set("Merged 2 coincident vertices.")
                return
            if len(self.selected_pts) == 1 and len(self.selected_edges) == 1:
                pid = next(iter(self.selected_pts))
                eid = next(iter(self.selected_edges))
                self.sketch.push_undo()
                keep = self.sketch.merge_point_into_edge(pid, eid)
                self.macro.record_merge("point_edge", pid, eid, self.sketch)
                self.selected_pts = {keep} if keep is not None else set()
                self.selected_edges.clear()
                self.sketch.solve()
                self.redraw()
                self.status_var.set("Merged vertex onto edge conformally.")
                return
            messagebox.showinfo(
                "Coincident / Merge",
                "Shift-click to select:\n"
                "  • 2 Edges (merge into 1 shared edge)\n"
                "  • 2 Vertices (merge into 1 vertex)\n"
                "  • 1 Vertex + 1 Edge (snap & split conformally)",
            )

    def _on_xy_key_edit(self, event=None):
        if event is not None and event.keysym in ("Return", "KP_Enter", "Tab", "Shift_L", "Shift_R", "Control_L", "Control_R"):
            return
        self._xy_user_edited = True

    def _sync_vertex_xy_fields(self):
        if self.root.focus_get() in (self.vx_entry, self.vy_entry):
            return
        self._xy_user_edited = False
        if len(self.selected_pts) == 1:
            pid = next(iter(self.selected_pts))
            pt = self.sketch.points.get(pid)
            if pt is not None:
                self.vx_var.set(f"{pt.x:.6g}")
                self.vy_var.set(f"{pt.y:.6g}")
                return
        self.vx_var.set("")
        self.vy_var.set("")

    def set_selected_vertex_xy(self):
        if len(self.selected_pts) != 1:
            self.status_var.set("Select 1 vertex first, or click 'Add Pt (Z,Y)'.")
            return
        try:
            x = float(self.vx_var.get())
            y = float(self.vy_var.get())
        except ValueError:
            messagebox.showerror("Invalid Coordinates", "Enter numeric Z and Y values.")
            return
        self._xy_user_edited = False
        pid = next(iter(self.selected_pts))
        self.sketch.push_undo()
        self.sketch.set_point_location(pid, x, y)
        self.macro.record_set_point(pid, x, y)
        self.redraw()

    def add_exact_point(self):
        used_box = False
        if self._xy_user_edited:
            try:
                x = float(self.vx_var.get())
                y = float(self.vy_var.get())
                used_box = True
            except ValueError:
                used_box = False

        if not used_box:
            res = simpledialog.askstring(
                "Add Point at Exact Location",
                "Enter Z, Y (comma-separated, e.g. 300, 240):",
                initialvalue="",
                parent=self.root,
            )
            if not res:
                return
            try:
                parts = [float(s.strip()) for s in res.replace(";", ",").split(",")]
                if len(parts) != 2:
                    raise ValueError
                x, y = parts[0], parts[1]
            except ValueError:
                messagebox.showerror("Invalid Input", "Please enter two numbers like: 300, 240")
                return

        self._xy_user_edited = False
        self.sketch.push_undo()
        mode = self.mode.get()
        if mode == "polyline":
            pid = self.sketch.add_point(x, y)
            if self.poly_first_pt_id is None or self.poly_first_pt_id not in self.sketch.points:
                self.poly_first_pt_id = pid
            if (
                self.poly_prev_pt_id is not None
                and self.poly_prev_pt_id in self.sketch.points
                and self.poly_prev_pt_id != pid
            ):
                self.sketch.add_line(self.poly_prev_pt_id, pid)
            self.poly_prev_pt_id = pid
            self.selected_pts = {pid}
        elif mode == "bspline":
            if not self.bspline_pts and self.bspline_start_pid is None:
                self.bspline_start_pid = self.sketch.add_point(x, y)
            self.bspline_pts.append((x, y))
        elif mode == "arc":
            if len(self.arc_pts) == 0:
                self.arc_start_pid = self.sketch.add_point(x, y)
                self.arc_pts.append((x, y))
            elif len(self.arc_pts) == 1:
                self.arc_pts.append((x, y))
            elif len(self.arc_pts) == 2:
                end_pid = self.sketch.add_point(x, y)
                self.sketch.add_arc(self.arc_start_pid, self.arc_pts[1], end_pid)
                self.arc_pts.clear()
                self.arc_start_pid = None
                self.mode.set("select")
        elif mode == "add_vertex":
            tol_m = 6.0 / max(1e-6, self.view.zoom)
            snapped = self.sketch.snap_point_to_real_edge((x, y), max_dist=tol_m)
            px, py = snapped if snapped is not None else (x, y)
            pid = self.sketch.add_point(px, py, is_helper=True)
            self.selected_pts = {pid}
            self.selected_edges.clear()
        elif mode == "add_edge":
            tol_m = 6.0 / max(1e-6, self.view.zoom)
            snapped = self.sketch.snap_point_to_real_edge((x, y), max_dist=tol_m)
            px, py = snapped if snapped is not None else (x, y)
            pid = self.sketch.add_point(px, py, is_helper=True)
            if self.add_edge_start_pid is None or self.add_edge_start_pid not in self.sketch.points:
                self.add_edge_start_pid = pid
                self.selected_pts = {pid}
            else:
                if pid != self.add_edge_start_pid:
                    self.sketch.add_line(self.add_edge_start_pid, pid, construction=True)
                self.add_edge_start_pid = None
                self.selected_pts.clear()
        else:
            tol_m = 6.0 / max(1e-6, self.view.zoom)
            split_pid = self.sketch.split_edge_near_coords((x, y), max_dist=tol_m)
            pid = split_pid if split_pid is not None else self.sketch.add_point(x, y)
            self.selected_pts = {pid}
            self.selected_edges.clear()
        self.redraw()

    def add_edge_action(self):
        if len(self.selected_pts) == 2:
            pts = sorted(self.selected_pts)
            self.sketch.push_undo()
            self.sketch.add_line(pts[0], pts[1], construction=True)
            self.selected_pts.clear()
            self.redraw()
            self.status_var.set(f"Added block helper line p{pts[0]}->p{pts[1]} (sketch untouched).")
        else:
            self.cancel_drawing(keep_mode=True)
            self.mode.set("add_edge")
            self.status_var.set("Helper Line mode: click 2 points or edges to guide blocks (sketch untouched).")

    def split_selected_edge_mid(self):
        if len(self.selected_edges) >= 1:
            self.sketch.push_undo()
            new_pids = set()
            for eid in list(self.selected_edges):
                pid = self.sketch.split_edge_at_u(eid, 0.5)
                if pid is not None:
                    new_pids.add(pid)
            self.selected_edges.clear()
            self.selected_pts = new_pids
            self.redraw()
            self.status_var.set("Split selected edge(s) at midpoint.")
        else:
            self.cancel_drawing(keep_mode=True)
            self.mode.set("add_vertex")
            self.status_var.set("Add Vertex mode: click an edge to split or inside face to place helper point.")

    def _expand_mesh_edges_by_source(self, mesh_edge_indices: Set[int]) -> Set[int]:
        if self.mesh_topo is None:
            return set(mesh_edge_indices)
        out = set(mesh_edge_indices)
        sids = set()
        for e_idx in mesh_edge_indices:
            if e_idx < len(self.mesh_topo.edges) and self.mesh_topo.is_outer_edge(e_idx):
                sid = self.mesh_topo.edge_source[e_idx]
                if sid is not None:
                    sids.add(sid)
        if sids:
            for e_idx in range(len(self.mesh_topo.edges)):
                if self.mesh_topo.is_outer_edge(e_idx) and self.mesh_topo.edge_source[e_idx] in sids:
                    out.add(e_idx)
        return out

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

    def _capture_mesh_edge_state(self) -> List[dict]:
        if self.mesh_topo is None:
            return []
        saved = []
        for e_idx, edge in enumerate(self.mesh_topo.edges):
            un = self.user_n.get(e_idx)
            ug = self.user_grad.get(e_idx)
            ub = self.user_bias_type.get(e_idx)
            bn = self.boundary_names.get(e_idx)
            if un is None and ug is None and not bn:
                continue
            saved.append({
                "p_start": edge.p_start,
                "p_end": edge.p_end,
                "mid": self.mesh_topo.edge_mid[e_idx],
                "samples": list(edge.samples),
                "is_outer": self.mesh_topo.is_outer_edge(e_idx),
                "n": un,
                "grad": ug,
                "bias_type": ub,
                "bnd": bn,
            })
        return saved

    def _restore_mesh_edge_state(self, saved: List[dict]):
        if self.mesh_topo is None:
            return
        self.user_n.clear()
        self.user_grad.clear()
        self.user_bias_type.clear()
        self.orig_edge_mesh_params.clear()
        self.boundary_names.clear()

        if saved:
            edge_lens = [
                dist(e.p_start, e.p_end)
                for e in self.mesh_topo.edges
                if dist(e.p_start, e.p_end) > 1e-12 * self.mesh_topo.diag
            ]
            min_e = min(edge_lens) if edge_lens else self.mesh_topo.diag
            end_tol = max(1e-12, min(0.008 * self.mesh_topo.diag, 0.2 * min_e))
            poly_tol = max(1e-12, min(0.015 * self.mesh_topo.diag, 0.25 * min_e))

            def pt_to_poly_dist(pt, samples):
                best = 1e9
                for k in range(len(samples) - 1):
                    ax, ay = samples[k]
                    bx, by = samples[k + 1]
                    vx, vy = bx - ax, by - ay
                    l2 = vx * vx + vy * vy
                    t = max(0.0, min(1.0, ((pt[0] - ax) * vx + (pt[1] - ay) * vy) / l2)) if l2 > 1e-9 else 0.0
                    d = math.hypot(pt[0] - (ax + t * vx), pt[1] - (ay + t * vy))
                    if d < best:
                        best = d
                return best

            for e_idx, edge in enumerate(self.mesh_topo.edges):
                mid = self.mesh_topo.edge_mid[e_idx]
                is_outer = self.mesh_topo.is_outer_edge(e_idx)

                exact = None
                rev_dir = False
                for item in saved:
                    if dist(mid, item["mid"]) > end_tol:
                        continue
                    if dist(edge.p_start, item["p_start"]) <= end_tol and dist(edge.p_end, item["p_end"]) <= end_tol:
                        exact = item
                        rev_dir = False
                        break
                    if dist(edge.p_start, item["p_end"]) <= end_tol and dist(edge.p_end, item["p_start"]) <= end_tol:
                        exact = item
                        rev_dir = True
                        break

                if exact is not None:
                    if exact["n"] is not None:
                        self.user_n[e_idx] = exact["n"]
                    if exact["grad"] is not None:
                        btype = exact["bias_type"] or "Progression"
                        g = exact["grad"]
                        if rev_dir and btype != "Bump" and abs(g) > 1e-9:
                            g = 1.0 / g
                        self.user_grad[e_idx] = g
                        self.user_bias_type[e_idx] = btype
                    if is_outer and exact["bnd"]:
                        self.boundary_names[e_idx] = exact["bnd"]
                    continue

                if is_outer:
                    best_d = poly_tol
                    best_bnd = None
                    for item in saved:
                        if not item["is_outer"] or not item["bnd"]:
                            continue
                        d = pt_to_poly_dist(mid, item["samples"])
                        if d < best_d:
                            best_d = d
                            best_bnd = item["bnd"]
                    if best_bnd:
                        self.boundary_names[e_idx] = best_bnd

        self._sync_boundaries_from_sketch()

    def delete_selected_vertex(self):
        if not self.selected_pts:
            return
        self.sketch.push_undo()
        for pid in list(self.selected_pts):
            self.sketch.delete_vertex(pid)
        self.selected_pts.clear()
        self.redraw()

    def delete_selected_edge(self):
        if not self.selected_edges:
            return
        self.sketch.push_undo()
        for eid in list(self.selected_edges):
            self.sketch.delete_edge(eid)
            self.sketch_boundary_names.pop(eid, None)
        self.selected_edges.clear()
        self.redraw()

    def delete_selected(self):
        if self.root.focus_get() in (self.vx_entry, self.vy_entry):
            return
        if self.selected_edges:
            self.delete_selected_edge()
        elif self.selected_pts:
            self.delete_selected_vertex()

    def on_elem_select(self, _event):
        sel = self.elem_list.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self._elem_id_map):
            self.selected_edges = {self._elem_id_map[idx]}
            self.selected_pts.clear()
            self.redraw(refresh_lists=False)

    def on_con_dbl_click(self, _event):
        self.edit_selected_constraint()

    def edit_selected_constraint(self):
        sel = self.con_list.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self._con_id_map):
            self._edit_constraint_value(self._con_id_map[idx])

    def _edit_constraint_value(self, cid: int):
        c = self.sketch.constraints.get(cid)
        if c is None or c.ctype not in ("distance", "h_dist", "v_dist", "angle", "radius"):
            return
        val = simpledialog.askfloat(
            "Edit Dimension",
            f"New value for {c.ctype}:",
            initialvalue=round(c.value, 3),
            parent=self.root,
        )
        if val is None:
            return
        self.sketch.push_undo()
        c.value = val
        self.sketch.solve()
        self.macro.record_set_constraint(cid, val)
        self.redraw()

    def delete_selected_constraint(self):
        sel = self.con_list.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self._con_id_map):
            self.sketch.push_undo()
            self.sketch.remove_constraint(self._con_id_map[idx])
            self.sketch.solve()
            self.redraw()

    # -----------------------------------------------------------------
    # BLOCKING, GMSH MESHING & BOUNDARIES
    # -----------------------------------------------------------------

    def _sketch_signature(self):
        return (
            tuple((pid, round(p.x, 10), round(p.y, 10)) for pid, p in sorted(self.sketch.points.items())),
            tuple(
                (
                    eid,
                    e.kind,
                    e.start_id,
                    e.end_id,
                    e.construction,
                    getattr(e, "degree", 0),
                    tuple(round(k, 6) for k in (getattr(e, "knots", None) or ())),
                )
                for eid, e in sorted(self.sketch.edges.items())
            ),
        )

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

    def _capture_morph_ref(self, blocks, splits, cuts):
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
        self._morph_ref = (ref_edges, ref_pts, list(blocks), list(splits), list(cuts))

    def run_blocking(self, preserve_existing: bool = False):
        t0 = time.perf_counter()
        saved_state = self._capture_mesh_edge_state() or list(self._last_mesh_edge_state)

        if self.sketch.constraints:
            self.sketch.solve()

        regions = self.sketch.extract_planar_regions()
        self._blocks_sig = self._sketch_signature()

        if not regions:
            self.cached_blocks = []
            self.cached_splits = []
            self.cached_cuts = []
            self._blocks_topo_sig = None
            self._morph_ref = None
            self.mesh_topo = None
            self.mesh_sol = None
            self.last_block_ms = 0.0
            self.status_var.set("Open profile: close loop with >= 3 edges (or closed curve), then click 'Block'.")
            self.redraw()
            return

        face_edge_counts: Dict[Tuple, int] = {}
        for face_edges, _hole_loops in regions:
            for e in face_edges:
                uk = _edge_undirected_key(e)
                face_edge_counts[uk] = face_edge_counts.get(uk, 0) + 1
        for face_edges, _hole_loops in regions:
            for e in face_edges:
                if face_edge_counts.get(_edge_undirected_key(e), 0) > 1:
                    e.is_internal_cut = True

        curved = (self.block_cut_mode.get() == "Curved Blocks")
        manual_only = bool(self.manual_blocking.get())
        free_pts = self.sketch.free_helper_points()
        all_helper_lines = self.sketch.helper_lines_coords()
        blocks: List[QuadBlock] = []
        splits: List[Tuple[float, float]] = []
        cuts: List[BoundaryEdge] = []

        def _pt_in_or_on_face(pt, dense_poly, tol):
            if point_in_poly(pt, dense_poly):
                return True
            m = len(dense_poly)
            for k in range(m):
                ax, ay = dense_poly[k]
                bx, by = dense_poly[(k + 1) % m]
                if self._pt_to_seg_dist(pt[0], pt[1], ax, ay, bx, by) <= tol:
                    return True
            return False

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
                allow_raycast=self.allow_raycast.get(),
                curved_cuts=curved,
                helper_pts=face_helpers or None,
                helper_lines=face_hlines or None,
                manual_only=manual_only,
                hole_loops=hole_loops or None,
            )
            blocks.extend(b)
            splits.extend(sp)
            cuts.extend(ct)

        self.cached_blocks = blocks
        self.cached_splits = splits
        self.cached_cuts = cuts
        self._capture_morph_ref(blocks, splits, cuts)
        self.mesh_topo = MeshTopology(blocks)
        if saved_state or not preserve_existing:
            self._restore_mesh_edge_state(saved_state)
        else:
            self._sync_boundaries_from_sketch()
        self._last_mesh_edge_state = self._capture_mesh_edge_state()
        self.last_block_ms = (time.perf_counter() - t0) * 1000.0
        self.macro.record_block(curved=curved, raycast=self.allow_raycast.get(), manual_only=manual_only)
        self.redraw()

    def _mesh_edge_length(self, e_idx: int) -> float:
        if self.mesh_topo is None or e_idx >= len(self.mesh_topo.edges):
            return 0.0
        pts = self.mesh_topo.edges[e_idx].samples
        return sum(dist(pts[k], pts[k + 1]) for k in range(len(pts) - 1))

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

    def _ordered_mesh_chain_for_source(self, sid: int) -> List[Tuple[int, int]]:
        if self.mesh_topo is None:
            return []
        topo = self.mesh_topo
        raw_es = [
            e for e in range(len(topo.edges))
            if topo.is_outer_edge(e) and topo.edge_source[e] == sid
        ]
        if not raw_es:
            return []
        sk_edge = self.sketch.edges.get(sid)
        if sk_edge is None or sk_edge.start_id not in self.sketch.points:
            return [(e, 1) for e in raw_es]

        p_orig_start = self.sketch.points[sk_edge.start_id].to_tuple()
        if len(raw_es) == 1:
            e = raw_es[0]
            s = 1 if dist(topo.edges[e].p_start, p_orig_start) <= dist(topo.edges[e].p_end, p_orig_start) else -1
            return [(e, s)]

        deg: Dict[int, int] = {}
        inc: Dict[int, List[int]] = {}
        for e in raw_es:
            va, vb = topo.edge_v[e]
            deg[va] = deg.get(va, 0) + 1
            deg[vb] = deg.get(vb, 0) + 1
            inc.setdefault(va, []).append(e)
            inc.setdefault(vb, []).append(e)

        cand_vs = [v for v, d in deg.items() if d == 1] or list(deg.keys())
        v_cur = min(cand_vs, key=lambda v: dist(topo.verts[v], p_orig_start))
        used = set()
        chain: List[Tuple[int, int]] = []
        while len(used) < len(raw_es):
            nxt_e = None
            for e in inc.get(v_cur, []):
                if e not in used:
                    nxt_e = e
                    break
            if nxt_e is None:
                rem = [e for e in raw_es if e not in used]
                if not rem:
                    break
                nxt_e = min(
                    rem,
                    key=lambda e: min(dist(topo.edges[e].p_start, p_orig_start), dist(topo.edges[e].p_end, p_orig_start)),
                )
                va, vb = topo.edge_v[nxt_e]
                v_cur = va if dist(topo.verts[va], p_orig_start) <= dist(topo.verts[vb], p_orig_start) else vb
            used.add(nxt_e)
            va, vb = topo.edge_v[nxt_e]
            if va == v_cur:
                chain.append((nxt_e, 1))
                v_cur = vb
            else:
                chain.append((nxt_e, -1))
                v_cur = va
        return chain

    def _sync_mesh_fields_from_selection(self):
        if not self.selected_mesh_edges or self.mesh_sol is None or self.mesh_topo is None:
            return
        e = sorted(self.selected_mesh_edges)[-1]
        n = self.mesh_sol["n"][e]
        ratio = float(self.mesh_sol["grad"][e])
        btype = self.mesh_sol["dist_type"][e]
        is_rev = (btype == "Progression" and ratio < 1.0 - 1e-6)
        disp_ratio = (1.0 / ratio) if (is_rev and abs(ratio) > 1e-9) else ratio
        if n is not None:
            self.m_n_var.set(int(n))
        self.m_bias_var.set(btype)
        self.m_reverse_var.set(is_rev)
        self._on_bias_type_change()
        self.m_ratio_var.set(round(disp_ratio, 4))
        self.m_no_h1_var.set(abs(ratio - 1.0) < 1e-6)
        self._on_no_h1_toggle()
        self.m_bnd_var.set(self.boundary_names.get(e, ""))

        e_len = self._mesh_edge_length(e)
        if n is not None and e_len > 1e-9:
            h1, h_last, growth = edge_cell_stats(e_len, int(n), ratio, btype)
            disp_h1 = h_last if is_rev else h1
            disp_growth = (1.0 / growth) if (is_rev and abs(growth) > 1e-9) else growth
            self.m_h1_var.set(float(f"{disp_h1:.4g}"))
            self.m_growth_var.set(round(disp_growth, 3))
            if abs(ratio - 1.0) < 1e-6:
                msg = f"M{e+1}: L={e_len:.4g} | N={n} | Uniform (ratio=1, cell={disp_h1:.4g})"
            else:
                rev_tag = " [Rev]" if is_rev else ""
                msg = f"M{e+1}: L={e_len:.4g} | N={n} | 1st Cell Height={disp_h1:.4g}{rev_tag} | Growth={disp_growth:.3f}x ({btype})"
            self.cell_stats_lbl.config(text=msg)

    def apply_mesh_params(self):
        if self.mesh_topo is None or self.mesh_sol is None:
            return
        rows = sorted(self.selected_mesh_edges)
        if not rows:
            messagebox.showinfo("Mesh Edge", "Click mesh edge(s) (M1, M2...) on canvas first.")
            return

        imode = self.m_input_mode_var.get()
        btype = self.m_bias_var.get()
        no_h1 = (imode != "1st Cell + Growth" and bool(self.m_no_h1_var.get()))

        target_edges = set(rows)
        roots = {self.mesh_sol["root"][e] for e in target_edges}
        self._last_cleared_mesh_edges = []
        for store in (self.user_n, self.user_grad, self.user_bias_type):
            for e in list(store):
                if e not in target_edges and self.mesh_sol["root"][e] in roots:
                    if e not in self._last_cleared_mesh_edges:
                        self._last_cleared_mesh_edges.append(e)
                    del store[e]

        try:
            if imode == "1st Cell + Growth":
                h1_input = float(self.m_h1_var.get())
                growth_input = float(self.m_growth_var.get())
            else:
                n_input = max(1, int(self.m_n_var.get()))
                h1_input = 0.0 if no_h1 else float(self.m_h1_var.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("Invalid Value", "Enter valid numeric mesh parameters.")
            return

        is_rev = (btype == "Progression" and bool(self.m_reverse_var.get()))
        for ei in rows:
            e_len = self._mesh_edge_length(ei)
            if imode == "1st Cell + Growth":
                n_val, ratio = solve_n_from_h1_growth(e_len, h1_input, growth_input, btype)
                self.m_n_var.set(n_val)
            else:
                n_val = max(1, n_input)
                ratio = 1.0 if no_h1 else solve_ratio_from_h1_n(e_len, h1_input, n_val, btype)

            if not no_h1 and is_rev and abs(ratio) > 1e-9:
                ratio = 1.0 / ratio
            self.m_ratio_var.set(round(ratio if (no_h1 or not is_rev) else (1.0 / ratio), 5))

            self.user_n[ei] = n_val
            if abs(ratio - 1.0) > 1e-12:
                self.user_grad[ei] = ratio
                self.user_bias_type[ei] = btype
            else:
                self.user_grad.pop(ei, None)
                self.user_bias_type.pop(ei, None)

        self.orig_edge_mesh_params.clear()
        self._last_mesh_edge_state = self._capture_mesh_edge_state()
        try:
            rec_growth = float(self.m_growth_var.get())
        except (ValueError, tk.TclError):
            rec_growth = 1.2
        self.macro.record_set_mesh(
            rows,
            imode,
            int(self.m_n_var.get()),
            float(self.m_ratio_var.get()),
            float(h1_input),
            rec_growth,
            btype,
            (False if no_h1 else is_rev),
            cleared_edges=getattr(self, "_last_cleared_mesh_edges", None),
        )
        self.redraw()
        self._sync_mesh_fields_from_selection()

    def reset_auto_n(self):
        self.user_n.clear()
        self.user_grad.clear()
        self.user_bias_type.clear()
        self.orig_edge_mesh_params.clear()
        self.macro.record_reset_auto_n()
        self.redraw()

    def browse_gmsh_exe(self):
        path = filedialog.askopenfilename(
            title="Select gmsh.exe",
            filetypes=[("Gmsh Executable", "gmsh.exe"), ("All Files", "*.*")],
            parent=self.root,
        )
        if path:
            self.gmsh_exe_var.set(path)

    def apply_boundary_name(self):
        if not self.selected_mesh_edges:
            messagebox.showinfo("Boundary", "Click outer edge(s) on canvas first.")
            return
        nm = clean_name(self.m_bnd_var.get())
        if not nm:
            messagebox.showinfo("Boundary", "Enter a boundary name (e.g., inlet, outlet, wall).")
            return
        if self.m_bnd_group_var.get():
            targets = self._expand_mesh_edges_by_source(self.selected_mesh_edges)
        else:
            targets = set(self.selected_mesh_edges)
        outer_t = []
        affected_sids = set()
        for e in sorted(targets):
            if self.mesh_topo and not self.mesh_topo.is_outer_edge(e):
                continue
            self.boundary_names[e] = nm
            outer_t.append(e)
            if self.mesh_topo:
                sid = self.mesh_topo.edge_source[e]
                if sid is not None:
                    affected_sids.add(sid)
        if not outer_t:
            messagebox.showinfo("Boundary", "Selected edge(s) are internal. Click outer boundary edge(s) first.")
            return
        sids_t = []
        if self.mesh_topo:
            for sid in sorted(affected_sids):
                same_sid = [
                    i for i in range(len(self.mesh_topo.edges))
                    if self.mesh_topo.is_outer_edge(i) and self.mesh_topo.edge_source[i] == sid
                ]
                if same_sid and all(self.boundary_names.get(i) == nm for i in same_sid):
                    self.sketch_boundary_names[sid] = nm
                    sids_t.append(sid)
                else:
                    self.sketch_boundary_names.pop(sid, None)
        self.macro.record_boundary(nm, outer_t, sids_t)
        self.highlighted_mesh_edges = {e for e, n in self.boundary_names.items() if n == nm}
        self.redraw()

    def clear_boundary_name(self):
        if self.m_bnd_group_var.get():
            targets = self._expand_mesh_edges_by_source(self.selected_mesh_edges)
        else:
            targets = set(self.selected_mesh_edges)
        cleared_e = []
        cleared_s = []
        for e in sorted(targets):
            self.boundary_names.pop(e, None)
            cleared_e.append(e)
            if self.mesh_topo and e < len(self.mesh_topo.edge_source):
                sid = self.mesh_topo.edge_source[e]
                if sid is not None:
                    self.sketch_boundary_names.pop(sid, None)
                    if sid not in cleared_s:
                        cleared_s.append(sid)
        self.macro.record_clear_boundary(cleared_e, cleared_s)
        self.highlighted_mesh_edges = set(self.selected_mesh_edges)
        self.redraw()

    def auto_assign_boundaries(self):
        if self.mesh_topo is None:
            messagebox.showinfo("Auto-Assign", "Click 'Block' first to generate quad blocks.")
            return

        self._sync_boundaries_from_sketch()

        outer_idxs = [e for e in range(len(self.mesh_topo.edges)) if self.mesh_topo.is_outer_edge(e)]
        if not outer_idxs:
            return

        groups: Dict[int, List[int]] = {}
        for e in outer_idxs:
            sid = self.mesh_topo.edge_source[e]
            key = sid if sid is not None else (-1 - e)
            groups.setdefault(key, []).append(e)

        existing_names = {self.boundary_names.get(e, "") for e in outer_idxs}
        unnamed_keys = [k for k, es in groups.items() if not any(self.boundary_names.get(e) for e in es)]
        if not unnamed_keys:
            self.redraw()
            self.status_var.set("All outer edges synced from original sketch edges.")
            return

        group_meta = []
        for k in unnamed_keys:
            es = groups[k]
            pts = [self.mesh_topo.edges[e].p_start for e in es] + [self.mesh_topo.edges[e].p_end for e in es]
            cx = sum(self.mesh_topo.edge_mid[e][0] for e in es) / len(es)
            cy = sum(self.mesh_topo.edge_mid[e][1] for e in es) / len(es)
            is_line = all(self.mesh_topo.edges[e].kind == "line" for e in es)
            group_meta.append({
                "key": k, "es": es, "cx": cx, "cy": cy, "is_line": is_line,
                "min_x": min(p[0] for p in pts), "max_x": max(p[0] for p in pts),
                "min_y": min(p[1] for p in pts), "max_y": max(p[1] for p in pts),
            })

        inlet_g = None
        if "inlet" not in existing_names:
            line_cands = [g for g in group_meta if g["is_line"]] or group_meta
            inlet_g = min(line_cands, key=lambda g: (g["min_x"], g["min_y"]))
            for e in inlet_g["es"]:
                self.boundary_names[e] = "inlet"
            if inlet_g["key"] >= 0:
                self.sketch_boundary_names[inlet_g["key"]] = "inlet"

        outlet_g = None
        if "outlet" not in existing_names:
            rem = [g for g in group_meta if g is not inlet_g]
            if rem:
                line_cands = [g for g in rem if g["is_line"]] or rem
                if inlet_g is not None:
                    outlet_g = max(line_cands, key=lambda g: math.hypot(g["cx"] - inlet_g["cx"], g["cy"] - inlet_g["cy"]))
                else:
                    outlet_g = max(line_cands, key=lambda g: (g["max_x"], g["max_y"]))
                for e in outlet_g["es"]:
                    self.boundary_names[e] = "outlet"
                if outlet_g["key"] >= 0:
                    self.sketch_boundary_names[outlet_g["key"]] = "outlet"

        wall_groups = [g for g in group_meta if g is not inlet_g and g is not outlet_g]
        if len(wall_groups) == 2 and "hub" not in existing_names and "shroud" not in existing_names:
            wall_groups.sort(key=lambda g: (g["cy"], g["cx"]))
            for e in wall_groups[0]["es"]:
                self.boundary_names[e] = "hub"
            if wall_groups[0]["key"] >= 0:
                self.sketch_boundary_names[wall_groups[0]["key"]] = "hub"
            for e in wall_groups[1]["es"]:
                self.boundary_names[e] = "shroud"
            if wall_groups[1]["key"] >= 0:
                self.sketch_boundary_names[wall_groups[1]["key"]] = "shroud"
        else:
            for g in wall_groups:
                for e in g["es"]:
                    self.boundary_names[e] = "wall"
                if g["key"] >= 0:
                    self.sketch_boundary_names[g["key"]] = "wall"

        by_nm_e: Dict[str, List[int]] = {}
        by_nm_s: Dict[str, List[int]] = {}
        for e in outer_idxs:
            nm = self.boundary_names.get(e)
            if nm:
                by_nm_e.setdefault(nm, []).append(e)
                sid = self.mesh_topo.edge_source[e]
                if sid is not None:
                    by_nm_s.setdefault(nm, []).append(sid)
        for nm in sorted(by_nm_e):
            self.macro.record_boundary(nm, by_nm_e[nm], by_nm_s.get(nm, []))
        self.redraw()
        self.status_var.set("Auto-assigned boundary names grouped by original sketch edges.")

    def on_bnd_select(self, _event):
        sel = self.bnd_list.curselection()
        if not sel:
            return
        idx = sel[0]
        if 0 <= idx < len(self._bnd_name_map):
            nm = self._bnd_name_map[idx]
            self.m_bnd_var.set(nm)
            self.highlighted_mesh_edges = {e for e, bn in self.boundary_names.items() if bn == nm}
            self.selected_mesh_edges = set(self.highlighted_mesh_edges)
            self.redraw(refresh_lists=False)

    def _prepare_gmsh_inputs(self):
        if self.mesh_topo is None or self.mesh_sol is None:
            raise ValueError("Click 'Block' first to generate quad blocks.")
        sol = self.mesh_sol
        if sol["conflicts"]:
            raise ValueError("Resolve N conflicts:\n" + "\n".join(sol["conflicts"]))
        missing = [e + 1 for e in sorted(sol["used"]) if sol["n"][e] is None]
        if missing:
            raise ValueError("Unassigned red edges: M%s" % ", M".join(str(m) for m in missing))

        settings = [
            {
                "name": self.boundary_names.get(e, ""),
                "n": int(sol["n"][e]) if sol["n"][e] is not None else 10,
                "ratio": float(sol["grad"][e]),
                "type": str(sol["dist_type"][e]),
            }
            for e in range(len(self.mesh_topo.edges))
        ]
        mode = self.m_mode_var.get()
        ang_val = float(self.m_len_var.get())
        is_full_360 = (mode == "revolve" and abs(abs(ang_val) - 360.0) < 1e-3)
        opts = {
            "mode": mode,
            "length": ang_val,
            "angle": ang_val,
            "layers": max(1, int(self.m_layers_var.get())),
            "axis": self.m_axis_var.get(),
            "include_caps": False if is_full_360 else bool(self.m_caps_var.get()),
            "export_scale": self._export_scale(),
            "sketch_unit": self.sketch_unit_var.get(),
            "export_unit": self.export_unit_var.get(),
        }
        return settings, opts

    def export_geo_dialog(self):
        try:
            settings, opts = self._prepare_gmsh_inputs()
            geo_txt = build_geo(self.mesh_topo, settings, opts)
        except Exception as ex:
            messagebox.showerror("Export .geo", str(ex), parent=self.root)
            return

        base = clean_name(self.project_name_var.get()) or "project"
        path = filedialog.asksaveasfilename(
            defaultextension=".geo",
            initialdir=self.project_dir or os.getcwd(),
            initialfile=f"{base}.geo" if self.project_dir else None,
            filetypes=[("Gmsh Geo", "*.geo")],
            parent=self.root,
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(geo_txt)
        self.macro.record_export("geo", path, opts)
        self._update_macro_ui()
        self.gmsh_status_lbl.config(text=f"Exported ({opts['export_unit']}): {os.path.basename(path)}")

    def open_gmsh_gui_action(self):
        try:
            settings, opts = self._prepare_gmsh_inputs()
            geo_path = open_in_gmsh_gui(
                self.mesh_topo, settings, opts, gmsh_exe=self.gmsh_exe_var.get().strip()
            )
            self.gmsh_status_lbl.config(text=f"Opened Gmsh GUI ({opts['export_unit']}) with:\n{geo_path}")
        except Exception as ex:
            messagebox.showerror("Open in Gmsh", str(ex), parent=self.root)

    def export_fluent_dialog(self):
        try:
            settings, opts = self._prepare_gmsh_inputs()
        except Exception as ex:
            messagebox.showerror("Export Fluent .msh", str(ex), parent=self.root)
            return

        base = clean_name(self.project_name_var.get()) or "project"
        path = filedialog.asksaveasfilename(
            defaultextension="_fluent.msh",
            initialdir=self.project_dir or os.getcwd(),
            initialfile=f"{base}.msh" if self.project_dir else None,
            filetypes=[("ANSYS Fluent MSH", "*.msh")],
            parent=self.root,
        )
        if not path:
            return
        try:
            info = export_direct_fluent_msh(self.mesh_topo, settings, opts, path, verbose=True)
            self.macro.record_export("msh", path, opts)
            self._update_macro_ui()
            zone_str = ", ".join(f"{k}:{v}" for k, v in sorted(info["zones"].items()))
            self.gmsh_status_lbl.config(
                text=(
                    f"Fluent MSH ({opts['export_unit']}): {os.path.basename(path)} ({info['elapsed_ms']:.0f} ms)\n"
                    f"Nodes: {info['n_nodes']:,} | Cells: {info['total_cells']:,} | Faces: {info['total_faces']:,}"
                )
            )
            messagebox.showinfo(
                "Fluent Export Complete (Direct)",
                f"Wrote: {path}\n"
                f"Units: {opts['export_unit']} (scale x{opts['export_scale']:g} from {opts['sketch_unit']})\n"
                f"Dimension: {info['dim']}D (no Gmsh required)\n"
                f"Nodes: {info['n_nodes']:,} | Cells: {info['total_cells']:,} | Faces: {info['total_faces']:,}\n"
                f"Zones: {zone_str}",
                parent=self.root,
            )
        except Exception as ex:
            messagebox.showerror("Fluent Export Error", str(ex), parent=self.root)

    # -----------------------------------------------------------------
    # UNDO / CLEAR / SAVE / LOAD / PRESET
    # -----------------------------------------------------------------

    def reset_mesh(self):
        self.sketch.push_undo()
        self.sketch.reset_helpers()
        self.selected_pts = {pid for pid in self.selected_pts if pid in self.sketch.points}
        self.selected_edges = {eid for eid in self.selected_edges if eid in self.sketch.edges}
        self.selected_mesh_edges.clear()
        self.highlighted_mesh_edges.clear()
        self.cached_blocks = []
        self.cached_splits = []
        self.cached_cuts = []
        self._blocks_sig = None
        self._blocks_topo_sig = None
        self._morph_ref = None
        self.mesh_topo = None
        self.mesh_sol = None
        self._last_mesh_edge_state = []
        self.user_n.clear()
        self.user_grad.clear()
        self.user_bias_type.clear()
        self.orig_edge_mesh_params.clear()
        self.boundary_names.clear()
        self.sketch_boundary_names.clear()
        self.macro.record_reset_mesh(self.sketch)
        self.cancel_drawing(keep_mode=True)
        self.redraw()
        self.status_var.set("Reset mesh: cleared blocks, helper points/lines, and mesh settings (sketch preserved).")

    def _update_window_title(self):
        base = "Meridional Sketcher + Gmsh & Fluent Block Mesher"
        if self.current_json_path:
            self.root.title(f"{base} - {os.path.basename(self.current_json_path)}")
        else:
            self.root.title(base)

    def clear(self):
        self.sketch.push_undo()
        self.sketch.clear()
        self.current_json_path = None
        self._update_window_title()
        self.selected_pts.clear()
        self.selected_edges.clear()
        self.selected_mesh_edges.clear()
        self.highlighted_mesh_edges.clear()
        self.cached_blocks = []
        self.cached_splits = []
        self.cached_cuts = []
        self._blocks_sig = None
        self._blocks_topo_sig = None
        self._morph_ref = None
        self.mesh_topo = None
        self.mesh_sol = None
        self.user_n.clear()
        self.user_grad.clear()
        self.user_bias_type.clear()
        self.boundary_names.clear()
        self.sketch_boundary_names.clear()
        self.macro.on_clear(self.sketch)
        self.cancel_drawing(keep_mode=True)
        self.redraw()

    def undo(self):
        if self.sketch.undo():
            self.macro.undo()
            self.selected_pts.clear()
            self.selected_edges.clear()
            self.cancel_drawing(keep_mode=True)
            self.redraw()

    @staticmethod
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

    @staticmethod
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

    def _save_json_to_path(self, path: str):
        data = self.sketch.to_dict()
        data["gmsh"] = {
            "user_n": {str(k): v for k, v in self.user_n.items()},
            "user_grad": {str(k): v for k, v in self.user_grad.items()},
            "user_bias_type": {str(k): v for k, v in self.user_bias_type.items()},
            "orig_edge_mesh_params": {str(k): list(v) for k, v in self.orig_edge_mesh_params.items()},
            "boundary_names": {str(k): v for k, v in self.boundary_names.items()},
            "sketch_boundary_names": {str(k): v for k, v in self.sketch_boundary_names.items()},
            "manual_blocking": bool(self.manual_blocking.get()),
            "allow_raycast": bool(self.allow_raycast.get()),
            "block_cut_mode": self.block_cut_mode.get(),
            "mode": self.m_mode_var.get(),
            "length": float(self.m_len_var.get()),
            "layers": int(self.m_layers_var.get()),
            "axis": self.m_axis_var.get(),
            "include_caps": bool(self.m_caps_var.get()),
            "sketch_unit": self.sketch_unit_var.get(),
            "export_unit": self.export_unit_var.get(),
        }
        data["blocking"] = {
            "blocks": [[self._be_to_dict(e) for e in blk.edges] for blk in self.cached_blocks],
            "splits": [[p[0], p[1]] for p in self.cached_splits],
            "cuts": [self._be_to_dict(c) for c in self.cached_cuts],
        }
        abs_path = os.path.abspath(path)
        os.makedirs(os.path.dirname(abs_path), exist_ok=True)
        with open(abs_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        self.current_json_path = abs_path
        self._update_window_title()
        self.status_var.set(f"Saved sketch, blocks, splits & refinements to {abs_path}")

    def save_current_json(self):
        if self.current_json_path:
            self._save_json_to_path(self.current_json_path)
        else:
            self.save_json()

    def save_json(self):
        if self.current_json_path:
            init_dir = os.path.dirname(self.current_json_path)
            init_file = os.path.basename(self.current_json_path)
        else:
            base = clean_name(self.project_name_var.get()) or "project"
            init_dir = self.project_dir or os.getcwd()
            init_file = f"{base}.json" if self.project_dir else None
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            initialdir=init_dir,
            initialfile=init_file,
            filetypes=[("Sketch + Mesh JSON", "*.json")],
            parent=self.root,
        )
        if not path:
            return
        self._save_json_to_path(path)

    def load_json(self):
        path = filedialog.askopenfilename(
            initialdir=self.project_dir or os.getcwd(),
            filetypes=[("Sketch + Mesh JSON", "*.json")],
            parent=self.root,
        )
        if not path:
            return
        self._load_json_from_path(path)

    def _load_json_from_path(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.current_json_path = os.path.abspath(path)
        self._update_window_title()
        self.sketch.push_undo()
        self.sketch.from_dict(data)
        g = data.get("gmsh", {})
        if "manual_blocking" in g:
            self.manual_blocking.set(bool(g["manual_blocking"]))
        if "allow_raycast" in g:
            self.allow_raycast.set(bool(g["allow_raycast"]))
        if "block_cut_mode" in g:
            self.block_cut_mode.set(str(g["block_cut_mode"]))
        if "mode" in g:
            self.m_mode_var.set(str(g["mode"]))
        if "length" in g:
            self.m_len_var.set(float(g["length"]))
        if "layers" in g:
            self.m_layers_var.set(int(g["layers"]))
        if "axis" in g:
            self.m_axis_var.set(str(g["axis"]))
        if "include_caps" in g:
            self.m_caps_var.set(bool(g["include_caps"]))
        if "sketch_unit" in g and g["sketch_unit"] in UNIT_TO_METERS:
            self.sketch_unit_var.set(str(g["sketch_unit"]))
        if "export_unit" in g and g["export_unit"] in UNIT_TO_METERS:
            self.export_unit_var.set(str(g["export_unit"]))
        self._on_units_change()
        self._on_3d_mode_change()

        self.user_n = {int(k): int(v) for k, v in g.get("user_n", {}).items()}
        self.user_grad = {int(k): float(v) for k, v in g.get("user_grad", {}).items()}
        self.user_bias_type = {int(k): str(v) for k, v in g.get("user_bias_type", {}).items()}
        self.orig_edge_mesh_params = {
            int(k): (int(v[0]), float(v[1]), str(v[2]))
            for k, v in g.get("orig_edge_mesh_params", {}).items()
            if len(v) == 3
        }
        self.boundary_names = {int(k): str(v) for k, v in g.get("boundary_names", {}).items()}
        self.sketch_boundary_names = {int(k): str(v) for k, v in g.get("sketch_boundary_names", {}).items()}
        self.selected_pts.clear()
        self.selected_edges.clear()
        self.selected_mesh_edges.clear()
        self.highlighted_mesh_edges.clear()

        blk_data = data.get("blocking")
        if blk_data is not None:
            raw_blocks = blk_data.get("blocks", [])
            if raw_blocks:
                self.cached_blocks = [
                    QuadBlock([self._be_from_dict(ed) for ed in b_edges])
                    for b_edges in raw_blocks
                ]
                self.cached_splits = [(float(p[0]), float(p[1])) for p in blk_data.get("splits", [])]
                self.cached_cuts = [self._be_from_dict(cd) for cd in blk_data.get("cuts", [])]
                self._blocks_sig = self._sketch_signature()
                self._capture_morph_ref(self.cached_blocks, self.cached_splits, self.cached_cuts)
                self.mesh_topo = MeshTopology(self.cached_blocks)
                self._sync_boundaries_from_sketch()
                self._last_mesh_edge_state = self._capture_mesh_edge_state()
                self.redraw()
            else:
                self.cached_blocks = []
                self.cached_splits = []
                self.cached_cuts = []
                self._blocks_sig = None
                self._blocks_topo_sig = None
                self._morph_ref = None
                self.mesh_topo = None
                self.mesh_sol = None
                self._last_mesh_edge_state = []
                self.redraw()
        else:
            self.mesh_topo = None
            self._last_mesh_edge_state = []
            self.run_blocking(preserve_existing=True)
        self.zoom_to_geo()
        self.status_var.set(f"Loaded {os.path.basename(path)} (original sketch + blocks + refinements restored).")

    def load_preset(self, kind: str = "nozzle"):
        self.sketch.push_undo()
        self.sketch.clear()
        self.current_json_path = None
        self._update_window_title()
        self.selected_pts.clear()
        self.selected_edges.clear()
        self.selected_mesh_edges.clear()
        self.highlighted_mesh_edges.clear()
        self.view.reset()

        p1 = self.sketch.add_point(140, 120, fixed=True)
        p2 = self.sketch.add_point(680, 120)
        p3 = self.sketch.add_point(680, 360)
        p4 = self.sketch.add_point(140, 380)
        e_hub = self.sketch.add_line(p1, p2)
        e_out = self.sketch.add_line(p2, p3)
        e_shr = self.sketch.add_bspline(p3, [(540, 350), (420, 220), (280, 370)], p4, degree=3)
        e_in = self.sketch.add_line(p4, p1)
        self.sketch.add_constraint("fix", [p1])
        self.sketch.add_constraint("horizontal", [p1, p2])
        self.sketch.add_constraint("vertical", [p2, p3])
        self.sketch.add_constraint("vertical", [p4, p1])
        self.sketch.add_constraint("distance", [p1, p2], value=540.0)
        self.sketch.add_constraint("distance", [p2, p3], value=240.0)
        self.sketch.add_constraint("distance", [p4, p1], value=260.0)

        self.sketch.solve()
        self.user_n = {}
        self.user_grad = {}
        self.user_bias_type = {}
        self.boundary_names = {}
        self.sketch_boundary_names = {
            e_hub: "hub",
            e_out: "outlet",
            e_shr: "shroud",
            e_in: "inlet",
        }
        self.mesh_topo = None
        self.run_blocking()

        if self.mesh_topo is not None:
            for e_idx, edge in enumerate(self.mesh_topo.edges):
                if self.mesh_topo.is_outer_edge(e_idx) and edge.source_id == e_out:
                    self.user_grad[e_idx] = 0.35
                    self.user_bias_type[e_idx] = "Bump"
            self.redraw()
        self.zoom_to_geo()

    # -----------------------------------------------------------------
    # RENDERING & LIST REFRESH
    # -----------------------------------------------------------------

    def _refresh_lists(self):
        self.elem_list.delete(0, tk.END)
        self._elem_id_map.clear()
        for eid, e in self.sketch.edges.items():
            length = self.sketch.edge_length(e)
            if isinstance(e, BSplineEdge):
                n_tot = len(e.ctrl_ids) + 2
                if e.knots is None and e.degree >= n_tot - 1 and n_tot >= 3:
                    kind_lbl = "Bezier"
                elif e.knots is not None:
                    kind_lbl = "BSpline(chord)"
                else:
                    kind_lbl = "BSpline"
                desc = f"E{eid}: {kind_lbl}(deg={e.degree}, pts={n_tot}) L={length:.1f}"
            elif isinstance(e, ArcEdge):
                info = arc_circle_params(
                    self.sketch.points[e.start_id].to_tuple(),
                    self.sketch.points[e.via_id].to_tuple(),
                    self.sketch.points[e.end_id].to_tuple(),
                )
                r_txt = f"R={info[2]:.1f}" if info else "collinear"
                desc = f"E{eid}: Arc({r_txt}) L={length:.1f}"
            else:
                prefix = f"H{eid} [Helper]" if e.construction else f"E{eid}"
                desc = f"{prefix}: Line(p{e.start_id}->p{e.end_id}) L={length:.1f}" if e.construction else f"E{eid}: Line(v{e.start_id}->v{e.end_id}) L={length:.1f}"
            self.elem_list.insert(tk.END, desc)
            self._elem_id_map.append(eid)
            if eid in self.selected_edges:
                self.elem_list.selection_set(tk.END)

        self.con_list.delete(0, tk.END)
        self._con_id_map.clear()
        for cid, c in self.sketch.constraints.items():
            pts_txt = ",".join(f"v{p}" for p in c.points)
            val_txt = f" = {c.value:.2f}" if c.ctype in ("distance", "h_dist", "v_dist", "angle", "radius") else ""
            self.con_list.insert(tk.END, f"C{cid}: {c.ctype}({pts_txt}){val_txt}")
            self._con_id_map.append(cid)

        self.bnd_list.delete(0, tk.END)
        self._bnd_name_map.clear()
        groups: Dict[str, List[int]] = {}
        for e_idx, nm in self.boundary_names.items():
            if nm and (self.mesh_topo is None or e_idx < len(self.mesh_topo.edges)):
                groups.setdefault(nm, []).append(e_idx + 1)
        for nm in sorted(groups):
            es = sorted(groups[nm])
            self.bnd_list.insert(tk.END, f"{nm}: M{es} ({len(es)})")
            self.bnd_list.itemconfig(tk.END, fg=boundary_color(nm))
            self._bnd_name_map.append(nm)

    def redraw(self, refresh_lists: bool = True):
        self.canvas.delete("all")
        self.renderer.draw_grid(self.grid_step)

        conv, max_res, dof = self.sketch.solve() if self.sketch.constraints else (True, 0.0, len(self.sketch.points) * 2)
        self.solver_lbl.config(
            text=f"DOF: {dof} | Max Res: {max_res:.4f} | {'OK' if conv else 'Over/Unresolved'}"
        )

        cur_sig = self._sketch_signature()
        if self._blocks_sig is not None and cur_sig != self._blocks_sig:
            cur_topo = self._sketch_topo_signature()
            if (
                self._morph_ref is not None
                and self._blocks_topo_sig is not None
                and cur_topo == self._blocks_topo_sig
                and self.cached_blocks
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
                self.cached_blocks = mb
                self.cached_splits = msp
                self.cached_cuts = mct
                self._blocks_sig = cur_sig
                self.mesh_topo = MeshTopology(mb)
                self._last_mesh_edge_state = self._capture_mesh_edge_state()
            else:
                if self.mesh_topo is not None:
                    self._last_mesh_edge_state = self._capture_mesh_edge_state()
                self.cached_blocks = []
                self.cached_splits = []
                self.cached_cuts = []
                self._blocks_topo_sig = None
                self._morph_ref = None
                self.mesh_topo = None
                self.mesh_sol = None

        is_closed = bool(self.cached_blocks)

        if self.cached_blocks and self.mesh_topo is not None:
            n_me = len(self.mesh_topo.edges)
            self.user_n = {k: v for k, v in self.user_n.items() if k < n_me}
            self.user_grad = {k: v for k, v in self.user_grad.items() if k < n_me}
            self.user_bias_type = {k: v for k, v in self.user_bias_type.items() if k < n_me}
            self.boundary_names = {k: v for k, v in self.boundary_names.items() if k < n_me and self.mesh_topo.is_outer_edge(k)}

            eff_n, eff_grad, eff_type = self._compute_effective_mesh_inputs(self.mesh_topo)
            self.mesh_sol = solve_all(
                n_me,
                self.mesh_topo.block_sides,
                eff_n,
                eff_grad,
                eff_type,
            )

            self.renderer.draw_blocks(
                self.cached_blocks,
                self.cached_splits,
                self.cached_cuts,
                show_tfi=self.show_tfi.get(),
                tfi_density=8,
                mesh_topo=self.mesh_topo,
                mesh_sol=self.mesh_sol,
                boundary_names=self.boundary_names,
                highlighted_mesh_edges=self.highlighted_mesh_edges,
                mesh_view_mode=False,
            )
            skews = [b.skewness()[0] for b in self.cached_blocks if len(b.edges) == 4]
            worst_sk = max(skews) if skews else 0.0
            avg_sk = sum(skews) / len(skews) if skews else 0.0
            mode_lbl = "Manual" if self.manual_blocking.get() else self.block_cut_mode.get()
            self.mesh_lbl.config(
                text=(
                    f"Splits: {len(self.cached_splits)} | {mode_lbl} | {self.last_block_ms:.1f} ms\n"
                    f"Quad Blocks:  {len(self.cached_blocks)} | Mesh Edges: {n_me}\n"
                    f"Worst Skew:  {worst_sk:.3f} | Avg: {avg_sk:.3f}"
                )
            )

            missing = sum(1 for e in sorted(self.mesh_sol["used"]) if self.mesh_sol["n"][e] is None)
            if self.mesh_sol["conflicts"]:
                self.gmsh_status_lbl.config(text="CONFLICT: " + " | ".join(self.mesh_sol["conflicts"]))
            elif missing:
                self.gmsh_status_lbl.config(text=f"{missing} edge(s) unassigned (RED).")
            else:
                self.gmsh_status_lbl.config(text="All block edges assigned & consistent. Ready to export!")
        else:
            self.mesh_sol = None
            self.mesh_lbl.config(text="Click 'Block' to generate quad blocks.")
            self.gmsh_status_lbl.config(text="Click 'Block' first to configure Gmsh / Fluent mesh.")

        self.renderer.draw_sketch(
            self.sketch,
            selected_pts=self.selected_pts,
            selected_edges=self.selected_edges,
            show_ctrl_poly=self.show_ctrl_poly.get(),
            show_dims=self.show_dims.get(),
            is_closed=is_closed,
            first_open_pt=self.poly_first_pt_id,
            mesh_mode=self._is_mesh_tab(),
        )

        if self._is_mesh_tab() and self.cached_blocks and self.mesh_topo is not None and self.mesh_sol is not None:
            self.renderer.draw_mesh_overlay(
                self.mesh_topo,
                self.mesh_sol,
                boundary_names=self.boundary_names,
                highlighted_mesh_edges=self.highlighted_mesh_edges,
            )

        if self.mouse_math is not None:
            mx, my = self.view.to_canvas(self.mouse_math)
            mode = self.mode.get()
            if mode == "polyline" and self.poly_prev_pt_id in self.sketch.points:
                px, py = self.view.to_canvas(self.sketch.points[self.poly_prev_pt_id].to_tuple())
                self.canvas.create_line(px, py, mx, my, fill="#868e96", dash=(4, 4), width=1.8)
            elif mode == "add_edge" and self.add_edge_start_pid in self.sketch.points:
                px, py = self.view.to_canvas(self.sketch.points[self.add_edge_start_pid].to_tuple())
                self.canvas.create_line(px, py, mx, my, fill="#0b5ed7", dash=(4, 4), width=2.0)
            elif mode == "bspline" and self.bspline_pts:
                from sketcher.entities import sample_bspline
                preview_ctrl = self.bspline_pts + [self.mouse_math]
                cp_c = []
                for p in preview_ctrl:
                    x, y = self.view.to_canvas(p)
                    cp_c.extend((x, y))
                self.canvas.create_line(cp_c, fill="#adb5bd", dash=(3, 3))
                p_deg, p_knots = self._bspline_params_for_mode(preview_ctrl)
                curve_pts = sample_bspline(preview_ctrl, degree=p_deg, knots=p_knots, steps=28)
                cc = []
                for p in curve_pts:
                    x, y = self.view.to_canvas(p)
                    cc.extend((x, y))
                if len(cc) >= 4:
                    self.canvas.create_line(cc, fill="#087f5b", width=2.0, dash=(4, 2))
            elif mode == "arc" and self.arc_pts:
                from sketcher.entities import sample_arc
                if len(self.arc_pts) == 1:
                    ax, ay = self.view.to_canvas(self.arc_pts[0])
                    self.canvas.create_line(ax, ay, mx, my, fill="#7950f2", dash=(4, 4))
                elif len(self.arc_pts) == 2:
                    pts = sample_arc(self.arc_pts[0], self.arc_pts[1], self.mouse_math, steps=24)
                    cc = []
                    for p in pts:
                        x, y = self.view.to_canvas(p)
                        cc.extend((x, y))
                    self.canvas.create_line(cc, fill="#5f3dc4", width=2.0, dash=(4, 2))

        if refresh_lists and self.dragging_pt_id is None:
            self.macro.sync_sketch(self.sketch)
        self._update_macro_ui()
        if refresh_lists:
            self._refresh_lists()
        self._sync_vertex_xy_fields()
