# AutoHexMesher (V6)

**Parametric 2D Meridional Sketcher, Automatic Quad Block Mesher, Macro Recorder, and Structured 2D/3D ANSYS Fluent & Gmsh Exporter**

AutoHexMesher lets you build fully constrained parametric 2D sketches (lines, 3-point arcs, NURBS/B-splines, Bézier curves, and nested holes), decompose them into conformal structured quad blocks, configure boundary-layer cell sizing (`N`, progression ratio, first cell height `h1`, growth rate, symmetric bump), record clean Python macros, replicate periodic units with the mesh intact, and export directly to **ANSYS Fluent `.msh`** (no external mesher required) or **Gmsh `.geo`**.

---

## Table of Contents

1. [Requirements & Installation](#1-requirements--installation)
2. [Project Structure](#2-project-structure)
3. [Quick Start](#3-quick-start)
4. [GUI User Guide](#4-gui-user-guide)
   - [Drawing & Selection](#drawing--selection)
   - [Parametric Constraints & Dimensions](#parametric-constraints--dimensions)
   - [Helper Points, Helper Lines & Live Morphing](#helper-points-helper-lines--live-morphing)
   - [Project Folder & Macro Recorder](#project-folder--macro-recorder)
   - [Automatic & Manual Blocking](#automatic--manual-blocking)
   - [Mesh Sizing, Grading & Boundaries](#mesh-sizing-grading--boundaries)
   - [2D / 3D Extrude / Revolve & Units](#2d--3d-extrude--revolve--units)
5. [Python Parametric Scripting API (`MeshProject`)](#5-python-parametric-scripting-api-meshproject)
   - [API Reference](#api-reference)
   - [Example 1: Apply `h1 = 0.01` by `N` on Any GUI-Blocked `.json`](#example-1-apply-h1--001-by-n-on-any-gui-blocked-json)
   - [Example 2: Parametric Labyrinth Script (`N` + `h1 = 0.01` + Array Replication)](#example-2-parametric-labyrinth-script-n--h1--001--array-replication)
6. [Command-Line Interface (CLI)](#6-command-line-interface-cli)
7. [JSON Project Format & Compatibility](#7-json-project-format--compatibility)
8. [Troubleshooting & Tips](#8-troubleshooting--tips)

---

## 1. Requirements & Installation

- **Python 3.9+** (uses only Python standard library: `tkinter`, `math`, `json`, `argparse`, `subprocess`, `tempfile`, `runpy`).
- **Direct ANSYS Fluent `.msh` export** runs 100% in Python — **no Gmsh installation required**.
- **Optional**: `gmsh.exe` (or the Python `gmsh` package) if you want to use **Open in Gmsh** to preview `.geo` files.

Run the GUI:

```bash
python main.py
```

Apply code updates (using `update_code.txt`):

```bat
update.bat
```

---

## 2. Project Structure

```text
V6/
├── main.py                  # Entry point: launches GUI (no args) or CLI (with args)
├── cli.py                   # CLI subcommands (run, reset-mesh, block, set-mesh, replicate, export-msh, export-geo, info)
├── gui/
│   ├── app.py               # Main Tkinter GUI (Sketcher, Blocking, Mesh & Export tabs)
│   ├── project_macro.py     # Modular Project Folder & Macro Recorder toolbar/dialogs
│   └── canvas_renderer.py   # Interactive zoom/pan canvas, TFI preview, dimensions, boundary colors
├── sketcher/
│   ├── entities.py          # SketchPoint (with helper bindings), LineEdge, ArcEdge, BSplineEdge
│   ├── constraints.py       # Damped Levenberg-Marquardt 2D geometric constraint solver
│   └── model.py             # Sketch model, undo stack, planar region/hole extractor, helper tracking
└── mesher/
    ├── api.py               # MeshProject Python scripting API & linear replication
    ├── macro_recorder.py    # Live MacroRecorder & state-to-script snapshot generator
    ├── geometry.py          # BoundaryEdge, QuadBlock, Coons TFI evaluation, skewness & folding checks
    ├── block_solver.py      # Automatic/guided quad block decomposition & live morph_blocks_to_sketch
    ├── block_refine.py      # Skewness-driven splitting & curved internal cuts
    ├── block_utils.py       # Feature-scale detection, cut scoring, T-junction checks
    ├── transfinite.py       # MeshTopology, Union-Find N propagation, Progression/Bump/h1/growth math
    ├── gmsh_exporter.py     # Gmsh .geo builder, Gmsh GUI launcher, MSH v2 reader/runner
    └── fluent_exporter.py   # Direct structured 2D Quad / 3D Hex ANSYS Fluent ASCII .msh exporter
```

---

## 3. Quick Start

### Via GUI

1. Launch `python main.py`.
2. (Optional) In the **Project** bar, click **Select Folder...** and set a project **Name**.
3. (Optional) Click **Rec Macro** to record your actions into a clean Python script as you work.
4. Sketch or load geometry, click **Block**, then switch to **Gmsh & 3D Mesh** to set edge `N` / `h1` / boundaries.
5. Click **Save Project** to write `<name>.json`, `<name>.msh`, and `<name>_macro.py` into your project folder.

### Via CLI / Script

```bash
# Run a parametric Python script
python main.py run my_geometry.py

# Inspect a saved project JSON
python main.py info unit.json

# Replicate a meshed 1-unit cell 5 times along Z(X) and export to Fluent
python main.py replicate unit.json --count 5 --dx 8.0 -o array.json
python main.py export-msh array.json -o array.msh --mode revolve --angle 360 --layers 36 --axis Z
```

---

## 4. GUI User Guide

### Drawing & Selection

- **Draw Modes** (Top Toolbar Row 1):
  - `Select / Drag`: Select vertices, edges, or mesh edges (`Shift+Click` to multi-select). Drag vertices to reshape the sketch.
  - `Polyline`: Click points to draw connected straight segments. Click the starting green vertex to close the loop, or `Right-Click` / `Esc` to finish.
  - `B-Spline`: Click start vertex, intermediate control points, and end vertex (`Right-Click` to finish on the last placed point).
  - `3-Pt Arc`: Click start vertex, via-point on the arc, and end vertex.
  - `Helper Pt`: Place helper points snapped to real edges or inside faces without splitting the real sketch.
  - `Helper Line`: Draw dashed construction/blocking lines between vertices, helper points, or snapped edge points.
- **Navigation & Shortcuts**:
  - **Pan**: `Middle-Click + Drag` or `Shift + Right-Click + Drag`
  - **Zoom**: `Mouse Wheel` (zooms toward cursor)
  - **Zoom to Geometry**: `Ctrl+F` (or **Zoom to Geo** button)
  - **Undo**: `Ctrl+Z` (rewinds both sketch and live recorded macro)
  - **Delete Selected**: `Delete` key (or **Del Vertex** / **Del Edge**)
  - **Edit Exact Coordinates**: Double-click any vertex (or use `Z(X)` / `Y(R)` fields and **Set Z,Y**)
  - **Edit Dimension Value**: Double-click any yellow dimension pill on the canvas or in the **Constraints & Dimensions** list

> **Coordinate Convention:** In the 2D sketcher, the horizontal axis is labeled `Z(X)` (stored as `x`) and the vertical axis is labeled `Y(R)` (stored as `y`).

### Parametric Constraints & Dimensions

Select vertices or edges and click a constraint button (Toolbar Row 2):

| Button    | Selection Required                        | Behavior                                              |
| --------- | ----------------------------------------- | ----------------------------------------------------- |
| `Fix`     | 1+ vertices                               | Locks vertex coordinates `(Z, Y)`                     |
| `H`       | 1 edge or 2 vertices                      | Forces horizontal alignment (`y1 == y2`)              |
| `V`       | 1 edge or 2 vertices                      | Forces vertical alignment (`x1 == x2`)                |
| `Dist`    | 1 edge or 2 vertices                      | Constrains Euclidean distance                         |
| `H-Dist`  | 1 edge or 2 vertices                      | Constrains signed horizontal delta (`x2 - x1`)        |
| `V-Dist`  | 1 edge or 2 vertices                      | Constrains signed vertical delta (`y2 - y1`)          |
| `Angle`   | 2 connected edges or 3 vertices           | Constrains interior angle in degrees at shared vertex |
| `Radius`  | 1 `3-Pt Arc` edge                         | Constrains circular arc radius                        |
| `Tangent` | 2 connected edges (or 3 vertices)         | Enforces G1 collinear tangency at shared vertex       |
| `Equal`   | 2 edges (`Shift+Click`)                   | Forces equal endpoint-to-endpoint length              |
| `Coinc`   | 2 vertices, 2 edges, or 1 vertex + 1 edge | Merges coincident entities conformally                |

### Curve Conversion (Elements Panel)

Select a B-Spline/Bézier edge and choose a target representation before clicking **Convert**:

- `Bezier (Full Deg)` — single Bézier over all control points (`deg = n - 1`)
- `B-Spline (Deg 2)` / `B-Spline (Deg 3)` / `B-Spline (Deg 5)` — clamped uniform B-spline
- `B-Spline (Chord)` — chord-length knot parameterization
- `3-Deg Bezier (Split)` — splits curve via knot insertion/fitting into C0-joined cubic Bézier segments

### Helper Points, Helper Lines & Live Morphing

- **Helper points (`h1, h2, ...`)** placed on a real edge are **parametrically bound** to `(edge_id, u)` (normalized arc-length position `u` in `[0, 1]`).
- **Interior helper points** placed inside a face are bound via drift-free inverse-distance-weighted (IDW) anchors to surrounding sketch vertices.
- When you drag vertices, edit constraint values, or scale the sketch:
  1. Unconstrained helper points and helper lines automatically move with the geometry.
  2. Existing quad blocks morph smoothly (`morph_blocks_to_sketch`) while **preserving block topology, edge indices (`M1..Mk`), cell counts (`N`), grading, and boundary names**.
- Click **Reset Mesh** in the toolbar to remove all helper points, helper lines, blocks, and mesh settings while keeping the real sketch and constraints intact.

### Project Folder & Macro Recorder

Located on the 4th toolbar row:

- **Project**:
  - **Select Folder...**: Pick a working directory. If a `.json` project already exists inside it, you'll be prompted to load it. All Save/Load/Export file dialogs also default to this folder.
  - **Name**: Base filename used when saving (`<name>.json`, `<name>.msh`, `<name>_macro.py`).
  - **Save Project**: Saves `<name>.json`, `<name>_macro.py`, and (if blocked and valid) `<name>.msh` into the selected folder in one click.
- **Macro**:
  - **Rec Macro / Stop Rec**: Records your actions live into clean `MeshProject` Python code.
    - Changing a refinement on an edge, changing a boundary name, tweaking the same constraint, dragging a vertex, or re-exporting **updates the existing step in place** rather than accumulating duplicate lines.
    - Supports `Ctrl+Z` undo while recording.
  - **View Macro**: Opens a viewer window with **Copy to Clipboard** and **Save .py...** (if you didn't record live, automatically generates a clean snapshot script of your current geometry + blocking + mesh).
  - **Save Macro**: Saves a standalone runnable `.py` script.

### Automatic & Manual Blocking

- **Block**: Extracts closed planar regions (including nested holes/islands) and decomposes them into conformal 4-sided `QuadBlock`s with zero T-junctions.
- **Straight Blocks / Curved Blocks**: Controls whether internal block cuts are straight lines or smooth cubic B-splines optimized to reduce skewness.
- **Ray-Cast**: Enables automatic ray-casting splits from concave/reflex corners and cross-channel projections.
- **Manual Only**: Uses only your `Helper Line` / `Helper Pt` cuts.

### Mesh Sizing, Grading & Boundaries

Switch to the **Gmsh & 3D Mesh** tab:

- Opposite sides of all 4-sided blocks are automatically linked via Union-Find propagation so structured `Transfinite` cell counts (`N`) remain 100% conformal across blocks.
- **Discretization Modes**:
  1. `N + Ratio`: Set cell count `N` and Gmsh progression ratio (or Bump coefficient).
  2. `1st Cell + Growth`: Specify target first cell height `h1` and expansion ratio `Growth` (auto-solves `N` and Gmsh coefficient).
  3. `N + 1st Cell`: Fix cell count `N` and target first cell height `h1` (auto-solves progression/bump ratio).
- **Bias Types**:
  - `Progression`: Geometric grading from edge start to end (check **Reverse** to flip direction).
  - `Bump`: Symmetric clustering toward both ends (when `ratio < 1`) or center (when `ratio > 1`).
- **Boundaries**:
  - Assigning a boundary name to any outer mesh edge (`M1...`) automatically groups all split segments belonging to the same original sketch edge.
  - **Auto-Assign** heuristically labels `inlet`, `outlet`, `hub`, `shroud`, or `wall`.

### 2D / 3D Extrude / Revolve & Units

- **2D**: Exports planar quadrilateral mesh (`dim = 2`).
- **Extrude**: Sweeps along `+Z` by `Len` with `Z-Layers` elements.
- **Revolve**: Revolves the meridional sketch around the selected axis (`Z`, `Y`, or `X`) by `Angle` degrees with `Z-Layers` elements:
  - Axis `Z`: Sketch `(x, y)` in Y-Z plane `(0, y, x)` revolved around `Z` (`x` = axial, `y` = radial).
  - Axis `Y`: Sketch `(x, y)` in Y-Z plane `(0, y, x)` revolved around `Y`.
  - Axis `X`: Sketch `(x, y)` in X-Y plane `(x, y, 0)` revolved around `X`.
  - **Full `360°` Revolve**: Automatically disables `start`/`end` cap surfaces and stitches the seam conformally (`Z-Layers >= 3` for Fluent export; `>= 4` for Gmsh `.geo`). Vertices on the axis (`r ~= 0`) collapse cleanly into prism/wedge cells.
- **Units**: Set `Sketch` unit and `Export` unit (`um`, `mm`, `cm`, `m`, `in`, `ft`). Coordinates are scaled automatically on export.

---

## 5. Python Parametric Scripting API (`MeshProject`)

Import `MeshProject` from `mesher.api` (any recorded macro can also be run directly via `python my_macro.py` or `python main.py run my_macro.py`):

```python
from mesher.api import MeshProject
```

### API Reference

#### Project & I/O

- `MeshProject(sketch_unit="mm", export_unit="mm")`
- `MeshProject.load_json(path) -> MeshProject`
- `proj.save_json(path)`
- `proj.reset_mesh()` — clears helper points, helper lines, blocks, and mesh settings; preserves real sketch & constraints.

#### Sketching

- `proj.add_point(x, y, fixed=False, helper=False) -> int`
- `proj.add_helper_point(x, y) -> int`
- `proj.add_helper_on_edge(edge_id, u=0.5) -> int` — binds helper point parametrically at normalized arc-length `u` on `edge_id`.
- `proj.add_line(p1, p2, construction=False, boundary=None) -> int`
- `proj.add_helper_line(p1, p2) -> int`
- `proj.add_polyline(pts, closed=True, fix_first=False, boundaries=None) -> (pids, eids)`
- `proj.add_arc(p1, via_pt, p2, construction=False, boundary=None) -> int`
- `proj.add_bspline(p1, ctrl_pts, p2, degree=3, chord_knots=False, construction=False, boundary=None) -> int`
- `proj.split_edge(edge_id, u=0.5) -> int`
- `proj.merge_points(pid1, pid2) -> int`
- `proj.merge_edges(eid1, eid2) -> int`

#### Constraints & Parametric Updates

- `proj.fix(pid) -> cid`
- `proj.horizontal(p1, p2) -> cid`
- `proj.vertical(p1, p2) -> cid`
- `proj.distance(p1, p2, value) -> cid`
- `proj.h_dist(p1, p2, value) -> cid` _(enforces `x2 - x1 == value`)_
- `proj.v_dist(p1, p2, value) -> cid` _(enforces `y2 - y1 == value`)_
- `proj.angle(p_prev, p_vertex, p_next, deg) -> cid`
- `proj.radius(arc_edge_id, value) -> cid`
- `proj.tangent(p_prev, p_vertex, p_next) -> cid`
- `proj.equal(edge1_id, edge2_id) -> cid`
- `proj.solve(morph_if_blocked=True) -> (converged, max_res, dof)`
- `proj.set_constraint(cid, value, morph_if_blocked=True)` — updates a constraint parameter, solves sketch, updates helper points, and morphs existing blocks intact.
- `proj.set_point(pid, x, y, morph_if_blocked=True)`
- `proj.scale(factor, origin=(0.0, 0.0))`

#### Blocking, Mesh Sizing & Boundaries

- `proj.block(curved=None, raycast=None, manual_only=None) -> int`
- `proj.find_mesh_edges(edge=None, *, sketch_edge=None, boundary=None, near=None, outer_only=False) -> List[int]`
- `proj.set_edge_mesh(edge=None, *, sketch_edge=None, boundary=None, near=None, n=None, ratio=None, h1=None, growth=None, bias_type="Progression", reverse=False, symmetric=False) -> List[int]`
- `proj.reset_auto_n()`
- `proj.set_boundary(name, *, sketch_edge=None, edge=None, near=None) -> List[int]`
- `proj.edge_info() -> List[dict]`
- `proj.quality_summary() -> dict`

#### Parametric Replication

- `proj.replicate_linear(count, dx, dy=0.0, merge_tol=None)` — replicates the sketch, constraints, helper points/lines, blocks, `N`/grading/bias settings, and outer boundaries `count` times along `(dx, dy)`, stitching shared interfaces conformally.

#### Export

- `proj.export_fluent_msh(path, mode=None, length=None, angle=None, layers=None, axis=None, include_caps=None, verbose=True) -> dict`
- `proj.export_geo(path, mode=None, length=None, angle=None, layers=None, axis=None, include_caps=None) -> str`
- `proj.open_in_gmsh(gmsh_exe="", **export_kwargs) -> str`

---

### Example 1: Apply `h1 = 0.01` by `N` on Any GUI-Blocked `.json`

If you block a unit cleanly in the GUI and save `unit.json`, this script applies `h1 = 0.01` using your chosen element count `n` on all wall-normal strips, replicates it, and exports `.msh`:

```python
from mesher.api import MeshProject
from mesher.geometry import dist


def set_wall_h1_by_n(proj: MeshProject, n: int, h1: float = 0.01, wall_names=("hub", "shroud", "wall")):
    topo = proj.mesh_topo
    if topo is None:
        raise RuntimeError("Load a blocked .json or call proj.block() first.")
    sol = proj.solve_mesh()
    wall_set = {w.lower() for w in wall_names}
    tol = topo.tol

    wall_pts = []
    for ei, me in enumerate(topo.edges):
        if proj.boundary_names.get(ei, "").lower() in wall_set:
            wall_pts.extend((me.p_start, me.p_end))

    def on_wall(pt):
        return any(dist(pt, wp) <= tol for wp in wall_pts)

    by_root = {}
    for ei in range(len(topo.edges)):
        by_root.setdefault(sol["root"][ei], []).append(ei)

    for _r, e_list in by_root.items():
        non_wall = [ei for ei in e_list if proj.boundary_names.get(ei, "").lower() not in wall_set]
        if not non_wall:
            continue

        both_cands, start_cands, end_cands = [], [], []
        for ei in non_wall:
            me = topo.edges[ei]
            s_hit, e_hit = on_wall(me.p_start), on_wall(me.p_end)
            if s_hit and e_hit:
                both_cands.append(ei)
            elif s_hit:
                start_cands.append(ei)
            elif e_hit:
                end_cands.append(ei)

        if both_cands or (start_cands and end_cands):
            target = (both_cands or start_cands)[0]
            proj.set_edge_mesh(edge=f"M{target + 1}", n=n, h1=h1, bias_type="Bump")
        elif start_cands:
            target = start_cands[0]
            proj.set_edge_mesh(edge=f"M{target + 1}", n=n, h1=h1, bias_type="Progression", reverse=False)
        elif end_cands:
            target = end_cands[0]
            proj.set_edge_mesh(edge=f"M{target + 1}", n=n, h1=h1, bias_type="Progression", reverse=True)


proj = MeshProject.load_json("unit.json")
set_wall_h1_by_n(proj, n=25, h1=0.01, wall_names=("hub", "shroud", "wall"))
proj.replicate_linear(count=5, dx=8.0, dy=0.0)
proj.save_json("unit_array.json")
proj.export_fluent_msh("unit_array.msh", mode="revolve", angle=360.0, layers=36, axis="Z")
```

---

### Example 2: Parametric Labyrinth Script (`N` + `h1 = 0.01` + Array Replication)

```python
import math
from mesher.api import MeshProject
from mesher.geometry import dist

shaft_r = 20.0
clearance = 0.8
tooth_h = 4.0
tooth_top = 0.8
tooth_angle_deg = 70.0
pitch = 8.0
n_teeth = 5

h1_wall = 0.01
n_clearance = 20
n_cavity = 30
n_lead = 20
n_tooth_top = 12

slope_dx = tooth_h / math.tan(math.radians(tooth_angle_deg))
base_w = tooth_top + 2.0 * slope_dx
lead = 0.5 * (pitch - base_w)
y_hub = shaft_r
y_tip = shaft_r + clearance
y_cav = y_tip + tooth_h

proj = MeshProject(sketch_unit="mm", export_unit="mm")

v1 = proj.add_point(0.0, y_hub, fixed=True)
v2 = proj.add_point(pitch, y_hub)
v3 = proj.add_point(pitch, y_cav)
v4 = proj.add_point(pitch - lead, y_cav)
v5 = proj.add_point(pitch - lead - slope_dx, y_tip)
v6 = proj.add_point(lead + slope_dx, y_tip)
v7 = proj.add_point(lead, y_cav)
v8 = proj.add_point(0.0, y_cav)

e_hub = proj.add_line(v1, v2, boundary="hub")
e_out = proj.add_line(v2, v3, boundary="outlet")
proj.add_line(v3, v4, boundary="shroud")
proj.add_line(v4, v5, boundary="shroud")
proj.add_line(v5, v6, boundary="shroud")
proj.add_line(v6, v7, boundary="shroud")
proj.add_line(v7, v8, boundary="shroud")
e_in = proj.add_line(v8, v1, boundary="inlet")

proj.horizontal(v1, v2)
proj.h_dist(v1, v2, pitch)
proj.vertical(v2, v3)
proj.v_dist(v2, v3, clearance + tooth_h)
proj.vertical(v1, v8)
proj.v_dist(v1, v8, clearance + tooth_h)
proj.horizontal(v3, v4)
proj.horizontal(v5, v6)
proj.horizontal(v7, v8)
proj.h_dist(v4, v3, lead)
proj.h_dist(v8, v7, lead)
proj.h_dist(v6, v5, tooth_top)
proj.v_dist(v5, v4, tooth_h)
proj.angle(v3, v4, v5, 180.0 - tooth_angle_deg)
proj.angle(v6, v7, v8, 180.0 - tooth_angle_deg)
proj.solve()

h_in   = proj.add_helper_on_edge(e_in, tooth_h / (clearance + tooth_h))
h_out  = proj.add_helper_on_edge(e_out, clearance / (clearance + tooth_h))
h_hub1 = proj.add_helper_on_edge(e_hub, (lead + slope_dx) / pitch)
h_hub2 = proj.add_helper_on_edge(e_hub, (pitch - lead - slope_dx) / pitch)
proj.add_helper_line(h_in, v6)
proj.add_helper_line(v5, h_out)
proj.add_helper_line(h_hub1, v6)
proj.add_helper_line(h_hub2, v5)

proj.block(curved=False, manual_only=True)

def set_n_h1(near_xy, n, bias="Progression", cluster_near=None):
    ei = proj.find_mesh_edges(near=near_xy)[0]
    me = proj.mesh_topo.edges[ei]
    rev = False
    if bias == "Progression" and cluster_near is not None:
        rev = dist(me.p_end, cluster_near) < dist(me.p_start, cluster_near)
    proj.set_edge_mesh(edge=f"M{ei + 1}", n=n, h1=h1_wall, bias_type=bias, reverse=rev)

set_n_h1((0.0, y_hub + 0.5 * clearance), n=n_clearance, bias="Bump")
set_n_h1((0.0, y_tip + 0.5 * tooth_h), n=n_cavity, bias="Progression", cluster_near=(0.0, y_cav))
set_n_h1((pitch, y_tip + 0.5 * tooth_h), n=n_cavity, bias="Progression", cluster_near=(pitch, y_cav))
set_n_h1((0.5 * lead, y_cav), n=n_lead, bias="Progression", cluster_near=(lead, y_cav))
set_n_h1((pitch - 0.5 * lead, y_cav), n=n_lead, bias="Progression", cluster_near=(pitch - lead, y_cav))
set_n_h1((0.5 * pitch, y_tip), n=n_tooth_top, bias="Bump")

proj.replicate_linear(count=n_teeth, dx=pitch, dy=0.0)
proj.save_json("labyrinth_5teeth.json")
proj.export_fluent_msh("labyrinth_5teeth.msh", mode="revolve", angle=360.0, layers=36, axis="Z")
```

---

## 6. Command-Line Interface (CLI)

Passing arguments to `main.py` (or running `python cli.py ...`) invokes the CLI:

```bash
# Run a parametric Python script
python main.py run my_script.py

# Clear helpers, blocks, and mesh settings while preserving the sketch
python main.py reset-mesh input.json -o clean_sketch.json

# Solve constraints and generate quad blocks
python main.py block input.json -o blocked.json [--curved | --straight] [--no-raycast] [--manual]

# Set N, first cell height h1, growth, ratio, or boundary on mesh edge(s)
python main.py set-mesh blocked.json --edge M1 --n 25 --h1 0.01 --bias Bump -o blocked.json
python main.py set-mesh blocked.json --edge M2 --h1 0.01 --growth 1.18 --bias Progression --reverse
python main.py set-mesh blocked.json --sketch-edge 3 --bnd shroud

# Replicate unit sketch + blocks + mesh intact
python main.py replicate unit.json --count 5 --dx 8.0 --dy 0.0 -o array.json

# Export Fluent .msh or Gmsh .geo
python main.py export-msh model.json -o mesh_2d.msh --mode 2d --sketch-unit mm --export-unit m
python main.py export-msh model.json -o mesh_360.msh --mode revolve --angle 360 --layers 36 --axis Z
python main.py export-geo model.json -o model.geo --mode revolve --angle 90 --layers 12 --axis Z

# Print sketch, block quality, and M1..Mk cell height summary
python main.py info model.json
```

---

## 7. JSON Project Format & Compatibility

`.json` files saved by the GUI (**Save JSON** / **Save Project**) and `MeshProject.save_json()` / CLI are 100% interchangeable and store:

- `points`, `edges`, `constraints` (including helper point `bind_edge_id`, `bind_u`, `bind_ref` bindings)
- `blocking` (`blocks`, `splits`, `cuts`)
- `gmsh` (`user_n`, `user_grad`, `user_bias_type`, `boundary_names`, `sketch_boundary_names`, blocking options, 2D/3D export settings, `sketch_unit`, and `export_unit`)

---

## 8. Troubleshooting & Tips

- **Red dashed mesh edges (`M?:?`) or N conflict**: Two opposite sides of a block strip have conflicting user-assigned `N` values. Use **Reset Auto-N** (`proj.reset_auto_n()`).
- **Unresolved / Over-constrained sketch**: Check `DOF` and `Max Res` in the Sketch Solver box. Ensure at least one vertex is `Fix`ed and remove redundant constraints.
- **Replication interface mismatch**: Ensure `(dx, dy)` in `replicate_linear` aligns trailing vertices of copy `k` with leading vertices of copy `k+1` (or pass a slightly larger `merge_tol`).
- **Full 360° Revolve**: Ensure the sketch does not cross the revolution axis (`y < 0` for `Axis=Z` or `X`, or `x < 0` for `Axis=Y`), and use `Z-Layers >= 3` for Fluent export (`>= 4` for Gmsh `.geo`).
