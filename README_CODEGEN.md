# AutoHexMesher (V6) — Code Generation & Scripting Guide

This guide covers generating geometry, quad blocks, boundary-layer meshes, and ANSYS Fluent / Gmsh exports using **generated macros**, **Python scripts (`MeshProject`)**, and the **CLI**.

---

## 1. Two Ways to Generate Code

### A. From the GUI (Macro Recorder & Snapshot Generator)

1. **Live Recording**:
   - Click **Rec Macro** in the Project/Macro bar.
   - Draw, constrain, add helper points/lines, click **Block**, set `N` / `h1` / boundaries, and export.
   - Changing an edge refinement, boundary name, constraint edit, vertex drag, or re-export **updates the existing line in place** (no duplicate obsolete lines).
   - `Ctrl+Z` undoes both the sketch and the recorded macro step.
2. **Snapshot Generation (No Recording Needed)**:
   - Even if you didn't press **Rec Macro**, clicking **View Macro**, **Save Macro**, or **Save Project** generates a complete, runnable `MeshProject` script from your current model.
   - Every mesh strip saves explicit **`n`** (and **`h1`** when graded, or **`n`** alone when uniform) with `# boundary, L=...` comments.
3. **One-Click Project Export**:
   - Click **Select Folder...** -> set **Name** -> click **Save Project** to write:
     - `<name>.json` (interchangeable project file)
     - `<name>_macro.py` (standalone runnable Python script)
     - `<name>.msh` (direct ANSYS Fluent mesh)

### B. Writing Parametric Python Scripts Directly

Any generated macro or custom script uses `mesher.api.MeshProject` and can be run either:

```bash
# Directly (generated macros auto-add the V6 repo root to sys.path)
python my_macro.py

# Or via the AutoHexMesher runner
python main.py run my_script.py
```

---

## 2. Generated Script Structure

Every generated script follows this standard pattern:

```python
from mesher.api import MeshProject

proj = MeshProject(sketch_unit="mm", export_unit="mm")

# 1. Vertices & Edges
p1 = proj.add_point(0.0, 20.0, fixed=True)
p2 = proj.add_point(8.0, 20.0)
e1 = proj.add_line(p1, p2, boundary="hub")

# 2. Constraints (parametric dimensions)
c1 = proj.horizontal(p1, p2)
c2 = proj.h_dist(p1, p2, 8.0)
proj.solve()

# 3. Helper points & helper lines (auto-follow parametric changes)
h1 = proj.add_helper_on_edge(e1, 0.5)
proj.add_helper_line(h1, ...)

# 4. Block & Mesh Sizing
proj.block(curved=False, raycast=True, manual_only=False)
proj.set_edge_mesh(edge="M1", n=20, h1=0.01, bias_type="Bump")
proj.set_edge_mesh(edge="M2", n=30, h1=0.01, bias_type="Progression", reverse=True)

# 5. Optional: Replicate unit & Export
proj.replicate_linear(count=5, dx=8.0, dy=0.0)
proj.save_json("out.json")
proj.export_fluent_msh("out.msh", mode="revolve", angle=360.0, layers=36, axis="Z")
```

---

## 3. `MeshProject` API Reference (`mesher/api.py`)

### Project & Units

| Method                                            | Description                                                              |
| ------------------------------------------------- | ------------------------------------------------------------------------ |
| `MeshProject(sketch_unit="mm", export_unit="mm")` | Create empty project (`um`, `mm`, `cm`, `m`, `in`, `ft`)                 |
| `MeshProject.load_json(path)`                     | Load existing `.json` (including GUI-blocked models)                     |
| `proj.save_json(path)`                            | Save GUI-compatible `.json`                                              |
| `proj.reset_mesh()`                               | Clear helpers, blocks, and mesh settings (preserve sketch & constraints) |

### Sketching & Helpers

| Method                                                                                                      | Description                                                         |
| ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| `proj.add_point(x, y, fixed=False, helper=False) -> pid`                                                    | Add vertex                                                          |
| `proj.add_helper_point(x, y) -> pid`                                                                        | Add interior helper point (IDW-bound to geometry)                   |
| `proj.add_helper_on_edge(edge_id, u=0.5) -> pid`                                                            | Add helper point parametrically bound at `u in [0, 1]` on `edge_id` |
| `proj.add_line(p1, p2, construction=False, boundary=None) -> eid`                                           | Add line (`p1`/`p2` can be IDs or `(x, y)` tuples)                  |
| `proj.add_helper_line(p1, p2) -> eid`                                                                       | Add blocking helper line                                            |
| `proj.add_polyline(pts, closed=True, fix_first=False, boundaries=None)`                                     | Add connected polygon -> `(pids, eids)`                             |
| `proj.add_arc(p1, via_pt, p2, construction=False, boundary=None) -> eid`                                    | Add 3-point circular arc                                            |
| `proj.add_bspline(p1, ctrl_pts, p2, degree=3, chord_knots=False, construction=False, boundary=None) -> eid` | Add B-spline / Bézier curve                                         |
| `proj.split_edge(edge_id, u=0.5) -> pid`                                                                    | Split edge conformally at `u`                                       |
| `proj.merge_points(pid1, pid2) -> pid`                                                                      | Merge two vertices                                                  |
| `proj.merge_edges(eid1, eid2) -> eid`                                                                       | Merge two coincident edges                                          |

### Parametric Constraints & Updates

| Method                                                   | Description                                             |
| -------------------------------------------------------- | ------------------------------------------------------- |
| `proj.fix(pid) -> cid`                                   | Lock `(x, y)`                                           |
| `proj.horizontal(p1, p2) -> cid`                         | `y1 == y2`                                              |
| `proj.vertical(p1, p2) -> cid`                           | `x1 == x2`                                              |
| `proj.distance(p1, p2, value) -> cid`                    | Euclidean distance                                      |
| `proj.h_dist(p1, p2, value) -> cid`                      | Signed horizontal distance (`x2 - x1`)                  |
| `proj.v_dist(p1, p2, value) -> cid`                      | Signed vertical distance (`y2 - y1`)                    |
| `proj.angle(p_prev, p_vertex, p_next, deg) -> cid`       | Angle in degrees at `p_vertex`                          |
| `proj.radius(arc_edge_id, value) -> cid`                 | Circular arc radius                                     |
| `proj.tangent(p_prev, p_vertex, p_next) -> cid`          | G1 tangency at `p_vertex`                               |
| `proj.equal(edge1_id, edge2_id) -> cid`                  | Equal endpoint-to-endpoint length                       |
| `proj.solve(morph_if_blocked=True)`                      | Solve constraints, move helper points, and morph blocks |
| `proj.set_constraint(cid, value, morph_if_blocked=True)` | Update dimension value & morph blocks/helpers intact    |
| `proj.set_point(pid, x, y, morph_if_blocked=True)`       | Move vertex & morph blocks/helpers intact               |
| `proj.scale(factor, origin=(0.0, 0.0))`                  | Scale geometry & constraints uniformly                  |

### Blocking, Mesh Sizing & Boundaries

| Method                                                                                                                                                                            | Description                                                                   |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `proj.block(curved=None, raycast=None, manual_only=None) -> int`                                                                                                                  | Generate quad blocks; returns block count                                     |
| `proj.find_mesh_edges(edge=None, *, sketch_edge=None, boundary=None, near=None, outer_only=False)`                                                                                | Lookup `M1..Mk` indices (`0`-based)                                           |
| `proj.set_edge_mesh(edge=None, *, sketch_edge=None, boundary=None, near=None, n=None, ratio=None, h1=None, growth=None, bias_type="Progression", reverse=False, symmetric=False)` | Set sizing using `(n)`, `(n, h1)`, `(h1, growth)`, or `(n, ratio)`            |
| `proj.set_boundary(name, *, sketch_edge=None, edge=None, near=None)`                                                                                                              | Assign boundary patch name                                                    |
| `proj.reset_auto_n()`                                                                                                                                                             | Clear user `N`/bias and revert to automatic sizing                            |
| `proj.edge_info() -> List[dict]`                                                                                                                                                  | Return `tag`, `boundary`, `length`, `n`, `h1`, `h_last`, `ratio`, `bias_type` |
| `proj.quality_summary() -> dict`                                                                                                                                                  | Return `blocks`, `mesh_edges`, `worst_skew`, `avg_skew`                       |

### Patterning & Export

| Method                                                                                                                      | Description                                                                 |
| --------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| `proj.replicate_linear(count, dx, dy=0.0, merge_tol=None)`                                                                  | Replicate sketch, helpers, blocks, `N`/grading, and outer BCs `count` times |
| `proj.export_fluent_msh(path, mode=None, length=None, angle=None, layers=None, axis=None, include_caps=None, verbose=True)` | Direct 2D Quad / 3D Hex ANSYS Fluent `.msh` (no Gmsh needed)                |
| `proj.export_geo(path, mode=None, length=None, angle=None, layers=None, axis=None, include_caps=None)`                      | Export Gmsh `.geo`                                                          |
| `proj.open_in_gmsh(gmsh_exe="", **export_kwargs)`                                                                           | Open generated `.geo` in Gmsh GUI                                           |

---

## 4. Code Generation Recipes

### Recipe 1: Load GUI-Blocked `.json`, Set `h1 = 0.01` by `N` on Walls, Replicate & Export

Use this when you prefer creating the clean block topology visually in the GUI (`unit.json`) and automating refinement/replication in Python:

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

    wall_pts = [
        pt
        for ei, me in enumerate(topo.edges)
        if proj.boundary_names.get(ei, "").lower() in wall_set
        for pt in (me.p_start, me.p_end)
    ]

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

### Recipe 2: Parameter Sweep on Any Saved `.json`

```python
from mesher.api import MeshProject

for h_val in (3.0, 4.0, 5.0):
    proj = MeshProject.load_json("unit.json")
    proj.set_constraint(12, h_val)          # updates sketch, moves helper points, morphs blocks
    proj.replicate_linear(count=5, dx=8.0)  # replicates updated unit with mesh intact
    proj.export_fluent_msh(f"sweep_h{h_val:g}.msh", mode="revolve", angle=360.0, layers=36, axis="Z")
```

---

## 5. CLI Commands (`cli.py` / `main.py`)

```bash
# Execute a Python script
python main.py run my_script.py

# Clear helpers, blocks, and mesh settings (keep sketch & constraints)
python main.py reset-mesh input.json -o clean_sketch.json

# Block a sketch JSON
python main.py block input.json -o blocked.json [--curved | --straight] [--no-raycast] [--manual]

# Set N, h1, growth, ratio, or boundary on mesh edge(s)
python main.py set-mesh blocked.json --edge M1 --n 25 --h1 0.01 --bias Bump -o blocked.json
python main.py set-mesh blocked.json --sketch-edge 3 --bnd shroud

# Replicate unit sketch + blocks + mesh N times
python main.py replicate unit.json --count 5 --dx 8.0 --dy 0.0 -o array.json

# Export Fluent .msh or Gmsh .geo
python main.py export-msh array.json -o array.msh --mode revolve --angle 360 --layers 36 --axis Z
python main.py export-geo array.json -o array.geo --mode 2d --sketch-unit mm --export-unit m

# Inspect sketch, blocks, N, and h1 per edge
python main.py info array.json
```

```

```
