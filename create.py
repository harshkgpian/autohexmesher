"""AutoHexMesher Parametric Script - floating_ring"""

import os
import sys

_MESH_ROOT = r"C:\Users\HarshRaj\Desktop\Projects\AutoHexMesher\V6"

if os.path.isdir(_MESH_ROOT) and _MESH_ROOT not in sys.path:
    sys.path.insert(0, _MESH_ROOT)

from mesher.api import MeshProject


# ============================================================
# 1. PROJECT INITIALIZATION
# ============================================================

proj = MeshProject(sketch_unit="mm", export_unit="cm")


# ============================================================
# 2. GEOMETRY - ALL COORDINATES DIVIDED BY 10
# ============================================================

p1 = proj.add_point(19.5, 24.5, fixed=True)
p2 = proj.add_point(19.5, 26.65, fixed=True)
p3 = proj.add_point(21.0, 24.5, fixed=True)
p4 = proj.add_point(21.0, 26.5, fixed=True)
p5 = proj.add_point(25.0, 26.65, fixed=True)
p6 = proj.add_point(25.0, 30.15)
p7 = proj.add_point(20.0, 30.15, fixed=True)
p8 = proj.add_point(20.0, 30.65)
p9 = proj.add_point(25.5, 30.65)
p10 = proj.add_point(25.5, 26.5, fixed=True)
p11 = proj.add_point(25.5, 27.65)


# ============================================================
# 3. EDGES AND BOUNDARIES
# ============================================================

e1 = proj.add_line(p1, p2, boundary="Wall_CR_Casing")
e2 = proj.add_line(p1, p3, boundary="outlet")
e3 = proj.add_line(p3, p4, boundary="Wall_RW_IMP_Shroud")
e4 = proj.add_line(p2, p5, boundary="Wall_CR_FloatRing")
e5 = proj.add_line(p5, p6, boundary="Wall_CR_FloatRing")
e6 = proj.add_line(p6, p7, boundary="Wall_CR_FloatRing")
e7 = proj.add_line(p7, p8, boundary="Wall_CR_Casing")
e8 = proj.add_line(p8, p9, boundary="Wall_CR_Casing")
e10 = proj.add_line(p10, p4, boundary="Wall_RW_IMP_Shroud")
e11 = proj.add_line(p10, p11, boundary="inlet")
e12 = proj.add_line(p11, p9, boundary="Wall_CR_Casing")


# ============================================================
# 4. HELPER POINTS - PARAMETRIC POSITIONS UNCHANGED
# ============================================================

h13 = proj.add_helper_on_edge(e1, 0.874336)
h14 = proj.add_helper_on_edge(e5, 0.975205)
h15 = proj.add_helper_on_edge(e8, 0.888233)
h16 = proj.add_helper_on_edge(e5, 0.0478962)
h17 = proj.add_helper_on_edge(e4, 0.288616)
h18 = proj.add_helper_on_edge(e4, 0.97243)


# ============================================================
# 5. CONSTRAINTS
# ============================================================

c1 = proj.fix(p1)
c2 = proj.fix(p2)
c3 = proj.fix(p3)
c4 = proj.fix(p4)

c5 = proj.horizontal(p10, p4)
c6 = proj.horizontal(p2, p5)
c7 = proj.vertical(p5, p6)
c8 = proj.vertical(p9, p10)
c9 = proj.horizontal(p6, p7)
c10 = proj.horizontal(p8, p9)

c11 = proj.fix(p10)
c12 = proj.vertical(p10, p11)
c13 = proj.fix(p5)
c14 = proj.fix(p7)
c15 = proj.vertical(p7, p8)
c16 = proj.vertical(p1, p2)
c17 = proj.vertical(p3, p4)

proj.solve()


# ============================================================
# 6. BLOCK GENERATION
# ============================================================

proj.block(
    curved=False,
    raycast=True,
    manual_only=False
)


# ============================================================
# 7. MESH SETTINGS
# N UNCHANGED
# h1 SCALED BY 10
# ============================================================

proj.set_edge_mesh(
    edge="M1",
    n=25,
    h1=0.01,
    bias_type="Bump"
)  # outlet


proj.set_edge_mesh(
    edge="M4",
    n=30
)  # Wall_CR_Casing


proj.set_edge_mesh(
    edge="M5",
    n=6,
    h1=0.01,
    bias_type="Progression",
    reverse=True
)  # Wall_RW_IMP_Shroud


proj.set_edge_mesh(
    edge="M8",
    n=5,
    h1=0.01,
    bias_type="Progression"
)  # Wall_RW_IMP_Shroud


proj.set_edge_mesh(
    edge="M12",
    n=60,
    h1=0.04,
    bias_type="Bump"
)  # Wall_RW_IMP_Shroud


proj.set_edge_mesh(
    edge="M17",
    n=7,
    h1=0.01,
    bias_type="Progression"
)  # Wall_CR_FloatRing


proj.set_edge_mesh(
    edge="M18",
    n=15,
    h1=0.01,
    bias_type="Bump"
)  # Wall_RW_IMP_Shroud


proj.set_edge_mesh(
    edge="M21",
    n=6,
    h1=0.01,
    bias_type="Progression"
)  # inlet


proj.set_edge_mesh(
    edge="M24",
    n=12
)  # inlet


proj.set_edge_mesh(
    edge="M27",
    n=30,
    h1=0.04,
    bias_type="Bump"
)  # Wall_CR_Casing


proj.set_edge_mesh(
    edge="M30",
    n=5,
    h1=0.01,
    bias_type="Progression",
    reverse=True
)  # Wall_CR_Casing


proj.set_edge_mesh(
    edge="M33",
    n=15,
    h1=0.01,
    bias_type="Bump"
)  # Wall_CR_Casing


proj.set_edge_mesh(
    edge="M38",
    n=5,
    h1=0.01,
    bias_type="Progression",
    reverse=True
)  # Wall_CR_FloatRing


proj.set_edge_mesh(
    edge="M41",
    n=40
)  # Wall_CR_FloatRing


proj.set_edge_mesh(
    edge="M43",
    n=8,
    h1=0.01,
    bias_type="Bump"
)  # Wall_CR_Casing


# ============================================================
# 8. OUTPUT DIRECTORIES
# ============================================================

base_folder = (
    r"C:\Users\HarshRaj\Desktop\Projects\Meshes\LNG_stg1"
)

json_folder = os.path.join(base_folder, "jsons")
msh_folder = os.path.join(base_folder, "msh")

os.makedirs(json_folder, exist_ok=True)
os.makedirs(msh_folder, exist_ok=True)

json_path = os.path.join(json_folder, "floating_ring.json")
msh_path = os.path.join(msh_folder, "floating_ring.msh")


# ============================================================
# 9. SAVE JSON PROJECT
# ============================================================

proj.save_json(json_path)

print("=" * 60)
print("AutoHexMesher JSON Project Generated Successfully")
print(f"JSON File: {json_path}")
print("Geometry Scale: 0.1")
print("First Cell Heights: 0.01 mm / 0.04 mm")
print("Mesh Divisions: Unchanged")
print("=" * 60)


# ============================================================
# 10. EXPORT ANSYS FLUENT MESH
# FULL 360 DEGREE REVOLUTION
# 270 CIRCUMFERENTIAL ELEMENTS
# NO START OR END CAPS
# ============================================================

proj.export_fluent_msh(
    msh_path,
    mode="revolve",
    angle=360.0,
    layers=270,
    axis="Z",
    include_caps=False,
    verbose=True
)

print("=" * 60)
print("ANSYS Fluent Mesh Exported Successfully")
print(f"Mesh File: {msh_path}")
print("Revolution Angle: 360 degrees")
print("Circumferential Elements: 270")
print("Angular Spacing: 1.333333 degrees")
print("Start/End Caps: Excluded")
print("=" * 60)


# ============================================================
# 11. MESH QUALITY SUMMARY
# ============================================================

print("\nMesh Quality Summary:")
print(proj.quality_summary())

print("\nfloating_ring generation completed successfully.")