"""AutoHexMesher Parametric Batch Script (12 cases)"""
import os
import sys

_MESH_ROOT = r"C:\Users\HarshRaj\Desktop\Projects\AutoHexMesher\V6"
if os.path.isdir(_MESH_ROOT) and _MESH_ROOT not in sys.path:
    sys.path.insert(0, _MESH_ROOT)

from mesher.api import MeshProject

JSON_DIR = r"C:\Users\HarshRaj\Desktop\Projects\Meshes\LNG_stg2\jsons"
MSH_DIR = r"C:\Users\HarshRaj\Desktop\Projects\Meshes\LNG_stg2\msh"
os.makedirs(JSON_DIR, exist_ok=True)
os.makedirs(MSH_DIR, exist_ok=True)

clearances = [30, 50, 80, 120, 150]  # micron
fr_lengths = [3, 5, 7]           # mm


def generate_case(clearance: float, fr_length: float) -> None:
    proj = MeshProject(sketch_unit="mm", export_unit="mm")

    p2 = proj.add_point(181, 12.5, fixed=True)
    p3 = proj.add_point(188.5, 12.5, fixed=True)
    p7 = proj.add_point(188.5, 13, fixed=True)
    p8 = proj.add_point(190.5, 13, fixed=True)
    p9 = proj.add_point(190.5, 17, fixed=True)
    p10 = proj.add_point(191.5 + fr_length, 17)
    p11 = proj.add_point(191.5 + fr_length, 16.5, fixed=True)
    p12 = proj.add_point(191.5, 16.5)
    p13 = proj.add_point(191.5, 12.5 + clearance * 1e-3, fixed=True)
    p14 = proj.add_point(191.5 + fr_length, 12.5 + clearance * 1e-3, fixed=True)
    p15 = proj.add_point(191.5 + fr_length, 13.5, fixed=True)
    p16 = proj.add_point(204.062, 13.5)
    p17 = proj.add_point(204.062, 12.5, fixed=True)
    p24 = proj.add_point(188.5, 15)
    p25 = proj.add_point(181, 15)

    e2 = proj.add_line(p2, p3, boundary="hub")
    e9 = proj.add_line(p7, p8, boundary="shroud")
    e10 = proj.add_line(p8, p9, boundary="shroud")
    e11 = proj.add_line(p9, p10, boundary="shroud")
    e12 = proj.add_line(p10, p11, boundary="shroud")
    e13 = proj.add_line(p11, p12, boundary="FR_wall")
    e14 = proj.add_line(p12, p13, boundary="FR_wall")
    e15 = proj.add_line(p13, p14, boundary="FR_wall")
    e16 = proj.add_line(p14, p15, boundary="shroud")
    e17 = proj.add_line(p15, p16, boundary="shroud")
    e18 = proj.add_line(p16, p17, boundary="outlet")
    e19 = proj.add_line(p17, p3, boundary="hub")
    e20 = proj.add_line(p7, p24, boundary="shroud")
    e21 = proj.add_line(p24, p25, boundary="shroud")
    e22 = proj.add_line(p25, p2)

    h19 = proj.add_helper_on_edge(e17, 0.0287873)
    h22 = proj.add_helper_on_edge(e10, 0.0626092)
    h23 = proj.add_helper_on_edge(e10, 0.824935)
    h26 = proj.add_helper_on_edge(e21, 0.0689314)

    c1 = proj.fix(p2)
    c3 = proj.fix(p3)
    c9 = proj.vertical(p3, p7)
    c11 = proj.fix(p7)
    c12 = proj.fix(p8)
    c13 = proj.fix(p9)
    c14 = proj.fix(p11)
    c15 = proj.fix(p13)
    c16 = proj.fix(p14)
    c17 = proj.fix(p15)
    c18 = proj.fix(p17)
    c19 = proj.vertical(p16, p17)
    c20 = proj.horizontal(p15, p16)
    c21 = proj.vertical(p12, p13)
    c22 = proj.horizontal(p11, p12)
    c23 = proj.vertical(p25, p2)
    c24 = proj.vertical(p7, p24)
    c25 = proj.horizontal(p24, p25)
    proj.solve()

    proj.block(curved=False, raycast=True, manual_only=False)
    proj.set_edge_mesh(edge="M4", n=10)
    proj.set_edge_mesh(edge="M14", n=100, h1=0.01, bias_type="Bump")
    proj.set_edge_mesh(edge="M24", n=40, h1=0.05, bias_type="Progression", reverse=True)
    proj.set_edge_mesh(edge="M26", n=10, h1=0.00654196, bias_type="Progression", reverse=True)
    proj.set_edge_mesh(edge="M27", n=40, h1=0.005, bias_type="Bump")
    proj.set_edge_mesh(edge="M28", n=20, h1=0.01, bias_type="Bump")
    proj.set_edge_mesh(edge="M33", n=8, h1=0.01, bias_type="Progression", reverse=True)
    proj.set_edge_mesh(edge="M36", n=20, h1=0.06, bias_type="Bump")
    proj.set_edge_mesh(edge="M37", n=8, h1=0.01, bias_type="Progression", reverse=True)
    proj.set_edge_mesh(edge="M41", n=20, h1=0.01, bias_type="Bump")
    proj.set_edge_mesh(edge="M42", n=50, h1=0.01, bias_type="Bump")
    proj.set_edge_mesh(edge="M44", n=40, h1=0.01, bias_type="Bump")
    proj.set_edge_mesh(edge="M46", n=20, h1=0.01, bias_type="Bump")
    proj.set_edge_mesh(edge="M48", n=40, h1=0.01, bias_type="Bump")
    proj.set_edge_mesh(edge="M49", n=10, h1=0.01, bias_type="Progression")
    proj.set_edge_mesh(edge="M52", n=40, h1=0.15, bias_type="Progression")
    proj.set_boundary("inlet", edge="M4")
    proj.set_boundary("inlet", edge="M53")
    proj.set_boundary("inlet", edge="M55")
    q = proj.quality_summary()
    print(
        f"  -> blocks={q['blocks']}, edges={q['mesh_edges']}, "
        f"worst_skew={q['worst_skew']:.6g}, avg_skew={q['avg_skew']:.6g}"
    )

    json_path = os.path.join(JSON_DIR, f"FR_cl_{clearance}_len_{fr_length}.json")
    msh_path = os.path.join(MSH_DIR, f"FR_cl_{clearance}_len_{fr_length}.msh")

    proj.save_json(json_path)
    proj.export_fluent_msh(msh_path, mode="revolve", angle=10.0, layers=9, axis="Z")


if __name__ == "__main__":
    total = len(clearances) * len(fr_lengths)
    idx = 0
    for cl in clearances:
        for length in fr_lengths:
            idx += 1
            print(f"[{idx}/{total}] Generating cl={cl} um, len={length} mm...")
            generate_case(cl, length)
    print("Done! Generated all 12 JSON and MSH files.")