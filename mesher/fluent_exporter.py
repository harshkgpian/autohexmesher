"""
ANSYS Fluent ASCII MSH Exporter
Supports BOTH:
  1. Direct Python structured Quad/Hex export from QuadBlocks (NO Gmsh required!)
  2. Gmsh MSH v2 -> ANSYS Fluent ASCII MSH converter
"""

import math
import os
import re
import time
from typing import Any, Dict, List, Tuple

from mesher.geometry import dist
from mesher.transfinite import MeshTopology, graded_params


def clean_patch_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name.strip())


def parse_gmsh_v2(filepath: str):
    nodes_dict: Dict[int, Tuple[float, float, float]] = {}
    elements: List[Dict[str, Any]] = []
    physical_names: Dict[int, str] = {}

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        section = None
        for line in f:
            line_str = line.strip()
            if not line_str or line_str.startswith("$End"):
                section = None
                continue
            if line_str.startswith("$"):
                section = line_str
                continue

            if section == "$PhysicalNames":
                parts = line_str.split()
                if len(parts) >= 3 and '"' in line_str:
                    try:
                        phys_id = int(parts[1])
                        name = line_str[line_str.find('"') + 1 : line_str.rfind('"')]
                        physical_names[phys_id] = name
                    except ValueError:
                        pass

            elif section == "$Nodes":
                parts = line_str.split()
                if len(parts) == 4:
                    try:
                        nid = int(parts[0])
                        nodes_dict[nid] = (float(parts[1]), float(parts[2]), float(parts[3]))
                    except ValueError:
                        pass

            elif section == "$Elements":
                parts = line_str.split()
                if len(parts) > 5:
                    try:
                        elm_type = int(parts[1])
                        num_tags = int(parts[2])
                        rest = parts[3:]
                        active_tags = [int(x) for x in rest[:num_tags]]
                        node_ids = [int(x) for x in rest[num_tags:]]
                        phys_tag = active_tags[0] if active_tags else 0

                        if elm_type == 11:
                            elm_type, node_ids = 4, node_ids[:4]
                        elif elm_type == 9:
                            elm_type, node_ids = 2, node_ids[:3]
                        elif elm_type in (10, 16):
                            elm_type, node_ids = 3, node_ids[:4]
                        elif elm_type in (12, 17):
                            elm_type, node_ids = 5, node_ids[:8]
                        elif elm_type in (13, 18):
                            elm_type, node_ids = 6, node_ids[:6]

                        if elm_type in (1, 2, 3, 4, 5, 6, 7):
                            elements.append({
                                "type": elm_type,
                                "phys_tag": phys_tag,
                                "nodes": node_ids,
                            })
                    except (ValueError, IndexError):
                        pass

    return nodes_dict, elements, physical_names


def compute_face_center(face_nodes, points):
    k = len(face_nodes)
    return [
        sum(points[n][0] for n in face_nodes) / k,
        sum(points[n][1] for n in face_nodes) / k,
        sum(points[n][2] for n in face_nodes) / k,
    ]


def compute_cell_center(cell_nodes, points):
    k = len(cell_nodes)
    return [
        sum(points[n][0] for n in cell_nodes) / k,
        sum(points[n][1] for n in cell_nodes) / k,
        sum(points[n][2] for n in cell_nodes) / k,
    ]


def compute_face_area_3d(face_nodes, points):
    nx = ny = nz = 0.0
    n = len(face_nodes)
    for i in range(n):
        p1 = points[face_nodes[i]]
        p2 = points[face_nodes[(i + 1) % n]]
        nx += (p1[1] - p2[1]) * (p1[2] + p2[2])
        ny += (p1[2] - p2[2]) * (p1[0] + p2[0])
        nz += (p1[0] - p2[0]) * (p1[1] + p2[1])
    return 0.5 * math.sqrt(nx * nx + ny * ny + nz * nz)


def compute_face_normal_3d(face_nodes, points):
    nx = ny = nz = 0.0
    n = len(face_nodes)
    for i in range(n):
        p1 = points[face_nodes[i]]
        p2 = points[face_nodes[(i + 1) % n]]
        nx += (p1[1] - p2[1]) * (p1[2] + p2[2])
        ny += (p1[2] - p2[2]) * (p1[0] + p2[0])
        nz += (p1[0] - p2[0]) * (p1[1] + p2[1])
    return [nx, ny, nz]


def compute_face_normal_2d(face_nodes, points):
    p0 = points[face_nodes[0]]
    p1 = points[face_nodes[1]]
    return [p1[1] - p0[1], -(p1[0] - p0[0]), 0.0]


def map_fluent_bc(patch_name: str) -> Tuple[int, str]:
    n = patch_name.lower()
    if "velocity" in n or "inlet" in n:
        if "pressure" in n:
            return 4, "pressure-inlet"
        return 10, "velocity-inlet"
    elif "outlet" in n or "outflow" in n:
        return 5, "pressure-outlet"
    elif "sym" in n or "empty" in n:
        return 7, "symmetry"
    elif "interface" in n or "ami" in n:
        return 36, "interface"
    elif "periodic" in n or "cyclic" in n:
        return 12, "periodic"
    elif "interior" in n or "internal" in n:
        return 2, "interior"
    else:
        return 3, "wall"


def get_element_faces(t_type: int, vn: List[int]):
    if t_type == 4:
        return [
            (vn[0], vn[2], vn[1]), (vn[0], vn[1], vn[3]),
            (vn[1], vn[2], vn[3]), (vn[2], vn[0], vn[3]),
        ]
    elif t_type == 5:
        return [
            (vn[0], vn[3], vn[2], vn[1]), (vn[4], vn[5], vn[6], vn[7]),
            (vn[0], vn[1], vn[5], vn[4]), (vn[1], vn[2], vn[6], vn[5]),
            (vn[2], vn[3], vn[7], vn[6]), (vn[3], vn[0], vn[4], vn[7]),
        ]
    elif t_type == 6:
        return [
            (vn[0], vn[2], vn[1]), (vn[3], vn[4], vn[5]),
            (vn[0], vn[1], vn[4], vn[3]), (vn[1], vn[2], vn[5], vn[4]),
            (vn[2], vn[0], vn[3], vn[5]),
        ]
    elif t_type == 7:
        return [
            (vn[0], vn[3], vn[2], vn[1]), (vn[0], vn[1], vn[4]),
            (vn[1], vn[2], vn[4]), (vn[2], vn[3], vn[4]), (vn[3], vn[0], vn[4]),
        ]
    elif t_type in (2, 3):
        return [(vn[i], vn[(i + 1) % len(vn)]) for i in range(len(vn))]
    return []


def _write_fluent_msh_core(
    dim: int,
    points: List[Tuple[float, float, float]],
    ordered_cells: List[dict],
    cell_zone_ranges: Dict[str, dict],
    bnd_face_to_patch: Dict[tuple, str],
    bnd_centers_by_patch: List[Tuple[List[float], str]],
    output_msh: str,
    verbose: bool = True,
    unit_label: str = "",
) -> Dict[str, Any]:
    n_nodes = len(points)
    total_cells = len(ordered_cells)
    cell_type_to_fluent = {1: 0, 2: 1, 3: 3, 4: 2, 5: 4, 6: 6, 7: 5}

    all_faces = {}
    for c_id, vol in enumerate(ordered_cells, start=1):
        for f in get_element_faces(vol["type"], vol["nodes"]):
            key = tuple(sorted(f))
            if key not in all_faces:
                all_faces[key] = {"nodes": list(f), "c0": c_id, "c1": 0}
            else:
                all_faces[key]["c1"] = c_id

    oriented_internal_faces = []
    patch_faces_grouped: Dict[str, List[dict]] = {}
    unmatched_count = 0

    xs = [pt[0] for pt in points]
    ys = [pt[1] for pt in points]
    zs = [pt[2] for pt in points]
    diag = math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2 + (max(zs) - min(zs)) ** 2)
    match_tol = max(diag * 1e-5, 1e-7)

    for key, f_data in all_faces.items():
        c0 = f_data["c0"]
        c1 = f_data["c1"]
        fn = f_data["nodes"]

        fc = compute_face_center(fn, points)
        cc0 = compute_cell_center(ordered_cells[c0 - 1]["nodes"], points)
        norm = compute_face_normal_3d(fn, points) if dim == 3 else compute_face_normal_2d(fn, points)
        dot = (fc[0] - cc0[0]) * norm[0] + (fc[1] - cc0[1]) * norm[1] + (fc[2] - cc0[2]) * norm[2]
        if dot < 0.0:
            fn = fn[::-1]

        if c1 != 0:
            oriented_internal_faces.append({"nodes": fn, "c0": c0, "c1": c1})
        else:
            p_name = bnd_face_to_patch.get(key, None)
            if not p_name and bnd_centers_by_patch:
                best_dist = 1e9
                best_patch = None
                for bc, b_patch in bnd_centers_by_patch:
                    d = math.sqrt((fc[0] - bc[0]) ** 2 + (fc[1] - bc[1]) ** 2 + (fc[2] - bc[2]) ** 2)
                    if d < best_dist:
                        best_dist = d
                        best_patch = b_patch
                if best_dist <= match_tol:
                    p_name = best_patch

            if not p_name:
                p_name = "default-wall"
                unmatched_count += 1

            area = compute_face_area_3d(fn, points) if dim == 3 else 1.0
            patch_faces_grouped.setdefault(p_name, []).append({
                "nodes": fn,
                "c0": c0,
                "c1": 0,
                "center": fc,
                "area": area,
            })

    total_faces = len(oriented_internal_faces) + sum(len(fl) for fl in patch_faces_grouped.values())

    if verbose:
        print("=" * 72)
        print(f"ANSYS Fluent Export Summary ({dim}D | Nodes: {n_nodes:,} | Cells: {total_cells:,})")
        for p_name, flist in sorted(patch_faces_grouped.items()):
            areas = [f["area"] for f in flist]
            print(f"  Zone '{p_name}': {len(flist):,} faces | area [{min(areas):.3e}, {max(areas):.3e}]")
        if unmatched_count > 0:
            print(f"  NOTE: {unmatched_count} faces routed to 'default-wall'.")
        print("=" * 72)

    os.makedirs(os.path.dirname(os.path.abspath(output_msh)), exist_ok=True)
    hdr = f'(0 "ANSYS Fluent MSH File | Units: {unit_label}")\n' if unit_label else '(0 "ANSYS Fluent MSH File")\n'
    with open(output_msh, "w", encoding="utf-8") as f:
        f.write(hdr)
        f.write(f"(2 {dim})\n\n")

        f.write('(0 "Header declarations for total Nodes, Cells, Faces")\n')
        f.write(f"(10 (0 1 {n_nodes:x} 0 {dim}))\n")
        f.write(f"(12 (0 1 {total_cells:x} 0))\n")
        f.write(f"(13 (0 1 {total_faces:x} 0))\n\n")

        f.write('(0 "Node Coordinates")\n')
        f.write(f"(10 (1 1 {n_nodes:x} 1 {dim})(\n")
        for pt in points:
            if dim == 3:
                f.write(f"  {pt[0]:.16e}  {pt[1]:.16e}  {pt[2]:.16e}\n")
            else:
                f.write(f"  {pt[0]:.16e}  {pt[1]:.16e}\n")
        f.write("))\n\n")

        f.write('(0 "Cell Zones")\n')
        zone_id = 1
        zone_meta = []
        for z_name, z_info in cell_zone_ranges.items():
            s_c = z_info["start"]
            e_c = z_info["end"]
            cells_in_z = ordered_cells[s_c - 1 : e_c]
            types = set(c["type"] for c in cells_in_z)

            cname = z_name.replace(" ", "_").replace('"', "")
            zone_meta.append((zone_id, "fluid", cname))

            if len(types) == 1:
                el_t = list(types)[0]
                fluent_t = cell_type_to_fluent.get(el_t, 0)
                f.write(f"(12 ({zone_id:x} {s_c:x} {e_c:x} 1 {fluent_t:x}))\n")
            else:
                f.write(f"(12 ({zone_id:x} {s_c:x} {e_c:x} 1 0)(\n")
                t_seq = " ".join(str(cell_type_to_fluent.get(c["type"], 0)) for c in cells_in_z)
                f.write(f"  {t_seq}\n))\n")
            zone_id += 1

        f.write('\n(0 "Face Zones")\n')
        curr_face_id = 1

        if oriented_internal_faces:
            n_int = len(oriented_internal_faces)
            f_start = curr_face_id
            f_end = curr_face_id + n_int - 1
            f.write(f"(13 ({zone_id:x} {f_start:x} {f_end:x} 2 0)(\n")
            for face in oriented_internal_faces:
                fn = [x + 1 for x in face["nodes"]]
                node_hex = " ".join(f"{n:x}" for n in fn)
                f.write(f"  {len(fn):x} {node_hex} {face['c0']:x} {face['c1']:x}\n")
            f.write("))\n")
            zone_meta.append((zone_id, "interior", "interior-zone"))
            zone_id += 1
            curr_face_id = f_end + 1

        for p_name, faces in sorted(patch_faces_grouped.items()):
            if not faces:
                continue
            n_p = len(faces)
            f_start = curr_face_id
            f_end = curr_face_id + n_p - 1
            bc_code, z_type = map_fluent_bc(p_name)
            cpname = p_name.replace(" ", "_").replace('"', "")

            f.write(f"(13 ({zone_id:x} {f_start:x} {f_end:x} {bc_code:x} 0)(\n")
            for face in faces:
                fn = [x + 1 for x in face["nodes"]]
                node_hex = " ".join(f"{n:x}" for n in fn)
                f.write(f"  {len(fn):x} {node_hex} {face['c0']:x} 0\n")
            f.write("))\n")
            zone_meta.append((zone_id, z_type, cpname))
            zone_id += 1
            curr_face_id = f_end + 1

        f.write('\n(0 "Zone Names and Types")\n')
        for zid, ztype, zname in zone_meta:
            f.write(f"(45 ({zid} {ztype} {zname})())\n")

    return {
        "dim": dim,
        "n_nodes": n_nodes,
        "total_cells": total_cells,
        "total_faces": total_faces,
        "zones": {k: len(v) for k, v in patch_faces_grouped.items()},
        "unmatched": unmatched_count,
        "output_msh": output_msh,
    }


def convert_gmsh_to_fluent(input_msh: str, output_msh: str, verbose: bool = True) -> Dict[str, Any]:
    nodes_dict, raw_elements, physical_names = parse_gmsh_v2(input_msh)
    if not nodes_dict:
        raise ValueError("No nodes found in Gmsh MSH v2 file.")

    used_gmsh_nids = sorted(set(n for el in raw_elements for n in el["nodes"]))
    gmsh_to_compact = {gid: idx for idx, gid in enumerate(used_gmsh_nids)}
    points = [nodes_dict[gid] for gid in used_gmsh_nids]

    for el in raw_elements:
        el["nodes"] = [gmsh_to_compact[n] for n in el["nodes"]]

    volumes = [el for el in raw_elements if el["type"] in (4, 5, 6, 7)]
    boundary_elements = [el for el in raw_elements if el["type"] in (2, 3)]
    dim = 3
    if not volumes:
        dim = 2
        volumes = [el for el in raw_elements if el["type"] in (2, 3)]
        boundary_elements = [el for el in raw_elements if el["type"] == 1]
    if not volumes:
        raise ValueError("No domain cells found in Gmsh MSH v2 file.")

    cell_zones: Dict[str, List[dict]] = {}
    for vol in volumes:
        name = physical_names.get(vol["phys_tag"], f"fluid_{vol['phys_tag']}")
        cell_zones.setdefault(name, []).append(vol)

    ordered_cells = []
    cell_zone_ranges = {}
    curr = 1
    for z_name, c_list in cell_zones.items():
        ordered_cells.extend(c_list)
        cell_zone_ranges[z_name] = {"start": curr, "end": curr + len(c_list) - 1, "count": len(c_list)}
        curr += len(c_list)

    bnd_face_to_patch = {}
    bnd_centers_by_patch = []
    for b_el in boundary_elements:
        p_name = physical_names.get(b_el["phys_tag"], f"patch_{b_el['phys_tag']}")
        key = tuple(sorted(b_el["nodes"]))
        if key not in bnd_face_to_patch:
            bnd_face_to_patch[key] = p_name
        bnd_centers_by_patch.append((compute_face_center(b_el["nodes"], points), p_name))

    return _write_fluent_msh_core(
        dim, points, ordered_cells, cell_zone_ranges,
        bnd_face_to_patch, bnd_centers_by_patch, output_msh, verbose=verbose
    )


def export_direct_fluent_msh(
    topo: MeshTopology,
    settings: List[dict],
    opts: dict,
    output_msh: str,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Generates a conformal structured Quad (2D) or Hex (3D Extrude / Revolve)
    ANSYS Fluent ASCII .msh directly in Python from QuadBlocks (NO Gmsh required).
    """
    t0 = time.perf_counter()

    # 1) Build 2D conformal node pool & edge node sequences
    pts2: List[Tuple[float, float]] = [(x, y) for x, y in topo.verts]
    corner_nid = list(range(len(topo.verts)))
    edge_inner_nids: List[List[int]] = []

    for e_idx, edge in enumerate(topo.edges):
        s = settings[e_idx]
        n = max(1, int(s["n"]))
        params = graded_params(n, float(s["ratio"]), str(s["type"]))
        inner = []
        for k in range(1, n):
            px, py = edge.eval_u(params[k])
            inner.append(len(pts2))
            pts2.append((px, py))
        edge_inner_nids.append(inner)

    def edge_seq(e_idx: int, sign: int) -> List[int]:
        va, vb = topo.edge_v[e_idx]
        seq = [corner_nid[va]] + edge_inner_nids[e_idx] + [corner_nid[vb]]
        return seq if sign > 0 else list(reversed(seq))

    # 2) Build Coons-patch 2D interior grids per QuadBlock
    quads_2d: List[Tuple[int, int, int, int]] = []
    for b_idx, blk in enumerate(topo.blocks):
        loop = topo.block_loops[b_idx]
        if len(loop) != 4:
            raise ValueError(f"Block {b_idx+1} has {len(loop)} sides (needs 4 for direct structured Fluent export).")
        e_u, s_u = loop[0]
        e_v, s_v = loop[1]
        e_t, s_t = loop[2]
        e_l, s_l = loop[3]

        nu = int(settings[e_u]["n"])
        nv = int(settings[e_v]["n"])
        bot_seq = edge_seq(e_u, s_u)
        right_seq = edge_seq(e_v, s_v)
        top_seq = list(reversed(edge_seq(e_t, s_t)))
        left_seq = list(reversed(edge_seq(e_l, s_l)))

        ru = float(settings[e_u]["ratio"])
        bu = str(settings[e_u]["type"])
        if bu != "Bump" and s_u < 0:
            ru = 1.0 / max(1e-5, ru)
        rv = float(settings[e_v]["ratio"])
        bv = str(settings[e_v]["type"])
        if bv != "Bump" and s_v < 0:
            rv = 1.0 / max(1e-5, rv)

        u_params = graded_params(nu, ru, bu)
        v_params = graded_params(nv, rv, bv)

        p00 = pts2[bot_seq[0]]
        p10 = pts2[bot_seq[nu]]
        p11 = pts2[top_seq[nu]]
        p01 = pts2[top_seq[0]]

        grid = [[0] * (nv + 1) for _ in range(nu + 1)]
        for i in range(nu + 1):
            grid[i][0] = bot_seq[i]
            grid[i][nv] = top_seq[i]
        for j in range(nv + 1):
            grid[0][j] = left_seq[j]
            grid[nu][j] = right_seq[j]

        for i in range(1, nu):
            u = u_params[i]
            cb = pts2[bot_seq[i]]
            ct = pts2[top_seq[i]]
            for j in range(1, nv):
                v = v_params[j]
                cl = pts2[left_seq[j]]
                cr = pts2[right_seq[j]]
                x = (
                    (1.0 - v) * cb[0] + v * ct[0] + (1.0 - u) * cl[0] + u * cr[0]
                    - ((1.0 - u) * (1.0 - v) * p00[0] + u * (1.0 - v) * p10[0] + u * v * p11[0] + (1.0 - u) * v * p01[0])
                )
                y = (
                    (1.0 - v) * cb[1] + v * ct[1] + (1.0 - u) * cl[1] + u * cr[1]
                    - ((1.0 - u) * (1.0 - v) * p00[1] + u * (1.0 - v) * p10[1] + u * v * p11[1] + (1.0 - u) * v * p01[1])
                )
                grid[i][j] = len(pts2)
                pts2.append((x, y))

        for i in range(nu):
            for j in range(nv):
                quads_2d.append((grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]))

    scale = float(opts.get("export_scale", 1.0))
    unit_lbl = str(opts.get("export_unit", ""))

    mode = opts["mode"]
    if mode == "2d":
        points3 = [(x * scale, y * scale, 0.0) for x, y in pts2]
        cells = [{"type": 3, "nodes": list(q)} for q in quads_2d]
        ranges = {"domain": {"start": 1, "end": len(cells), "count": len(cells)}}
        bnd_map: Dict[tuple, str] = {}
        for e_idx in range(len(topo.edges)):
            if not topo.is_outer_edge(e_idx):
                continue
            pname = clean_patch_name(settings[e_idx]["name"]) or "default-wall"
            seq = edge_seq(e_idx, 1)
            for k in range(len(seq) - 1):
                bnd_map[tuple(sorted((seq[k], seq[k + 1])))] = pname
        info = _write_fluent_msh_core(
            2, points3, cells, ranges, bnd_map, [], output_msh, verbose=verbose, unit_label=unit_lbl
        )
        info["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        return info

    # 3) 3D Extrude / Revolve
    layers = max(1, int(opts["layers"]))
    points3: List[Tuple[float, float, float]] = []
    layer_nid: List[List[int]] = [[0] * len(pts2) for _ in range(layers + 1)]

    if mode == "extrude":
        dz = float(opts["length"])
        for k in range(layers + 1):
            zk = dz * (k / layers)
            for idx2, (x, y) in enumerate(pts2):
                layer_nid[k][idx2] = len(points3)
                points3.append((x, y, zk))
        is_full_360 = False
    else:
        ang_deg = float(opts["angle"])
        ang_rad = math.radians(ang_deg)
        axis = opts.get("axis", "Z")
        is_full_360 = abs(abs(ang_deg) - 360.0) < 1e-3
        if is_full_360 and layers < 3:
            raise ValueError("Full 360 deg revolve requires Z-Layers >= 3.")
        ax_tol = max(1e-12, 1e-7 * topo.diag)
        axis_shared: Dict[int, int] = {}

        for k in range(layers + 1):
            if is_full_360 and k == layers:
                layer_nid[k] = list(layer_nid[0])
                continue
            th = ang_rad * (k / layers)
            c, s = math.cos(th), math.sin(th)
            for idx2, (x, y) in enumerate(pts2):
                if axis == "X":
                    on_axis = abs(y) < ax_tol
                    px, py, pz = x, y * c, y * s
                elif axis == "Y":
                    # Y-Z plane (0, y, x) revolved around Y-axis (0, 1, 0)
                    on_axis = abs(x) < ax_tol
                    px, py, pz = x * s, y, x * c
                elif axis == "Z (R=X)":
                    on_axis = abs(x) < ax_tol
                    px, py, pz = x * c, x * s, y
                else:  # "Z" or "Z (R=Y)": Y-Z plane (0, y, x) revolved around Z-axis (0, 0, 1)
                    on_axis = abs(y) < ax_tol
                    px, py, pz = -y * s, y * c, x

                if on_axis and idx2 in axis_shared:
                    layer_nid[k][idx2] = axis_shared[idx2]
                    continue
                nid3 = len(points3)
                points3.append((px, py, pz))
                layer_nid[k][idx2] = nid3
                if on_axis:
                    axis_shared[idx2] = nid3

    cells = []
    for k in range(layers):
        l0 = layer_nid[k]
        l1 = layer_nid[k + 1]
        for a, b, c, d in quads_2d:
            bot = [l0[a], l0[b], l0[c], l0[d]]
            top = [l1[a], l1[b], l1[c], l1[d]]
            u_bot = []
            for v in bot:
                if v not in u_bot:
                    u_bot.append(v)
            u_top = []
            for v in top:
                if v not in u_top:
                    u_top.append(v)
            if len(u_bot) == 4 and len(u_top) == 4 and len(set(u_bot) & set(u_top)) == 0:
                cells.append({"type": 5, "nodes": bot + top})
            else:
                # Axis-collapsed prism/wedge support
                uniq = list(dict.fromkeys(bot + top))
                if len(uniq) == 6:
                    cells.append({"type": 6, "nodes": uniq})

    ranges = {"domain": {"start": 1, "end": len(cells), "count": len(cells)}}

    bnd_map: Dict[tuple, str] = {}
    if opts.get("include_caps", True) and not is_full_360:
        l0 = layer_nid[0]
        ln = layer_nid[layers]
        for a, b, c, d in quads_2d:
            bnd_map[tuple(sorted((l0[a], l0[b], l0[c], l0[d])))] = "start"
            bnd_map[tuple(sorted((ln[a], ln[b], ln[c], ln[d])))] = "end"

    for e_idx in range(len(topo.edges)):
        if not topo.is_outer_edge(e_idx):
            continue
        pname = clean_patch_name(settings[e_idx]["name"]) or "default-wall"
        seq = edge_seq(e_idx, 1)
        for s_k in range(len(seq) - 1):
            u0, u1 = seq[s_k], seq[s_k + 1]
            for k in range(layers):
                f_nodes = (layer_nid[k][u0], layer_nid[k][u1], layer_nid[k + 1][u1], layer_nid[k + 1][u0])
                if len(set(f_nodes)) >= 3:
                    bnd_map[tuple(sorted(set(f_nodes)))] = pname

    if abs(scale - 1.0) > 1e-12:
        points3 = [(px * scale, py * scale, pz * scale) for px, py, pz in points3]

    info = _write_fluent_msh_core(
        3, points3, cells, ranges, bnd_map, [], output_msh, verbose=verbose, unit_label=unit_lbl
    )
    info["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
    return info
