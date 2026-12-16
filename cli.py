import argparse
import os
import runpy
import sys
from typing import List, Optional

from mesher.api import MeshProject


def _parse_xy(txt: str):
    parts = [float(s.strip()) for s in txt.replace(";", ",").split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 'x,y', got '{txt}'")
    return (parts[0], parts[1])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="AutoHexMesher",
        description="Parametric Sketcher, Block Mesher & Fluent/Gmsh CLI",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # run <script.py>
    sp_run = sub.add_parser("run", help="Run a parametric Python meshing script")
    sp_run.add_argument("script", help="Path to Python script")

    # reset-mesh <in.json> [-o out.json]
    sp_rst = sub.add_parser("reset-mesh", help="Clear helpers, blocks, and mesh settings (preserve sketch)")
    sp_rst.add_argument("input", help="Input .json file")
    sp_rst.add_argument("-o", "--output", default=None, help="Output .json file (default: overwrite input)")

    # block <in.json> [-o out.json]
    sp_blk = sub.add_parser("block", help="Solve constraints and generate quad blocks")
    sp_blk.add_argument("input", help="Input .json file")
    sp_blk.add_argument("-o", "--output", default=None, help="Output .json file (default: overwrite input)")
    sp_blk.add_argument("--curved", action="store_true", help="Use curved internal cuts")
    sp_blk.add_argument("--straight", action="store_true", help="Use straight internal cuts")
    sp_blk.add_argument("--no-raycast", action="store_true", help="Disable ray-casting splits")
    sp_blk.add_argument("--manual", action="store_true", help="Manual helper cuts only")

    # set-mesh <in.json> ...
    sp_sm = sub.add_parser("set-mesh", help="Set N, ratio, 1st cell height, growth, or boundary on mesh edge(s)")
    sp_sm.add_argument("input", help="Input .json file")
    sp_sm.add_argument("-o", "--output", default=None, help="Output .json file (default: overwrite input)")
    sp_sm.add_argument("--edge", default=None, help="Mesh edge tag (e.g. M1) or comma-separated list (M1,M2)")
    sp_sm.add_argument("--sketch-edge", type=int, default=None, help="Original sketch edge ID")
    sp_sm.add_argument("--boundary", default=None, help="Select edges by boundary name")
    sp_sm.add_argument("--near", default=None, help="Select edge closest to 'x,y'")
    sp_sm.add_argument("--n", type=int, default=None, help="Number of cells N")
    sp_sm.add_argument("--ratio", type=float, default=None, help="Progression ratio or Bump coeff")
    sp_sm.add_argument("--h1", type=float, default=None, help="First cell height")
    sp_sm.add_argument("--growth", type=float, default=None, help="Growth ratio")
    sp_sm.add_argument("--bias", choices=("Progression", "Bump"), default="Progression", help="Bias type")
    sp_sm.add_argument("--reverse", action="store_true", help="Reverse Progression bias direction")
    sp_sm.add_argument("--bnd", default=None, help="Assign boundary patch name")

    # replicate <in.json> -o out.json --count N --dx DX [--dy DY]
    sp_rep = sub.add_parser("replicate", help="Linearly replicate sketch + blocks + mesh N times")
    sp_rep.add_argument("input", help="Input unit .json file")
    sp_rep.add_argument("-o", "--output", default=None, help="Output .json file (default: overwrite input)")
    sp_rep.add_argument("--count", type=int, required=True, help="Number of copies")
    sp_rep.add_argument("--dx", type=float, required=True, help="Pitch X (Z)")
    sp_rep.add_argument("--dy", type=float, default=0.0, help="Pitch Y (R)")

    # export-msh / export-geo
    for cmd_name, help_txt in (
        ("export-msh", "Export structured ANSYS Fluent .msh directly"),
        ("export-geo", "Export Gmsh .geo script"),
    ):
        sp_ex = sub.add_parser(cmd_name, help=help_txt)
        sp_ex.add_argument("input", help="Input .json file")
        sp_ex.add_argument("-o", "--output", required=True, help="Output file path")
        sp_ex.add_argument("--mode", choices=("2d", "extrude", "revolve"), default=None)
        sp_ex.add_argument("--length", type=float, default=None, help="Extrude length")
        sp_ex.add_argument("--angle", type=float, default=None, help="Revolve angle (degrees)")
        sp_ex.add_argument("--layers", type=int, default=None, help="Extrude/Revolve layers")
        sp_ex.add_argument("--axis", choices=("X", "Y", "Z"), default=None)
        sp_ex.add_argument("--no-caps", action="store_true", help="Omit start/end cap patches")
        sp_ex.add_argument("--sketch-unit", choices=("um", "mm", "cm", "m", "in", "ft"), default=None)
        sp_ex.add_argument("--export-unit", choices=("um", "mm", "cm", "m", "in", "ft"), default=None)

    # info <in.json>
    sp_info = sub.add_parser("info", help="Print sketch, blocks, and mesh edge summary")
    sp_info.add_argument("input", help="Input .json file")

    return p


def run_cli(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "run":
        script_path = os.path.abspath(args.script)
        proj_root = os.path.dirname(os.path.abspath(__file__))
        if proj_root not in sys.path:
            sys.path.insert(0, proj_root)
        runpy.run_path(script_path, run_name="__main__")
        return 0

    if args.cmd == "reset-mesh":
        proj = MeshProject.load_json(args.input)
        proj.reset_mesh()
        out_path = args.output or args.input
        proj.save_json(out_path)
        print(f"Reset mesh (preserved sketch: {len(proj.sketch.points)} pts, {len(proj.sketch.edges)} edges) -> {out_path}")
        return 0

    if args.cmd == "block":
        proj = MeshProject.load_json(args.input)
        curved = True if args.curved else (False if args.straight else None)
        raycast = False if args.no_raycast else None
        manual = True if args.manual else None
        nb = proj.block(curved=curved, raycast=raycast, manual_only=manual)
        out_path = args.output or args.input
        proj.save_json(out_path)
        q = proj.quality_summary()
        print(f"Blocked: {nb} quad blocks | {q['mesh_edges']} mesh edges | worst skew={q['worst_skew']:.3f} -> {out_path}")
        return 0

    if args.cmd == "set-mesh":
        proj = MeshProject.load_json(args.input)
        edge_arg = [s.strip() for s in args.edge.split(",")] if args.edge else None
        near_pt = _parse_xy(args.near) if args.near else None
        if any(v is not None for v in (args.n, args.ratio, args.h1, args.growth)):
            idxs = proj.set_edge_mesh(
                edge=edge_arg,
                sketch_edge=args.sketch_edge,
                boundary=args.boundary,
                near=near_pt,
                n=args.n,
                ratio=args.ratio,
                h1=args.h1,
                growth=args.growth,
                bias_type=args.bias,
                reverse=args.reverse,
            )
            print(f"Updated mesh parameters on: {', '.join('M' + str(i + 1) for i in idxs)}")
        if args.bnd:
            b_idxs = proj.set_boundary(
                args.bnd,
                sketch_edge=args.sketch_edge,
                edge=edge_arg,
                near=near_pt,
            )
            print(f"Assigned boundary '{args.bnd}' on: {', '.join('M' + str(i + 1) for i in b_idxs)}")
        out_path = args.output or args.input
        proj.save_json(out_path)
        return 0

    if args.cmd == "replicate":
        proj = MeshProject.load_json(args.input)
        proj.replicate_linear(args.count, args.dx, args.dy)
        out_path = args.output or args.input
        proj.save_json(out_path)
        q = proj.quality_summary()
        print(f"Replicated x{args.count} ({args.dx}, {args.dy}): {q['blocks']} blocks, {q['mesh_edges']} mesh edges -> {out_path}")
        return 0

    if args.cmd in ("export-msh", "export-geo"):
        proj = MeshProject.load_json(args.input)
        if args.sketch_unit:
            proj.sketch_unit = args.sketch_unit
        if args.export_unit:
            proj.export_unit = args.export_unit
        caps = False if args.no_caps else None
        if args.cmd == "export-geo":
            proj.export_geo(
                args.output,
                mode=args.mode,
                length=args.length,
                angle=args.angle,
                layers=args.layers,
                axis=args.axis,
                include_caps=caps,
            )
            print(f"Exported .geo -> {args.output}")
        else:
            info = proj.export_fluent_msh(
                args.output,
                mode=args.mode,
                length=args.length,
                angle=args.angle,
                layers=args.layers,
                axis=args.axis,
                include_caps=caps,
                verbose=True,
            )
            print(f"Exported Fluent .msh ({info['total_cells']} cells, {info['n_nodes']} nodes) -> {args.output}")
        return 0

    if args.cmd == "info":
        proj = MeshProject.load_json(args.input)
        n_real_pts = sum(1 for p in proj.sketch.points.values() if not p.is_ctrl and not p.is_helper)
        n_help_pts = sum(1 for p in proj.sketch.points.values() if p.is_helper)
        n_real_e = sum(1 for e in proj.sketch.edges.values() if not e.construction)
        n_help_e = sum(1 for e in proj.sketch.edges.values() if e.construction)
        print(f"Sketch: {n_real_pts} vertices, {n_real_e} edges, {len(proj.sketch.constraints)} constraints | {n_help_pts} helper pts, {n_help_e} helper lines")
        if proj.mesh_topo is None:
            print("Blocks: none (not blocked)")
            return 0
        q = proj.quality_summary()
        print(f"Blocks: {q['blocks']} | Mesh Edges: {q['mesh_edges']} | Worst Skew: {q['worst_skew']:.3f} | Avg Skew: {q['avg_skew']:.3f}")
        for row in proj.edge_info():
            kind_tag = f"OUT[{row['boundary'] or 'unnamed'}]" if row["outer"] else "INT"
            print(
                f"  {row['tag']:>4s} {kind_tag:<16s} L={row['length']:.4g} | N={row['n']} | h1={row['h1']:.4g} | ratio={row['ratio']:.4g} ({row['bias_type']})"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(run_cli())
