import json
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from mesher.fluent_exporter import export_direct_fluent_msh
from mesher.gmsh_exporter import clean_name
from mesher.macro_recorder import MacroRecorder, generate_script_from_state


class ProjectMacroMixin:
    """
    Modular mixin for Project Folder management (JSON + Fluent .msh + Macro .py)
    and live Macro Recording / Script Viewer.
    """

    def _init_project_macro(self):
        if getattr(self, "_pm_initialized", False):
            return
        self._pm_initialized = True
        self.project_dir: Optional[str] = None
        self.project_name_var = tk.StringVar(value="project")
        self._macro = MacroRecorder()

        if hasattr(self, "sketch") and not getattr(self.sketch, "_macro_wrapped", False):
            _orig_push_undo = self.sketch.push_undo

            def _wrapped_push_undo():
                _orig_push_undo()
                if self._macro.recording:
                    self._macro.push_undo()

            self.sketch.push_undo = _wrapped_push_undo
            self.sketch._macro_wrapped = True

    @property
    def macro(self) -> MacroRecorder:
        if not getattr(self, "_pm_initialized", False):
            self._init_project_macro()
        return self._macro

    def _build_project_macro_bar(self):
        if hasattr(self, "rec_btn"):
            return
        self._init_project_macro()

        tb4 = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        tb4.pack(fill=tk.X)

        ttk.Label(tb4, text="Project:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(tb4, text="Select Folder...", command=self.select_project_folder).pack(side=tk.LEFT, padx=2)
        self.proj_folder_lbl = ttk.Label(tb4, text="[No Folder]", font=("Consolas", 8), foreground="#495057")
        self.proj_folder_lbl.pack(side=tk.LEFT, padx=(4, 6))
        ttk.Label(tb4, text="Name:").pack(side=tk.LEFT)
        ttk.Entry(tb4, textvariable=self.project_name_var, width=14).pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(tb4, text="Save Project", command=self.save_project).pack(side=tk.LEFT, padx=2)

        ttk.Separator(tb4, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Label(tb4, text="Macro:", font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        self.rec_btn = ttk.Button(tb4, text="Rec Macro", width=11, command=self.toggle_macro_recording)
        self.rec_btn.pack(side=tk.LEFT, padx=2)
        ttk.Button(tb4, text="View Macro", command=self.view_macro_dialog).pack(side=tk.LEFT, padx=2)
        ttk.Button(tb4, text="Save Macro", command=self.save_macro_dialog).pack(side=tk.LEFT, padx=2)
        self.macro_lbl = ttk.Label(tb4, text="Idle", font=("Consolas", 8), foreground="#495057")
        self.macro_lbl.pack(side=tk.LEFT, padx=(6, 0))

    def _current_export_opts(self) -> dict:
        mode = self.m_mode_var.get()
        try:
            ang_val = float(self.m_len_var.get())
        except (ValueError, tk.TclError):
            ang_val = 90.0
        try:
            lay = max(1, int(self.m_layers_var.get()))
        except (ValueError, tk.TclError):
            lay = 12
        is_full_360 = (mode == "revolve" and abs(abs(ang_val) - 360.0) < 1e-3)
        return {
            "mode": mode,
            "length": ang_val,
            "angle": ang_val,
            "layers": lay,
            "axis": self.m_axis_var.get(),
            "include_caps": False if is_full_360 else bool(self.m_caps_var.get()),
            "export_scale": self._export_scale(),
            "sketch_unit": self.sketch_unit_var.get(),
            "export_unit": self.export_unit_var.get(),
        }

    def _build_macro_text(self, json_path: Optional[str] = None, msh_path: Optional[str] = None) -> str:
        su = self.sketch_unit_var.get()
        eu = self.export_unit_var.get()
        if self.macro.has_steps():
            return self.macro.build_script(sketch_unit=su, export_unit=eu, json_path=json_path)
        return generate_script_from_state(
            sketch=self.sketch,
            has_blocks=bool(self.cached_blocks),
            curved_cuts=(self.block_cut_mode.get() == "Curved Blocks"),
            allow_raycast=bool(self.allow_raycast.get()),
            manual_only=bool(self.manual_blocking.get()),
            user_n=self.user_n,
            user_grad=self.user_grad,
            user_bias_type=self.user_bias_type,
            boundary_names=self.boundary_names,
            sketch_boundary_names=self.sketch_boundary_names,
            mesh_topo=self.mesh_topo,
            opts=self._current_export_opts(),
            json_path=json_path,
            msh_path=msh_path,
        )

    def _update_macro_ui(self):
        if not hasattr(self, "rec_btn"):
            return
        n_steps = self.macro.step_count()
        if self.macro.recording:
            self.rec_btn.config(text="Stop Rec")
            self.macro_lbl.config(text=f"REC ({n_steps} steps)", foreground="#c92a2a")
        else:
            self.rec_btn.config(text="Rec Macro")
            if n_steps > 0:
                self.macro_lbl.config(text=f"Paused ({n_steps} steps)", foreground="#0b5ed7")
            else:
                self.macro_lbl.config(text="Idle (Snapshot ready)", foreground="#495057")

    def _write_project_json(self, path: str):
        if hasattr(self, "_save_json_to_path"):
            self._save_json_to_path(path)
            return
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
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def select_project_folder(self) -> Optional[str]:
        self._init_project_macro()
        folder = filedialog.askdirectory(
            title="Select Project Folder",
            initialdir=self.project_dir or os.getcwd(),
            parent=self.root,
        )
        if not folder:
            return None
        self.project_dir = folder
        folder_base = os.path.basename(os.path.normpath(folder)) or "project"
        if hasattr(self, "proj_folder_lbl"):
            self.proj_folder_lbl.config(text=folder_base, foreground="#0b5ed7")
        if self.project_name_var.get().strip() in ("", "project"):
            self.project_name_var.set(clean_name(folder_base) or "project")

        base = clean_name(self.project_name_var.get()) or "project"
        cand_json = os.path.join(folder, f"{base}.json")
        if not os.path.isfile(cand_json):
            jsons = [f for f in os.listdir(folder) if f.lower().endswith(".json")]
            if len(jsons) == 1:
                cand_json = os.path.join(folder, jsons[0])
                self.project_name_var.set(os.path.splitext(jsons[0])[0])

        if os.path.isfile(cand_json) and hasattr(self, "_load_json_from_path"):
            if messagebox.askyesno(
                "Load Existing Project?",
                f"Found '{os.path.basename(cand_json)}' in this folder.\nLoad it now?",
                parent=self.root,
            ):
                self._load_json_from_path(cand_json)
        self.status_var.set(f"Active project folder: {folder}")
        return folder

    def save_project(self):
        self._init_project_macro()
        if not self.project_dir:
            if not self.select_project_folder():
                return
        assert self.project_dir is not None
        base = clean_name(self.project_name_var.get()) or "project"
        self.project_name_var.set(base)

        json_path = os.path.join(self.project_dir, f"{base}.json")
        msh_path = os.path.join(self.project_dir, f"{base}.msh")
        macro_path = os.path.join(self.project_dir, f"{base}_macro.py")

        self._write_project_json(json_path)
        saved_files = [os.path.basename(json_path)]
        msh_note = ""

        if self.cached_blocks and self.mesh_topo is not None:
            try:
                settings, opts = self._prepare_gmsh_inputs()
                info = export_direct_fluent_msh(self.mesh_topo, settings, opts, msh_path, verbose=True)
                saved_files.append(f"{os.path.basename(msh_path)} ({info['total_cells']:,} cells)")
            except Exception as ex:
                msh_note = f"\n\nMesh (.msh) skipped: {ex}"
                msh_path = None
        else:
            msh_note = "\n\nMesh (.msh) skipped: click 'Block' first to generate blocks."
            msh_path = None

        script_txt = self._build_macro_text(json_path=json_path, msh_path=msh_path)
        with open(macro_path, "w", encoding="utf-8") as f:
            f.write(script_txt)
        saved_files.append(os.path.basename(macro_path))

        self.status_var.set(f"Saved project to {self.project_dir}: {', '.join(saved_files)}")
        messagebox.showinfo(
            "Project Saved",
            f"Folder: {self.project_dir}\n\nSaved:\n  - " + "\n  - ".join(saved_files) + msh_note,
            parent=self.root,
        )

    def toggle_macro_recording(self):
        if not self.macro.recording:
            self.macro.start(self.sketch)
            self.status_var.set("Macro recording started. Draw, constrain, block, mesh, or export to record steps.")
        else:
            self.macro.stop()
            self.status_var.set(f"Macro recording stopped ({self.macro.step_count()} steps captured).")
        self._update_macro_ui()

    def save_macro_dialog(self):
        base = clean_name(self.project_name_var.get()) or "project"
        path = filedialog.asksaveasfilename(
            defaultextension=".py",
            initialdir=self.project_dir or os.getcwd(),
            initialfile=f"{base}_macro.py",
            filetypes=[("Python Script", "*.py")],
            parent=self.root,
        )
        if not path:
            return
        script_txt = self._build_macro_text()
        with open(path, "w", encoding="utf-8") as f:
            f.write(script_txt)
        self.status_var.set(f"Saved macro script to {path}")

    def view_macro_dialog(self):
        win = tk.Toplevel(self.root)
        win.title("Macro Script (MeshProject Python Guide)")
        win.geometry("760x540")

        hdr = "Recorded Macro" if self.macro.has_steps() else "Generated Snapshot Script (from current model)"
        ttk.Label(win, text=hdr, font=("Segoe UI", 9, "bold"), padding=(8, 6)).pack(anchor="w")

        txt_frame = ttk.Frame(win, padding=(8, 0, 8, 6))
        txt_frame.pack(fill=tk.BOTH, expand=True)
        txt = tk.Text(txt_frame, wrap="none", font=("Consolas", 9))
        sb_y = ttk.Scrollbar(txt_frame, orient=tk.VERTICAL, command=txt.yview)
        sb_x = ttk.Scrollbar(txt_frame, orient=tk.HORIZONTAL, command=txt.xview)
        txt.configure(yscrollcommand=sb_y.set, xscrollcommand=sb_x.set)
        sb_y.pack(side=tk.RIGHT, fill=tk.Y)
        sb_x.pack(side=tk.BOTTOM, fill=tk.X)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        txt.insert("1.0", self._build_macro_text())

        btns = ttk.Frame(win, padding=(8, 0, 8, 8))
        btns.pack(fill=tk.X)

        def _copy():
            self.root.clipboard_clear()
            self.root.clipboard_append(txt.get("1.0", tk.END))
            self.status_var.set("Copied macro script to clipboard.")

        def _save_from_win():
            base = clean_name(self.project_name_var.get()) or "project"
            p = filedialog.asksaveasfilename(
                defaultextension=".py",
                initialdir=self.project_dir or os.getcwd(),
                initialfile=f"{base}_macro.py",
                filetypes=[("Python Script", "*.py")],
                parent=win,
            )
            if p:
                with open(p, "w", encoding="utf-8") as f:
                    f.write(txt.get("1.0", tk.END))
                self.status_var.set(f"Saved macro script to {p}")

        ttk.Button(btns, text="Copy to Clipboard", command=_copy).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Save .py...", command=_save_from_win).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Close", command=win.destroy).pack(side=tk.RIGHT, padx=3)
