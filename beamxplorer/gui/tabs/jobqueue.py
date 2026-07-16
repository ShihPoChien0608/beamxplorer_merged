"""Job Queue tab: Treeview of jobs + add/array/CSV + gated Start with
per-row progress.

Start is gated on allowExpose (capabilities/license), safeMode, a free
long-op slot, and at least one enabled job, then a branded confirm showing
door state and the current dose. Indices shown are 1-based (queue window
convention); the table re-lists after every mutation.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, filedialog

from .. import theme as T
from .. import widgets as W
from ._base import Tab


class QueueTab(Tab):
    def __init__(self, master, app):
        super().__init__(master, app)
        self._allow_expose = True
        self._safe_mode = False

        left = ttk.Frame(self, style="TFrame")
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(self, style="TFrame")
        right.pack(side="left", fill="y", padx=(T.PAD_L, 0))

        self._build_table(left)
        self._build_run(right)          # Start must stay above the fold
        self._build_add(right)
        self._build_array(right)

        self.listen("state", self._on_state)
        self.listen("connection", self._on_connection)
        self.listen("op_progress", self._on_op_progress)

    # --------------------------------------------------------------- build

    def _build_table(self, parent):
        sec = W.Section(parent, "Job Queue", "Batch exposure jobs")
        sec.pack(fill="both", expand=True)
        self._count_chip = sec.add_chip("count", "0 jobs", T.MUTED)

        cols = ("idx", "x", "y", "dose", "focus", "enabled")
        self.tree = ttk.Treeview(sec.body, columns=cols, show="headings",
                                 height=12, selectmode="browse")
        headings = [("idx", "#", 40), ("x", "x (µm)", 90), ("y", "y (µm)", 90),
                    ("dose", "dose", 80), ("focus", "focus", 80),
                    ("enabled", "run", 60)]
        for key, label, width in headings:
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width,
                             anchor="center" if key in ("idx", "enabled")
                             else "e")
        self.tree.pack(fill="both", expand=True)
        self.tree.tag_configure("off", foreground=T.MUTED)

        row = ttk.Frame(sec.body, style="Card.TFrame")
        row.pack(fill="x", pady=(T.PAD, 0))
        ttk.Button(row, text="Toggle Run", style="Ghost.TButton",
                   command=self._toggle_enabled).pack(side="left")
        ttk.Button(row, text="Remove", style="Ghost.TButton",
                   command=self._remove).pack(side="left", padx=(T.PAD_S, 0))
        ttk.Button(row, text="Clear All", style="Ghost.TButton",
                   command=self._clear).pack(side="left", padx=(T.PAD_S, 0))
        ttk.Button(row, text="Refresh", style="Ghost.TButton",
                   command=self._refresh).pack(side="left", padx=(T.PAD_S, 0))
        csv = ttk.Frame(sec.body, style="Card.TFrame")
        csv.pack(fill="x", pady=(T.PAD_S, 0))
        ttk.Button(csv, text="Load CSV…", style="Ghost.TButton",
                   command=self._load_csv).pack(side="left")
        ttk.Button(csv, text="Save CSV…", style="Ghost.TButton",
                   command=self._save_csv).pack(side="left", padx=(T.PAD_S, 0))

    def _build_add(self, parent):
        sec = W.Section(parent, "Add Job")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._f = {}
        for key, label, unit, init in [("x", "X offset", "µm", "0"),
                                       ("y", "Y offset", "µm", "0"),
                                       ("dose", "Dose", "", "53.3"),
                                       ("focus", "Focus", "", "0")]:
            fld = W.LabeledField(sec.body, label, unit=unit, width=10,
                                 initial=init)
            fld.pack(fill="x")
            self._f[key] = fld
        ttk.Button(sec.body, text="Add", style="Accent.TButton",
                   command=self._add).pack(anchor="w", pady=(T.PAD, 0))

    def _build_array(self, parent):
        sec = W.Section(parent, "Add Array",
                        "Dose × focus test matrix")
        sec.pack(fill="x", pady=(T.PAD_L, 0))
        self._a = {}
        for key, label, init in [("dose", "Dose s/step/stop", "40 / 10 / 80"),
                                 ("focus", "Focus s/step/stop", "-2 / 1 / 2"),
                                 ("xsp", "X spacing µm", "500"),
                                 ("ysp", "Y spacing µm", "500")]:
            fld = W.LabeledField(sec.body, label, width=12, initial=init,
                                 mono=True)
            fld.pack(fill="x")
            self._a[key] = fld
        ttk.Button(sec.body, text="Add Array", style="Ghost.TButton",
                   command=self._add_array).pack(anchor="w", pady=(T.PAD, 0))

    def _build_run(self, parent):
        sec = W.Section(parent, "Run")
        sec.pack(fill="x")
        self._resume = W.MonoValue(sec.body, "resume", "none")
        self._resume.pack(anchor="w")
        btns = ttk.Frame(sec.body, style="Card.TFrame")
        btns.pack(fill="x", pady=(T.PAD, 0))
        self._start_btn = ttk.Button(btns, text="Start Queue",
                                     style="Accent.TButton",
                                     command=self._start)
        self._start_btn.pack(side="left")
        ttk.Button(btns, text="Stop", style="Danger.TButton",
                   command=self.bridge.abort_expose).pack(side="left",
                                                          padx=(T.PAD, 0))
        self._gate_note = ttk.Label(sec.body, text="", style="Muted.TLabel",
                                    wraplength=200, justify="left")
        self._gate_note.pack(anchor="w", pady=(T.PAD_S, 0))

    # ------------------------------------------------------------ table ops

    def _refresh(self):
        self.bridge.call("queue_list", log_call=False,
                         on_result=self._populate,
                         on_error=lambda m: self.bridge.log(m, "error"))
        self.bridge.call("get_resume_state", log_call=False,
                         on_result=self._show_resume, on_error=lambda m: None)

    def _populate(self, q: dict):
        self.tree.delete(*self.tree.get_children())
        jobs = q.get("jobs", [])
        for i, job in enumerate(jobs, start=1):
            enabled = job.get("enabled", True)
            self.tree.insert(
                "", "end", iid=str(i),
                values=(i, f"{job.get('x', 0):.1f}", f"{job.get('y', 0):.1f}",
                        f"{job.get('dose', 0):g}", f"{job.get('focus', 0):g}",
                        "yes" if enabled else "—"),
                tags=() if enabled else ("off",))
        n = q.get("rows", len(jobs))
        en = q.get("enabledCount", sum(1 for j in jobs if j.get("enabled")))
        self._count_chip.set(text=f"{n} jobs · {en} on",
                             color=T.GREEN if en else T.MUTED)

    def _show_resume(self, r: dict):
        wf, row = r.get("pausedWF", 0), r.get("pausedQueueRow", 0)
        if row:
            self._resume.set(f"row {row}", color=T.AMBER)
        elif wf:
            self._resume.set(f"WF {wf}", color=T.AMBER)
        else:
            self._resume.set("none", color=T.MUTED)

    def _selected_index(self):
        sel = self.tree.selection()
        if not sel:
            self.bridge.log("Select a job row first", "warn")
            return None
        return int(sel[0])

    def _toggle_enabled(self):
        idx = self._selected_index()
        if idx is None:
            return
        vals = self.tree.item(str(idx), "values")
        currently_on = vals[5] == "yes"
        self.bridge.call("queue_set_enabled", idx, not currently_on,
                         on_result=lambda r: self._refresh(),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _remove(self):
        idx = self._selected_index()
        if idx is None:
            return
        self.bridge.call("queue_remove", idx,
                         on_result=lambda r: self._refresh(),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _clear(self):
        if not W.confirm(self.app.root, "Clear Queue",
                         "Delete every job in the queue?",
                         ok_text="Clear All", danger=True):
            return
        self.bridge.call("queue_clear",
                         on_result=lambda r: self._refresh(),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _add(self):
        try:
            x = float(self._f["x"].get() or 0)
            y = float(self._f["y"].get() or 0)
            dose = float(self._f["dose"].get() or 0)
            focus = float(self._f["focus"].get() or 0)
        except ValueError:
            self.bridge.log("Add Job: numeric values only", "warn")
            return
        self.bridge.call("queue_add", x, y, dose, focus,
                         on_result=lambda r: self._refresh(),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _add_array(self):
        try:
            dose = _triple(self._a["dose"].get())
            focus = _triple(self._a["focus"].get())
            xsp = float(self._a["xsp"].get())
            ysp = float(self._a["ysp"].get())
        except ValueError as e:
            self.bridge.log(f"Add Array: {e}", "warn")
            return
        self.bridge.call("queue_add_array", dose, focus, xsp, ysp,
                         on_result=lambda r: self._refresh(),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _load_csv(self):
        path = filedialog.askopenfilename(
            title="Load Queue CSV", filetypes=[("CSV", "*.csv"), ("All", "*")])
        if not path:
            return
        self.bridge.call("queue_load", path,
                         on_result=lambda r: self._refresh(),
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _save_csv(self):
        path = filedialog.asksaveasfilename(
            title="Save Queue CSV", defaultextension=".csv",
            filetypes=[("CSV", "*.csv")])
        if not path:
            return
        self.bridge.call("queue_save", path,
                         on_result=lambda r: self.bridge.log(
                             f"Saved {r.get('rows')} rows"),
                         on_error=lambda m: self.bridge.log(m, "error"))

    # --------------------------------------------------------------- run

    def _start(self):
        # gate: policy, safety, slot, enabled count
        if not self._allow_expose:
            self.bridge.log("Exposure disabled by license policy", "warn")
            return
        if self._safe_mode:
            self.bridge.log("Blocked by safe mode — acknowledge e-stop first",
                            "warn")
            return
        if self.bridge.active_op:
            self.bridge.log("Another operation is running", "warn")
            return
        # read current dose + door for the confirm, THEN confirm, THEN start
        self.bridge.call("get_expose_parameters", log_call=False,
                         on_result=self._confirm_and_start,
                         on_error=lambda m: self.bridge.log(m, "error"))

    def _confirm_and_start(self, params: dict):
        st = self.bridge.last_state or {}
        door = st.get("door", "unknown")
        n_on = self._enabled_count()
        if n_on == 0:
            self.bridge.log("No enabled jobs to run", "warn")
            return
        detail = [
            f"jobs enabled  {n_on}",
            f"door          {door}",
            f"dose          {params.get('dose', '?')}",
            f"power         {params.get('power', '?')}",
            f"duration      {params.get('durationMs', '?')} ms",
        ]
        if not W.confirm(
                self.app.root, "Start Exposure Queue",
                f"Start exposing {n_on} enabled job(s)? This fires the UV "
                "laser at each job position.",
                detail_lines=detail, ok_text="Start Exposing", danger=True):
            return
        self.bridge.start_op(
            "queue_start", label="Running queue", context="emission",
            on_done=lambda r: (self.bridge.log(
                "Queue complete" if r.get("finished") else "Queue stopped"),
                self._refresh()),
            on_error=lambda m: self.bridge.log(m, "error"))

    def _enabled_count(self) -> int:
        n = 0
        for iid in self.tree.get_children():
            if self.tree.item(iid, "values")[5] == "yes":
                n += 1
        return n

    def _on_op_progress(self, ev: dict):
        if ev.get("method") != "queue_start":
            return
        payload = ev.get("payload", {})
        row = payload.get("row")
        if row is None:
            return
        for iid in self.tree.get_children():
            if iid == str(row):
                self.tree.item(iid, tags=("running",))
                self.tree.see(iid)
            else:
                vals = self.tree.item(iid, "values")
                self.tree.item(iid, tags=() if vals[5] == "yes" else ("off",))
        self.tree.tag_configure("running", background=T.ORANGE_SOFT)

    # --------------------------------------------------------------- events

    def _on_state(self, st: dict):
        self._safe_mode = st.get("safeMode", False)
        self._update_gate()

    def _on_connection(self, ev: dict):
        caps = ev.get("capabilities")
        if caps is not None:
            self._allow_expose = caps.get("allowExpose", True)
        if ev.get("connected"):
            self.after(200, self._refresh)
        self._update_gate()

    def _update_gate(self):
        reasons = []
        if not self._allow_expose:
            reasons.append("exposure disabled by policy")
        if self._safe_mode:
            reasons.append("safe mode active")
        if reasons:
            self._start_btn.state(["disabled"])
            self._gate_note.configure(
                text="Start blocked: " + "; ".join(reasons) + ".",
                foreground=T.RED)
        else:
            self._start_btn.state(["!disabled"])
            self._gate_note.configure(
                text="Start is confirm-gated and shows door + dose.",
                foreground=T.MUTED)


    # ---- screenshot affordance: seed a few jobs so the table isn't empty ---
    def screenshot_prime(self):
        self.bridge.call("queue_add", 0.0, 0.0, 53.3, 0.0, log_call=False,
                         on_error=lambda m: None)
        self.bridge.call("queue_add", 500.0, 0.0, 60.0, -1.0, log_call=False,
                         on_error=lambda m: None)
        self.bridge.call("queue_add_array", (40.0, 20.0, 80.0),
                         (-1.0, 1.0, 1.0), 500.0, 400.0, log_call=False,
                         on_result=lambda r: self._refresh(),
                         on_error=lambda m: None)


def _triple(text: str):
    """Parse 'start / step / stop' (or comma/space separated) → tuple."""
    parts = [p for p in text.replace(",", " ").replace("/", " ").split()
             if p]
    if len(parts) != 3:
        raise ValueError("need start / step / stop")
    return tuple(float(p) for p in parts)
