"""A named fabrication process, in microns, in one place.

The problem
-----------
The numbers that describe *how you fabricate* -- wire width, minimum gap, pad overhang,
smallest resolvable feature, pad size and pitch -- are currently scattered across GUI
fields, per-user prefs buckets, per-shape ``shape_params`` and raw kwargs on the headless
entry points. Nothing names the set. So "switch from 405 nm lift-off to e-beam" means
retyping every field from memory and hoping, and there is nowhere for a number like the
lift-off minimum gap to live at all -- which is why ``drc.check_device`` is called with a
``clearance`` of 0.0 everywhere: it has no source for the real one.

A profile is that named set. It is **microns only** -- the physical truth of the process,
independent of magnification -- and it converts to pixels in exactly one place
(:meth:`ProcessProfile.resolve`), against the scale in force at the time.

What this is not
----------------
It does **not** replace the GUI fields or prefs, and loading one does not silently
re-route anything. It is the portable, checkable description that those fields can be
filled *from*, and that a headless caller can pass instead of eight loose kwargs.

``liftoff_min_gap_um`` deserves a note. It is the gap below which two separate metal
shapes merge in your process -- the number that turns ``drc.check_device`` from "is this a
hard short?" into "will this survive lift-off?". It defaults to **0.0**, which preserves
today's hard-shorts-only behaviour, because raising it changes which designs get flagged
and that has to be a deliberate act by someone who knows their process, not a default
inherited from a docstring.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from typing import Optional

__all__ = ["ProcessProfile", "BUILTIN_PROFILES", "default_profile"]

SCHEMA = "beamxplorer.process/1"


@dataclass(frozen=True)
class ProcessProfile:
    """A fabrication process in microns. Immutable -- use :meth:`with_values` to vary one.

    Every length is **µm**. ``wide_mult`` is a ratio and ``name`` is free text.
    """

    name: str = "default"

    # --- routing metal -----------------------------------------------------------
    wire_um: float = 1.0                #: electrode / lead width
    gap_um: float = 1.0                 #: minimum gap the router keeps between leads
    overhang_um: float = 7.0            #: how far a lead overshoots onto its pad
    wide_mult: float = 10.0             #: lead widening toward the pad (x wire width)

    # --- etched shapes -----------------------------------------------------------
    min_feature_um: Optional[float] = None    #: narrowest channel/arm; None = generator's
    edge_clearance_um: Optional[float] = None  #: keep-out to the flake edge; None = auto

    # --- the pre-patterned pad grid ----------------------------------------------
    pad_um: float = 150.0               #: pad side
    pad_gap_um: float = 100.0           #: edge-to-edge pad spacing (pitch = pad + gap)

    # --- fabrication limits ------------------------------------------------------
    liftoff_min_gap_um: float = 0.0     #: below this, separate metal merges. 0 = off.

    # ---------------------------------------------------------------- conversions

    @property
    def pad_pitch_um(self) -> float:
        return float(self.pad_um) + float(self.pad_gap_um)

    def resolve(self, ppu: float) -> dict:
        """The engine's routing kwargs, in **pixels**, at a scale of ``ppu`` px per µm.

        This is the single conversion point. The floors (``wire_px >= 0.5``,
        ``gap_px >= 1.0``) match what the AutoDraw tab has always applied, so a profile
        resolved here and the tab's own fields produce the same numbers -- there is a test
        pinning that, because two conversion paths that disagree is the bug this module
        exists to prevent.
        """
        ppu = float(ppu)
        if ppu <= 0:
            raise ValueError(f"ppu must be positive, got {ppu!r}")
        return {
            "wire_px": max(0.5, float(self.wire_um) * ppu),
            "gap_px": max(1.0, float(self.gap_um) * ppu),
            "overhang_px": float(self.overhang_um) * ppu,
            "wide_mult": float(self.wide_mult),
        }

    def shape_params(self, ppu: float) -> dict:
        """The per-shape limits in pixels, omitting any left as "let the generator fit".

        Blank means auto-fit here exactly as it does in the GUI: a ``None`` is dropped
        rather than sent as 0, because 0 asks for a degenerate shape.
        """
        ppu = float(ppu)
        out = {}
        if self.min_feature_um is not None:
            out["min_width"] = float(self.min_feature_um) * ppu
        if self.edge_clearance_um is not None:
            out["margin"] = float(self.edge_clearance_um) * ppu
        return out

    def pad_array_kwargs(self, ppu: Optional[float] = None) -> dict:
        """``pad``/``gap`` for :func:`testpattern.pad_array` -- µm by default (what a GDS
        write wants), pixels when ``ppu`` is given (what a canvas overlay wants)."""
        s = 1.0 if ppu is None else float(ppu)
        return {"pad": float(self.pad_um) * s, "gap": float(self.pad_gap_um) * s}

    def drc_clearance_px(self, ppu: float) -> float:
        """Minimum-gap clearance for :func:`drc.check_device`, in pixels.

        0.0 (the default) asks only "is this a hard short?". A positive
        ``liftoff_min_gap_um`` asks the stronger question -- whether two shapes are close
        enough to merge in this process -- and will flag designs that a hard-short check
        passes. That is the point, and it is why it is opt-in.
        """
        return max(0.0, float(self.liftoff_min_gap_um)) * float(ppu)

    # ------------------------------------------------------------------ round trip

    def with_values(self, **kw) -> "ProcessProfile":
        unknown = set(kw) - {f.name for f in fields(self)}
        if unknown:
            raise ValueError(f"unknown profile field(s): {sorted(unknown)}")
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return {"schema": SCHEMA, **asdict(self)}

    @classmethod
    def from_dict(cls, data) -> "ProcessProfile":
        """Build from a dict, ignoring ``schema`` and rejecting unknown keys.

        Rejecting rather than ignoring is deliberate: a typo'd key in a hand-edited
        profile would otherwise leave the real value at its default, and you would
        fabricate against a number you thought you had changed.
        """
        d = {k: v for k, v in dict(data).items() if k != "schema"}
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown key(s) in process profile: {sorted(unknown)}")
        return cls(**d)

    def save(self, path) -> str:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")
        return str(path)

    @classmethod
    def load(cls, path) -> "ProcessProfile":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


#: Starting points, not gospel -- measure your own process and save a profile.
#: ``default`` reproduces the values the AutoDraw tab has always shipped with, so adopting
#: a profile changes nothing until you change the profile.
BUILTIN_PROFILES = {
    "default": ProcessProfile(name="default"),
    "405nm-liftoff": ProcessProfile(
        name="405nm-liftoff", wire_um=1.0, gap_um=1.0, overhang_um=7.0, wide_mult=10.0,
        min_feature_um=0.6, edge_clearance_um=1.5, liftoff_min_gap_um=0.6),
    "ebeam-fine": ProcessProfile(
        name="ebeam-fine", wire_um=0.2, gap_um=0.2, overhang_um=2.0, wide_mult=12.0,
        min_feature_um=0.05, edge_clearance_um=0.3, liftoff_min_gap_um=0.1),
}


def default_profile() -> ProcessProfile:
    """The profile that reproduces today's shipped defaults."""
    return BUILTIN_PROFILES["default"]
