"""Convenience dataclasses for common response payloads.

The transport returns raw dicts so the client never goes out of sync with
the server's evolving schemas. These dataclasses are provided as a typed
view for callers who want one - just pass them the dict.

Example:

    state_dict = bx.get_state()
    state = State.from_dict(state_dict)
    print(state.pos.x, state.fps)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Position:
    x: float = float("nan")
    y: float = float("nan")
    z: float = float("nan")

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        return cls(
            x=float(d.get("x", float("nan"))),
            y=float(d.get("y", float("nan"))),
            z=float(d.get("z", float("nan"))),
        )


@dataclass
class State:
    pos: Position = field(default_factory=Position)
    fps: float = 0.0
    connected: bool = False
    homed: bool = False
    door: str = "unknown"
    exposing: bool = False
    current_wf: int = -1
    total_wf: int = -1
    wavelength: str = ""
    version: str = ""
    lic_version: int = -1

    @classmethod
    def from_dict(cls, d: dict) -> "State":
        pos = Position.from_dict(d.get("pos", {}) or {})
        return cls(
            pos=pos,
            fps=float(d.get("fps", 0.0) or 0.0),
            connected=bool(d.get("connected", False)),
            homed=bool(d.get("homed", False)),
            door=str(d.get("door", "unknown")),
            exposing=bool(d.get("exposing", False)),
            current_wf=int(d.get("currentWF", -1)),
            total_wf=int(d.get("totalWF", -1)),
            wavelength=str(d.get("wavelength", "") or ""),
            version=str(d.get("version", "") or ""),
            lic_version=int(d.get("licVersion", -1)),
        )


@dataclass
class DesignInfo:
    file: str = ""
    path: str = ""
    layers: list = field(default_factory=list)
    exposure_layer: Optional[Any] = None
    writefield_layer: Optional[Any] = None
    bbox: list = field(default_factory=list)  # [xmin, xmax, ymin, ymax]

    @classmethod
    def from_dict(cls, d: dict) -> "DesignInfo":
        return cls(
            file=str(d.get("file", "")),
            path=str(d.get("path", "")),
            layers=list(d.get("layers", []) or []),
            exposure_layer=d.get("exposureLayer"),
            writefield_layer=d.get("writefieldLayer"),
            bbox=list(d.get("bbox", []) or []),
        )
