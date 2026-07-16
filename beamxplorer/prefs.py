"""Per-user generator preferences + feedback log, with a shared admin layer.

Three layers of electrode-generator defaults, merged low-to-high:

    BUILTIN  (in this file)  <-  ADMIN (shared)  <-  USER (per-operator)

* **ADMIN** defaults live in ``admin_defaults.json`` — a shared baseline every
  user inherits. Writing it is gated behind an admin *passphrase* (checked
  against a stored hash), so the app will not overwrite it without the phrase.
* **USER** prefs + the **feedback log** live per-OS-user in the config dir, so
  each operator has their own tuned defaults and their own accumulated feedback.

``record_feedback`` appends one line per route the user KEEPS / ADJUSTS / FORCES.
``suggest_from_feedback`` turns that log into suggested user defaults (the mean
of the params of the devices the user accepted) — a simple "learn my
preferences" loop the GUI can offer as *Apply learned defaults*.

Security note: a local JSON file cannot truly enforce "only an admin may edit" —
anyone with filesystem access can. The passphrase gate is *application-level*
(the app refuses to rewrite the admin file without the phrase); real enforcement
needs OS file permissions or a server. This module is honest about that.

Stdlib only (no GUI, no numpy) so headless autogen can use it too.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import time
from pathlib import Path

# The generator params we persist (µm / counts), mirroring the AutoDraw tab.
BUILTIN = {
    "wire_um": 1.0, "gap_um": 1.0, "overhang_um": 7.0, "wide_mult": 10.0,
    "pad_thresh": 0.85, "timeout_s": 10.0, "n_terminals": 4, "elec_rot_deg": 0.0,
    "hall_pairs": 2, "chan_w_um": 0.0, "hall_spacing_um": 5.0,
}


def _user() -> str:
    try:
        return getpass.getuser() or "default"
    except Exception:
        return "default"


def config_dir() -> Path:
    return Path(os.environ.get("BEAMXPLORER_CONFIG",
                               str(Path.home() / ".beamxplorer")))


def _admin_file() -> Path:
    return config_dir() / "admin_defaults.json"


def _user_file(user=None) -> Path:
    return config_dir() / f"prefs_{user or _user()}.json"


def _feedback_file(user=None) -> Path:
    return config_dir() / f"feedback_{user or _user()}.jsonl"


def _load(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _hash(passphrase) -> str:
    return hashlib.sha256(("beamx:" + str(passphrase)).encode("utf-8")).hexdigest()


# ------------------------------------------------------------- effective params

def effective_params(user=None) -> dict:
    """BUILTIN <- admin defaults <- this user's saved prefs."""
    p = dict(BUILTIN)
    p.update(_load(_admin_file()).get("params", {}))
    p.update(_load(_user_file(user)).get("params", {}))
    return p


def save_user_params(params: dict, user=None) -> Path:
    """Persist this user's default generator params."""
    d = config_dir()
    d.mkdir(parents=True, exist_ok=True)
    f = _user_file(user)
    cur = _load(f)
    cur["user"] = user or _user()
    cur["params"] = {k: params[k] for k in BUILTIN if k in params}
    f.write_text(json.dumps(cur, indent=1), encoding="utf-8")
    return f


# ------------------------------------------------------------------- feedback

def record_feedback(kind: str, pattern: str, params: dict, *, user=None,
                    extra: dict = None) -> None:
    """Append one feedback event. ``kind`` ∈ {'accept','adjust','force','reject'}.
    Recorded when the operator keeps a routed device, edits its vertices, forces
    it past a restriction, or discards it — the raw signal a training step uses."""
    d = config_dir()
    d.mkdir(parents=True, exist_ok=True)
    ev = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "user": user or _user(),
          "kind": str(kind), "pattern": str(pattern),
          "params": {k: params[k] for k in BUILTIN if k in params}}
    if extra:
        ev.update(extra)
    with open(_feedback_file(user), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(ev) + "\n")


def load_feedback(user=None) -> list:
    f = _feedback_file(user)
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def suggest_from_feedback(user=None) -> dict:
    """Derive suggested user defaults from the feedback log: the mean of each
    numeric param over the devices the user ACCEPTED or ADJUSTED (kept). Empty
    dict if there is not enough signal yet. This is the 'learn my preferences'
    step; the GUI decides whether to apply it."""
    kept = [e for e in load_feedback(user) if e.get("kind") in ("accept", "adjust")]
    if not kept:
        return {}
    out = {}
    for k, default in BUILTIN.items():
        vals = [e["params"][k] for e in kept
                if isinstance(e.get("params", {}).get(k), (int, float))]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        out[k] = int(round(m)) if isinstance(default, int) else round(m, 3)
    return out


# --------------------------------------------------------------- admin layer

def admin_params() -> dict:
    return _load(_admin_file()).get("params", {})


def admin_is_locked() -> bool:
    """True once an admin passphrase has been set (writes then require it)."""
    return _load(_admin_file()).get("passhash") is not None


def set_admin_defaults(params: dict, passphrase: str) -> bool:
    """Write the shared admin defaults. If a passphrase was set before, the same
    phrase is required (checked against the stored hash); the first call sets it.
    Returns False if the phrase is wrong (nothing written)."""
    f = _admin_file()
    d = _load(f)
    stored = d.get("passhash")
    if stored is not None and _hash(passphrase) != stored:
        return False
    config_dir().mkdir(parents=True, exist_ok=True)
    d["params"] = {k: params[k] for k in BUILTIN if k in params}
    d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    d["updated_by"] = _user()
    if stored is None:
        d["passhash"] = _hash(passphrase)
    f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return True
