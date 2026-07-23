"""Generator preferences (per-pattern) + feedback log, with a shared admin layer.

Layering — merged low to high, **per pattern**::

    BUILTIN  <-  ADMIN["_default"]  <-  ADMIN[pattern]  <-  USER["_default"]  <-  USER[pattern]

* **ADMIN defaults** are the *shared* baseline every operator inherits. They live
  in a SHARED location (``%ProgramData%\\BeamXplorer`` on Windows,
  ``/etc/beamxplorer`` elsewhere), overridable with ``$BEAMXPLORER_ADMIN``.
  Writing them needs BOTH: the admin passphrase (app gate) AND OS write
  permission on that directory (the real gate — ProgramData/etc typically
  require an elevated/authorized account). Reading is always allowed.
* **USER prefs** live per-OS-user in ``$BEAMXPLORER_CONFIG`` (default
  ``~/.beamxplorer``) and are freely editable — no password.
* **Feedback log** is a separate append-only JSONL per user. Preferences and
  training data have different lifecycles, so they are deliberately NOT the same
  file: prefs are edited/diffed, the log is appended and analysed.

Params are stored **per pattern** (``fet2``/``fetn``/``fet3``/``hall``/``hallbar``)
because a Hall bar and a 2-term FET genuinely want different wire/gap/overhang;
``_default`` is the fallback bucket.

``suggest_from_feedback(pattern)`` returns the **median** (robust to outliers) of
each param over the devices the operator KEPT for that pattern. This is honest
*preference capture*, not process optimisation: it learns what the operator
likes, not what yields a working device — that needs the real process outcome
(exposed / lifted-off / measured), which this log can carry via ``context``.

Stdlib only (no GUI, no numpy) so headless autogen can use it too.
Schema ``version: 2`` (v1 flat-params files are migrated on read).
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import sys
import time
from pathlib import Path

SCHEMA = 2

# Flat baseline (the "_default" bucket). µm / counts, mirroring the AutoDraw tab.
# Everything here ALWAYS holds a value, so it can carry a default.
BUILTIN = {
    "wire_um": 1.0, "gap_um": 1.0, "overhang_um": 7.0, "wide_mult": 10.0,
    "pad_thresh": 0.85, "timeout_s": 10.0, "n_terminals": 4, "elec_rot_deg": 0.0,
    "hall_pairs": 2, "chan_w_um": 0.0, "hall_spacing_um": 5.0,
    # Flags (0/1) + the one always-sized margin. Same rule: never blank.
    "etch_shorts": 1, "avoid_particles": 0, "virtual_pads": 0,
    "force_virtual_pads": 0, "etch_around": 0, "etch_keep_metal": 0,
    "etch_margin_um": 12.5,
}

#: Persisted, but deliberately WITHOUT a builtin default.
#:
#: These are the etched-shape and virtual-pad sizes whose **blank** state means
#: "let the generator fit the largest that fits" — its documented contract, and
#: the right default. Giving them a BUILTIN entry would push a hard number into
#: every one of them on every pattern change and destroy that contract (0 is not
#: "auto", it asks for a degenerate shape). So absence IS the value: a key is
#: written only once the user sets it, ``effective_params`` simply omits it
#: otherwise, and clearing a field back to blank drops the key again.
OPTIONAL = ("shape_len_um", "shape_width_um", "arm_len_um", "arm_w_um",
            "etch_clear_um", "min_feat_um", "shape_aspect", "neck_w_um",
            "neck_len_um", "r_out_um", "r_in_um", "slot_deg", "vpad_size_um",
            "vpad_dist_um")

DEFAULT_BUCKET = "_default"


def _user() -> str:
    try:
        return getpass.getuser() or "default"
    except Exception:
        return "default"


# ------------------------------------------------------------------- locations

def config_dir() -> Path:
    """Per-user config dir (freely writable by that user)."""
    return Path(os.environ.get("BEAMXPLORER_CONFIG",
                               str(Path.home() / ".beamxplorer")))


def admin_dir() -> Path:
    """SHARED admin dir. Writing here normally needs an authorized/elevated
    account — that OS permission is the real authorization; the passphrase is a
    second, app-level gate."""
    env = os.environ.get("BEAMXPLORER_ADMIN")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("ProgramData", r"C:\ProgramData")
        return Path(base) / "BeamXplorer"
    return Path("/etc/beamxplorer")


def admin_path() -> Path:
    return admin_dir() / "admin_defaults.json"


def user_path(user=None) -> Path:
    return config_dir() / f"prefs_{user or _user()}.json"


def feedback_path(user=None) -> Path:
    return config_dir() / f"feedback_{user or _user()}.jsonl"


# ------------------------------------------------------------------- file I/O

def _load(path: Path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return _migrate(d)


def _migrate(d: dict) -> dict:
    """v1 (flat ``params``) -> v2 (per-pattern buckets)."""
    if not isinstance(d, dict):
        return {}
    p = d.get("params")
    if isinstance(p, dict) and p and not any(isinstance(v, dict) for v in p.values()):
        d["params"] = {DEFAULT_BUCKET: p}          # flat -> _default bucket
    d.setdefault("version", SCHEMA)
    return d


def _buckets(d: dict) -> dict:
    p = d.get("params")
    return p if isinstance(p, dict) else {}


def _merged(d: dict, pattern) -> dict:
    """A file's ``_default`` bucket overlaid with its ``pattern`` bucket."""
    b = _buckets(d)
    out = dict(b.get(DEFAULT_BUCKET, {}))
    if pattern:
        out.update(b.get(str(pattern), {}))
    return out


def _clean(params: dict) -> dict:
    """Drop anything that isn't a known param. OPTIONAL keys pass through when
    present — a caller omits them to mean 'unset', so absence is meaningful and
    must not be back-filled here."""
    return {k: params[k] for k in (*BUILTIN, *OPTIONAL) if k in params}


# ------------------------------------------------------------ effective params

def effective_params(pattern=None, user=None) -> dict:
    """BUILTIN <- admin(_default, pattern) <- user(_default, pattern)."""
    p = dict(BUILTIN)
    p.update(_merged(_load(admin_path()), pattern))
    p.update(_merged(_load(user_path(user)), pattern))
    return p


def params_provenance(pattern=None, user=None) -> dict:
    """Where each effective value came from: 'builtin' | 'admin' | 'user'.
    Lets the GUI show why a field has its value. An OPTIONAL key appears only
    once someone has actually set it — it has no 'builtin' to fall back to."""
    src = {k: "builtin" for k in BUILTIN}
    for layer, path in (("admin", admin_path()), ("user", user_path(user))):
        for k in _merged(_load(path), pattern):
            if k in src or k in OPTIONAL:
                src[k] = layer
    return src


def save_user_params(params: dict, pattern=None, user=None) -> Path:
    """Persist this user's defaults for ``pattern`` (or the ``_default`` bucket).
    No password — the user file is theirs to edit."""
    config_dir().mkdir(parents=True, exist_ok=True)
    f = user_path(user)
    d = _load(f)
    d["version"] = SCHEMA
    d["user"] = user or _user()
    d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    b = _buckets(d)
    b[str(pattern) if pattern else DEFAULT_BUCKET] = _clean(params)
    d["params"] = b
    f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return f


def ensure_user_seeded(user=None) -> bool:
    """FIRST RUN: create this user's prefs file seeded from the admin defaults
    (or BUILTIN when no admin file exists). Returns True if it created one."""
    f = user_path(user)
    if f.exists():
        return False
    admin = _buckets(_load(admin_path()))
    seed = {k: dict(v) for k, v in admin.items()} if admin else \
        {DEFAULT_BUCKET: dict(BUILTIN)}
    config_dir().mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(
        {"version": SCHEMA, "user": user or _user(),
         "seeded_from": "admin" if admin else "builtin",
         "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "params": seed}, indent=1), encoding="utf-8")
    return True


# ------------------------------------------------------------------- feedback

def record_feedback(kind: str, pattern: str, params: dict, *, user=None,
                    context: dict = None) -> None:
    """Append one event. ``kind`` ∈ {'accept','adjust','force','reject'}.
    ``context`` should carry what makes the choice conditional (flake size, pad
    distance, method) and — when you have it — the PROCESS OUTCOME, which is the
    only real ground truth for 'what works'."""
    config_dir().mkdir(parents=True, exist_ok=True)
    ev = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "user": user or _user(),
          "kind": str(kind), "pattern": str(pattern), "params": _clean(params)}
    if context:
        ev["context"] = context
    with open(feedback_path(user), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(ev) + "\n")


def load_feedback(user=None) -> list:
    f = feedback_path(user)
    if not f.exists():
        return []
    out = []
    for line in f.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _median(vals):
    s = sorted(vals)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def suggest_from_feedback(pattern=None, user=None, min_events: int = 3) -> dict:
    """Median of each param over the devices this user KEPT (accept/adjust) for
    ``pattern``. Median, not mean, so one odd device can't drag the defaults.
    Returns {} until there are ``min_events`` — a weak signal is worse than none."""
    kept = [e for e in load_feedback(user)
            if e.get("kind") in ("accept", "adjust")
            and (pattern is None or e.get("pattern") == str(pattern))]
    if len(kept) < min_events:
        return {}
    out = {}
    for k, default in BUILTIN.items():
        vals = [e["params"][k] for e in kept
                if isinstance(e.get("params", {}).get(k), (int, float))]
        if not vals:
            continue
        m = _median(vals)
        out[k] = int(round(m)) if isinstance(default, int) else round(float(m), 3)
    return out


# --------------------------------------------------------------- admin layer

def admin_params(pattern=None) -> dict:
    return _merged(_load(admin_path()), pattern)


def admin_is_locked() -> bool:
    """True once a passphrase has been set (further writes require it)."""
    return _load(admin_path()).get("passhash") is not None


def admin_exists() -> bool:
    return admin_path().exists()


def _kdf(passphrase, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", str(passphrase).encode("utf-8"),
                               bytes.fromhex(salt), 120_000).hex()


def verify_admin(passphrase) -> bool:
    """Check the admin passphrase (GUI unlock). True if it matches — or if no
    passphrase has been set yet (first run defines it)."""
    d = _load(admin_path())
    stored = d.get("passhash")
    if stored is None:
        return True
    salt = d.get("salt")
    if not salt:                                   # legacy unsalted sha256
        return hashlib.sha256(("beamx:" + str(passphrase)).encode()).hexdigest() == stored
    return _kdf(passphrase, salt) == stored


def set_admin_defaults(params: dict, passphrase, pattern=None) -> tuple:
    """Write the SHARED admin defaults for ``pattern``. Requires the passphrase
    (first call sets it) AND OS write permission on the admin dir.
    Returns ``(ok, message)``."""
    if not verify_admin(passphrase):
        return False, "Wrong admin passphrase"
    f = admin_path()
    d = _load(f)
    b = _buckets(d)
    b[str(pattern) if pattern else DEFAULT_BUCKET] = _clean(params)
    d["params"] = b
    d["version"] = SCHEMA
    d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    d["updated_by"] = _user()
    if d.get("passhash") is None:                  # first run: define the phrase
        salt = os.urandom(16).hex()
        d["salt"] = salt
        d["passhash"] = _kdf(passphrase, salt)
    try:
        admin_dir().mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(d, indent=1), encoding="utf-8")
    except PermissionError:
        return False, (f"No permission to write {f}. Admin defaults are shared — "
                       "run as an authorized/elevated user, or set "
                       "$BEAMXPLORER_ADMIN to a writable path.")
    except OSError as e:
        return False, f"Could not write {f}: {e}"
    return True, f"Admin defaults saved to {f}"
