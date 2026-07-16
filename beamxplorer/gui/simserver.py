"""Offline BeamXplorer simulator — stdlib-only NDJSON TCP server.

Mirrors the ExternalAPI wire semantics closely enough that the REAL SDK
client (beamxplorer.client / transport) runs against it unchanged:

* one JSON object per LF-terminated line, UTF-8;
* answers the SDK's ``id=-1`` sync-handshake ping like any other request;
* async commands (slice, expose, focusTo, home, queueStart, gotoWait,
  waitForStop) send the ``{started,async}`` initial, then ``progress``
  messages, then the terminal response — with ONE async slot (``BUSY``);
* ``estop`` events go to every connection, subscribed or not;
* per-connection ``subscribe``/``unsubscribe`` with a `telemetryHz`
  (default 5 Hz) ``state`` broadcaster;
* motion glides at a finite stage speed with a soft envelope
  (out-of-range targets → ``BAD_ARGS``);
* ``grabFrame`` returns a generated camera test pattern (gradient +
  bright contact pads + a dark triangular flake) encoded as PNG by a
  minimal zlib/struct encoder, so the AutoDraw click-to-route pipeline
  works fully offline;
* queue CRUD + CSV, design load (real GDS bbox scan) + transforms +
  slice stats, dose math with 66.6666 ms DLP packets;
* sim-only injectors: ``simEstop`` (args {active}) and ``simDoor``
  (args {open}) let a client script safety scenarios.

This is the GUI's test double AND an offline playground for scripting
against the SDK without the rig. Standalone:

    python -m beamxplorer.gui.simserver --port 5760

No third-party imports — the core SDK dependency-freedom rule applies.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import socket
import struct
import threading
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

_EOL = b"\n"

# Stage envelope (µm) — targets outside reject with BAD_ARGS.
_ENV_XY = 50_000.0
_ENV_Z_MIN, _ENV_Z_MAX = 0.0, 25_000.0

# Stage glide speed at modifier 3 (µm/s per axis) — matches the measured
# rig speed so telemetry looks plausible in the cockpit.
_XY_SPEED = 5500.0
_Z_SPEED = 1500.0
_SPEED_FACTOR = {1: 0.25, 2: 0.5, 3: 1.0, 4: 2.0}

# Dose model: 1 DLP packet = 66.6666... ms (exactly 200/3, the 15 fps DLP
# frame) at power 1000 = 53.3333 dose, i.e. dose = durationMs * power / 1250.
_PACKET_MS = 200.0 / 3.0
_DOSE_DIV = 1250.0

# Best-focus Z for the fake focus model (µm).
_FOCUS_Z = 5000.0

# Camera sensor (full resolution, before downsample).
_SENSOR_W, _SENSOR_H = 960, 960

_WAVELENGTHS = ("405", "365")
_MAGS = ("2.5", "5", "10", "20", "50")
# µm per pixel per objective (plausible dev values).
_UM_PER_PX = {"2.5": 2.64, "5": 1.32, "10": 0.66, "20": 0.33, "50": 0.132}
# Writefield size (w, h) µm per objective.
_WRITEFIELD = {
    "2.5": (4000.0, 2850.0), "5": (2000.0, 1420.0), "10": (1000.0, 710.0),
    "20": (500.0, 355.0), "50": (200.0, 142.0),
}

_ASYNC_CMDS = {
    "slice", "expose", "focusTo", "home", "queueStart", "gotoWait",
    "waitForStop",
}
_GATING = {
    "goto": "motion", "gotoWait": "motion", "home": "motion",
    "focusTo": "motion", "align": "motion",
    "expose": "emission", "queueStart": "emission",
    "getPos": "connected", "jog": "connected", "stopStage": "connected",
    "waitForStop": "connected", "stepperSpeed": "connected",
    "connect": "connected", "disconnect": "connected",
    "setLED": "connected", "selectWavelength": "connected",
    "grabFrame": "connected", "setGain": "connected",
    "captureImage": "connected", "startLive": "connected",
    "stopLive": "connected", "autoExposure": "connected",
    "getFocusOffset": "connected", "getDesignInfo": "connected",
    "getSliceStats": "connected", "setDose": "connected",
    "getExposeParameters": "connected", "setExposeOverride": "connected",
    "getSettings": "connected", "setSetting": "connected",
    "getSetting": "connected", "setSettingPath": "connected",
    "getMagSettings": "connected", "setMagSettings": "connected",
    "setMagnification": "connected",
}


class SimError(Exception):
    """Handler-level error mapped to the wire {ok:false, err, msg} shape."""

    def __init__(self, code: str, msg: str = ""):
        super().__init__(msg)
        self.code = code
        self.msg = msg


# ==========================================================================
# Minimal PNG encoder (grayscale 8-bit) — stdlib zlib/struct only.
# ==========================================================================

def png_encode_gray(pixels: bytes, width: int, height: int) -> bytes:
    """Encode row-major 8-bit grayscale ``pixels`` (len w*h) as a PNG."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    raw = bytearray()
    for y in range(height):
        raw.append(0)                       # filter type 0 (None) per row
        raw += pixels[y * width:(y + 1) * width]
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + chunk(b"IEND", b""))


def _fill_triangle(px: bytearray, w: int, verts, value: int) -> None:
    """Scanline-fill a triangle into a row-major grayscale buffer."""
    ys = [v[1] for v in verts]
    for y in range(int(min(ys)), int(max(ys)) + 1):
        xs = []
        for i in range(3):
            x1, y1 = verts[i]
            x2, y2 = verts[(i + 1) % 3]
            if y1 == y2:
                continue
            if (y1 <= y < y2) or (y2 <= y < y1):
                xs.append(x1 + (y - y1) * (x2 - x1) / (y2 - y1))
        if len(xs) >= 2:
            xs.sort()
            for x in range(int(math.ceil(xs[0])), int(xs[-1]) + 1):
                px[y * w + x] = value


def make_test_pattern(width: int = _SENSOR_W, height: int = _SENSOR_H) -> bytes:
    """The sim camera frame: gradient background, four bright contact pads,
    one dark triangular flake in the middle. Sized so the AutoDraw defaults
    (pad brightness 0.70, min area 0.4 %) detect the pads and the triangle
    pickers find the flake."""
    px = bytearray(width * height)
    for y in range(height):
        row = y * width
        gy = 12 * y // height
        for x in range(width):
            # gentle two-axis gradient + deterministic speckle
            n = ((x * 73856093 ^ y * 19349663) >> 13) % 11 - 5
            px[row + x] = max(0, min(255, 112 + 28 * x // width + gy + n))
    # Bright pads (value ~235) inset from the corners.
    pad = int(0.155 * width)                # ~150 px at 960 → covers 2 %
    inset = int(0.094 * width)              # ~90 px
    for ox in (inset, width - inset - pad):
        for oy in (inset, height - inset - pad):
            for y in range(oy, oy + pad):
                base = y * width
                for x in range(ox, ox + pad):
                    px[base + x] = 235
    # Dark triangular flake, centred.
    cx, cy = width // 2, height // 2
    s = int(0.13 * width)
    _fill_triangle(px, width,
                   [(cx, cy - s), (cx - s, cy + s * 0.85),
                    (cx + s, cy + s * 0.85)], 42)
    return bytes(px)


# Pattern frames are deterministic and immutable - share the cache across
# server instances (tests spin up a fresh SimServer per test).
_PATTERN_CACHE: Dict[int, Tuple[bytes, int, int]] = {}


def _downsample_avg(pixels: bytes, w: int, h: int, d: int) -> Tuple[bytes, int, int]:
    """Area-average (box filter) downsample, mirroring the app's grabFrame."""
    if d <= 1:
        return pixels, w, h
    ow, oh = w // d, h // d
    out = bytearray(ow * oh)
    area = d * d
    for oy in range(oh):
        for ox in range(ow):
            total = 0
            for yy in range(oy * d, oy * d + d):
                row = yy * w + ox * d
                total += sum(pixels[row:row + d])
            out[oy * ow + ox] = total // area
    return bytes(out), ow, oh


# ==========================================================================
# Minimal GDS bbox/layer scan — enough to echo honest design metadata for
# the GDS files the AutoDraw workbench generates (gdstk output).
# ==========================================================================

def _gds_real8(b: bytes) -> float:
    sign = -1.0 if b[0] & 0x80 else 1.0
    exp = (b[0] & 0x7F) - 64
    mant = int.from_bytes(b[1:8], "big") / float(1 << 56)
    return sign * mant * (16.0 ** exp)


def scan_gds(path: str) -> dict:
    """Return {layers, layersDetail, bbox_um} for a GDS file (all XY data)."""
    data = open(path, "rb").read()
    pos = 0
    um_per_db = 1e-3                        # default: dbunit 1 nm
    layers: Dict[int, int] = {}
    cur_layer = 0
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")
    npts = 0
    while pos + 4 <= len(data):
        reclen = struct.unpack(">H", data[pos:pos + 2])[0]
        if reclen < 4:
            break
        rectype = data[pos + 2]
        payload = data[pos + 4:pos + reclen]
        if rectype == 0x03 and len(payload) >= 16:      # UNITS
            meters_per_db = _gds_real8(payload[8:16])
            um_per_db = meters_per_db * 1e6
        elif rectype == 0x0D and len(payload) >= 2:     # LAYER
            cur_layer = struct.unpack(">h", payload[:2])[0]
        elif rectype == 0x10:                           # XY
            n = len(payload) // 8
            if n:
                layers[cur_layer] = layers.get(cur_layer, 0) + 1
            for i in range(n):
                x, y = struct.unpack(">ii", payload[i * 8:i * 8 + 8])
                xu, yu = x * um_per_db, y * um_per_db
                xmin, xmax = min(xmin, xu), max(xmax, xu)
                ymin, ymax = min(ymin, yu), max(ymax, yu)
                npts += 1
        pos += reclen
    if not npts:
        raise SimError("NO_DESIGN", "no geometry found in file")
    return {
        "layers": sorted(layers),
        "layersDetail": [{"layer": k, "shapes": v}
                         for k, v in sorted(layers.items())],
        # Loader normalization: min corner → (0, 0).
        "bbox": [0.0, xmax - xmin, 0.0, ymax - ymin],
    }


# ==========================================================================
# Motion model — per-axis glide computed on read (no motion thread).
# ==========================================================================

class _Axis:
    def __init__(self, pos: float, speed: float):
        self._start = pos
        self._target = pos
        self._t0 = time.monotonic()
        self.speed = speed

    def pos(self, now: Optional[float] = None) -> float:
        now = time.monotonic() if now is None else now
        span = self._target - self._start
        if span == 0:
            return self._target
        moved = self.speed * (now - self._t0)
        if moved >= abs(span):
            return self._target
        return self._start + math.copysign(moved, span)

    def moving(self) -> bool:
        return self.pos() != self._target

    def move_to(self, target: float) -> None:
        now = time.monotonic()
        self._start = self.pos(now)
        self._t0 = now
        self._target = target

    def halt(self) -> None:
        self.move_to(self.pos())


# ==========================================================================
# The server
# ==========================================================================

class SimServer:
    """Threaded NDJSON TCP sim. start() binds and returns; stop() tears down."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0,
                 allow_expose: bool = True, safemode: bool = False,
                 telemetry_hz: float = 5.0, version: str = "sim"):
        self.host = host
        self.port = port
        self.telemetry_hz = telemetry_hz
        self.version = version
        self._lsock: Optional[socket.socket] = None
        self._threads: List[threading.Thread] = []
        self._conns: List["_Conn"] = []
        self._conns_lock = threading.Lock()
        self._running = False

        # ---------------- machine state (guard with self.lock) ----------
        self.lock = threading.RLock()
        self.allow_expose = allow_expose
        self.safe_mode = safemode
        self.door = "closed"
        self.connected = True
        self.homed = False
        self.live = False
        self.exposing = False
        self.current_wf = -1
        self.total_wf = -1
        self.speed_modifier = 3
        self.ax = _Axis(1500.0, _XY_SPEED)
        self.ay = _Axis(-800.0, _XY_SPEED)
        self.az = _Axis(4200.0, _Z_SPEED)
        self.wavelength = "405"
        self.mag = "20"
        self.led_power = 20.0
        self.exposure_us = 2000.0
        self.gain = 120.0
        self.auto_brightness = 50.0
        self.dose = 53.3333
        self.override: Optional[dict] = None
        self.design: Optional[dict] = None
        self.sliced = False
        self.num_wf = 0
        self.queue: List[dict] = []
        self.queue_open = False
        self.paused_wf = 0
        self.paused_row = 0
        self.stale_progress = False
        self.settings: dict = {
            "calibration": {"gamma": 0.63, "flatField": True},
            "preview": {"grid": True, "theme": "dark"},
            "stage": {"settleMs": 120},
            "externalInterface": {"enabled": True},   # redacted on read
        }
        # single async slot: (cmd, id) or None
        self._busy: Optional[Tuple[str, int]] = None
        self._cancel = threading.Event()

    # ------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self._lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._lsock.bind((self.host, self.port))
        self.port = self._lsock.getsockname()[1]
        self._lsock.listen(8)
        self._running = True
        t = threading.Thread(target=self._accept_loop,
                             name="sim-accept", daemon=True)
        t.start()
        self._threads.append(t)
        b = threading.Thread(target=self._broadcast_loop,
                             name="sim-telemetry", daemon=True)
        b.start()
        self._threads.append(b)

    def stop(self) -> None:
        self._running = False
        self._cancel.set()
        lsock, self._lsock = self._lsock, None
        if lsock is not None:
            try:
                lsock.close()
            except OSError:
                pass
        with self._conns_lock:
            conns = list(self._conns)
        for c in conns:
            c.close()

    def serve_forever(self) -> None:
        if not self._running:
            self.start()
        try:
            while self._running:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    # ------------------------------------------------------------- plumbing

    def _accept_loop(self) -> None:
        while self._running and self._lsock is not None:
            try:
                sock, _addr = self._lsock.accept()
            except OSError:
                break
            conn = _Conn(self, sock)
            with self._conns_lock:
                self._conns.append(conn)
            conn.start()

    def _drop_conn(self, conn: "_Conn") -> None:
        with self._conns_lock:
            if conn in self._conns:
                self._conns.remove(conn)

    def _broadcast_loop(self) -> None:
        period = 1.0 / max(0.5, self.telemetry_hz)
        while self._running:
            time.sleep(period)
            ev = self._state_event()
            self.broadcast(ev, topic="state")

    def broadcast(self, event: dict, topic: str) -> None:
        with self._conns_lock:
            conns = list(self._conns)
        for c in conns:
            # estop is a safety event: always delivered.
            if topic == "estop" or topic in c.subs:
                c.send(event)

    def log_event(self, message: str, level: str = "info") -> None:
        self.broadcast({"event": "log", "message": message, "level": level},
                       topic="log")

    # ------------------------------------------------------------- helpers

    def _pos(self) -> Dict[str, float]:
        return {"x": round(self.ax.pos(), 3), "y": round(self.ay.pos(), 3),
                "z": round(self.az.pos(), 3)}

    def _state_event(self) -> dict:
        with self.lock:
            return {
                "event": "state", "pos": self._pos(),
                "connected": self.connected, "homed": self.homed,
                "door": self.door, "exposing": self.exposing,
                "fps": round(27.0 + 3.0 * math.sin(time.monotonic()), 1)
                       if self.live else 0.0,
                "currentWF": self.current_wf, "totalWF": self.total_wf,
                "focusErr": round(_FOCUS_Z - self.az.pos(), 2),
                "wavelength": self.wavelength, "ts": time.time(),
            }

    def _require_connected(self) -> None:
        if not self.connected:
            raise SimError("NOT_CONNECTED", "Stage controller not connected")

    def _require_motion_ok(self) -> None:
        self._require_connected()
        if self.safe_mode:
            raise SimError("INTERLOCK", "safeMode active - acknowledge e-stop first")

    def _require_emission_ok(self) -> None:
        self._require_motion_ok()
        if self.door != "closed":
            raise SimError("INTERLOCK", "door open")
        if not self.allow_expose:
            raise SimError("LICENSE_DENIED", "allowExpose is false")

    def _check_envelope(self, x=None, y=None, z=None) -> None:
        for v, lo, hi, name in ((x, -_ENV_XY, _ENV_XY, "x"),
                                (y, -_ENV_XY, _ENV_XY, "y"),
                                (z, _ENV_Z_MIN, _ENV_Z_MAX, "z")):
            if v is None:
                continue
            if not math.isfinite(v) or v < lo or v > hi:
                raise SimError("BAD_ARGS",
                               f"{name}={v:g} outside stage envelope")

    def _num(self, args: dict, key: str, required: bool = True,
             default: float = 0.0) -> Optional[float]:
        if key not in args or args[key] is None:
            if required:
                raise SimError("BAD_ARGS", f"missing arg '{key}'")
            return default
        try:
            v = float(args[key])
        except (TypeError, ValueError):
            raise SimError("BAD_ARGS", f"arg '{key}' must be a number")
        if not math.isfinite(v):
            raise SimError("BAD_ARGS", f"arg '{key}' must be finite")
        return v

    def _dose_params(self, dose: float) -> dict:
        full_ms = dose * _DOSE_DIV / 1000.0
        packets = max(1, int(math.ceil(full_ms / _PACKET_MS - 1e-9)))
        duration = packets * _PACKET_MS
        power = dose * _DOSE_DIV / duration
        return {"dose": round(dose, 4), "power": round(power, 3),
                "durationMs": round(duration, 4), "numPackets": packets}

    def _wf_grid(self) -> int:
        if not self.design:
            return 0
        bx = self.design["bbox"]
        w, h = bx[1] - bx[0], bx[3] - bx[2]
        wf_w, wf_h = _WRITEFIELD[self.mag]
        return max(1, int(math.ceil(max(w, 1e-9) / wf_w))
                   * int(math.ceil(max(h, 1e-9) / wf_h)))

    def _frame(self, downsample: int) -> Tuple[bytes, int, int]:
        d = max(1, int(downsample))
        if d not in _PATTERN_CACHE:
            if 1 not in _PATTERN_CACHE:
                _PATTERN_CACHE[1] = (make_test_pattern(),
                                     _SENSOR_W, _SENSOR_H)
            if d != 1:
                full = _PATTERN_CACHE[1][0]
                _PATTERN_CACHE[d] = _downsample_avg(
                    full, _SENSOR_W, _SENSOR_H, d)
        return _PATTERN_CACHE[d]

    # ------------------------------------------------- async op management

    def acquire_async(self, cmd: str, req_id: int) -> threading.Event:
        with self.lock:
            if self._busy is not None:
                raise SimError("BUSY",
                               f"another async op is running ({self._busy[0]})")
            self._busy = (cmd, req_id)
            self._cancel = threading.Event()
            return self._cancel

    def release_async(self) -> None:
        with self.lock:
            self._busy = None

    def busy_id(self) -> int:
        with self.lock:
            return self._busy[1] if self._busy else 0

    def cancel_active(self) -> bool:
        with self.lock:
            if self._busy is None:
                return False
            self._cancel.set()
            return True

    # ============================================================ commands

    def command_list(self) -> List[dict]:
        return [{"name": n,
                 "async": n in _ASYNC_CMDS,
                 "gating": _GATING.get(n, "none")}
                for n in sorted(_HANDLERS) if not n.startswith("sim")]

    # Handlers receive (conn, req_id, args) and return the result dict, or
    # raise SimError. Async handlers run on a worker thread (see _Conn).


class _Conn:
    """One client connection: reader loop + serialized writes."""

    def __init__(self, server: SimServer, sock: socket.socket):
        self.server = server
        self.sock: Optional[socket.socket] = sock
        self.subs: set = set()
        self._wlock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._reader,
                                        name="sim-conn", daemon=True)
        self._thread.start()

    def close(self) -> None:
        sock, self.sock = self.sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        self.server._drop_conn(self)

    # ---------------------------------------------------------------- I/O

    def send(self, msg: dict) -> None:
        sock = self.sock
        if sock is None:
            return
        try:
            line = (json.dumps(msg) + "\n").encode("utf-8")
            with self._wlock:
                sock.sendall(line)
        except OSError:
            self.close()

    def _reader(self) -> None:
        buf = b""
        while self.sock is not None:
            try:
                chunk = self.sock.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while _EOL in buf:
                line, buf = buf.split(_EOL, 1)
                line = line.strip()
                if line:
                    self._dispatch_line(line)
        self.close()

    # ----------------------------------------------------------- dispatch

    def _dispatch_line(self, line: bytes) -> None:
        try:
            msg = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send({"ok": False, "err": "BAD_ARGS", "msg": "malformed JSON"})
            return
        if not isinstance(msg, dict) or not isinstance(msg.get("cmd"), str):
            self.send({"id": msg.get("id") if isinstance(msg, dict) else None,
                       "ok": False, "err": "BAD_ARGS",
                       "msg": "request must be {id, cmd, args}"})
            return
        req_id = msg.get("id")
        cmd = msg["cmd"]
        args = msg.get("args") or {}
        if not isinstance(args, dict):
            self.send({"id": req_id, "ok": False, "err": "BAD_ARGS",
                       "msg": "args must be an object"})
            return
        handler = _HANDLERS.get(cmd)
        if handler is None:
            self.send({"id": req_id, "ok": False, "err": "UNKNOWN_CMD",
                       "msg": f"unknown command '{cmd}'"})
            return
        if cmd in _ASYNC_CMDS:
            self._run_async(cmd, handler, req_id, args)
            return
        try:
            result = handler(self.server, self, req_id, args)
            self.send({"id": req_id, "ok": True, "result": result or {}})
        except SimError as e:
            self.send({"id": req_id, "ok": False, "err": e.code, "msg": e.msg})
        except Exception as e:   # pragma: no cover - defensive
            self.send({"id": req_id, "ok": False, "err": "INTERNAL",
                       "msg": f"{type(e).__name__}: {e}"})

    def _run_async(self, cmd: str, handler, req_id: int, args: dict) -> None:
        srv = self.server
        try:
            cancel = srv.acquire_async(cmd, req_id)
        except SimError as e:
            self.send({"id": req_id, "ok": False, "err": e.code, "msg": e.msg})
            return
        self.send({"id": req_id, "ok": True,
                   "result": {"started": True, "async": True}})

        def progress(payload: dict) -> None:
            self.send({"id": req_id, "progress": payload})

        def work() -> None:
            try:
                result = handler(srv, self, req_id, args,
                                 progress=progress, cancel=cancel)
                self.send({"id": req_id, "ok": True, "result": result or {}})
            except SimError as e:
                self.send({"id": req_id, "ok": False,
                           "err": e.code, "msg": e.msg})
                srv.broadcast({"event": "error", "id": req_id,
                               "err": e.code, "msg": e.msg}, topic="error")
            except Exception as e:   # pragma: no cover - defensive
                self.send({"id": req_id, "ok": False, "err": "INTERNAL",
                           "msg": f"{type(e).__name__}: {e}"})
            finally:
                srv.release_async()

        threading.Thread(target=work, name=f"sim-{cmd}", daemon=True).start()


# ==========================================================================
# Command handlers. Sync: h(srv, conn, req_id, args) -> result.
# Async:  h(srv, conn, req_id, args, progress, cancel) -> terminal result.
# ==========================================================================

def _h_ping(srv, conn, rid, args):
    return {"pong": True, "version": srv.version, "protocol": 1,
            "transports": ["tcp"],
            "commands": [c["name"] for c in srv.command_list()]}


def _h_get_state(srv, conn, rid, args):
    with srv.lock:
        return {"version": srv.version, "pos": srv._pos(),
                "connected": srv.connected, "homed": srv.homed,
                "door": srv.door, "exposing": srv.exposing,
                "fps": 27.5 if srv.live else 0.0,
                "wavelength": srv.wavelength, "licVersion": 2}


def _h_get_capabilities(srv, conn, rid, args):
    with srv.lock:
        return {"protocol": 1, "hwRev": "BME2",
                "allowExpose": srv.allow_expose, "safeMode": srv.safe_mode,
                "licenseTier": 2,
                "maxWriteField": list(_WRITEFIELD[srv.mag]),
                "wavelengths": [405, 365]}


def _h_list_commands(srv, conn, rid, args):
    cmds = srv.command_list()
    return {"count": len(cmds), "commands": cmds}


def _h_get_license(srv, conn, rid, args):
    return {"tier": 2, "code": "p", "name": "Pro",
            "allowExpose": srv.allow_expose}


# ------------------------------------------------------------------ motion

def _h_get_pos(srv, conn, rid, args):
    srv._require_connected()
    return srv._pos()


def _goto_targets(srv, args) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    x = srv._num(args, "x", required=False, default=None)
    y = srv._num(args, "y", required=False, default=None)
    z = srv._num(args, "z", required=False, default=None)
    if x is None and y is None and z is None:
        raise SimError("BAD_ARGS", "provide at least one of x, y, z")
    srv._check_envelope(x, y, z)
    return x, y, z


def _h_goto(srv, conn, rid, args):
    srv._require_motion_ok()
    x, y, z = _goto_targets(srv, args)
    with srv.lock:
        f = _SPEED_FACTOR[srv.speed_modifier]
        for axis, tgt in ((srv.ax, x), (srv.ay, y)):
            axis.speed = _XY_SPEED * f
            if tgt is not None:
                axis.move_to(tgt)
        if z is not None:
            srv.az.move_to(z)
    return srv._pos()


def _h_goto_wait(srv, conn, rid, args, progress, cancel):
    srv._require_motion_ok()
    x, y, z = _goto_targets(srv, args)
    with srv.lock:
        srv.speed_modifier = 3              # internal moves force 3
        for axis, tgt in ((srv.ax, x), (srv.ay, y)):
            axis.speed = _XY_SPEED
            if tgt is not None:
                axis.move_to(tgt)
        if z is not None:
            srv.az.move_to(z)
    progress({"phase": "move", "state": "moving"})
    arrived = True
    while any(a.moving() for a in (srv.ax, srv.ay, srv.az)):
        if cancel.wait(0.03):
            with srv.lock:
                srv.ax.halt()
                srv.ay.halt()
            arrived = False
            break
        if srv.safe_mode:
            with srv.lock:
                srv.ax.halt()
                srv.ay.halt()
            arrived = False
            break
    out = srv._pos()
    out["arrived"] = arrived
    return out


def _h_jog(srv, conn, rid, args):
    srv._require_connected()               # deliberately NOT safeMode-gated
    axis = args.get("axis")
    if axis not in ("x", "y", "z"):
        raise SimError("BAD_ARGS", "axis must be 'x', 'y' or 'z'")
    delta = srv._num(args, "delta")
    with srv.lock:
        a = {"x": srv.ax, "y": srv.ay, "z": srv.az}[axis]
        target = a.pos() + delta
    if axis in ("x", "y"):
        srv._check_envelope(**{axis: target})
    else:
        srv._check_envelope(z=target)
    with srv.lock:
        if axis in ("x", "y"):
            a.speed = _XY_SPEED * _SPEED_FACTOR[srv.speed_modifier]
        a.move_to(target)
    return srv._pos()


def _h_home(srv, conn, rid, args, progress, cancel):
    srv._require_motion_ok()
    with srv.lock:
        for axis, tgt in ((srv.ax, 0.0), (srv.ay, 0.0), (srv.az, 0.0)):
            axis.speed = _XY_SPEED if axis is not srv.az else _Z_SPEED
            axis.move_to(tgt)
    progress({"phase": "home", "state": "seeking"})
    while any(a.moving() for a in (srv.ax, srv.ay, srv.az)):
        if cancel.wait(0.03) or srv.safe_mode:
            with srv.lock:
                srv.ax.halt()
                srv.ay.halt()
            return {"homed": False}
    with srv.lock:
        srv.homed = True
    srv.log_event("Stage homed")
    return {"homed": True}


def _h_stop_stage(srv, conn, rid, args):
    srv._require_connected()
    with srv.lock:
        srv.ax.halt()
        srv.ay.halt()                      # X and Y only - no Z stop
    return {"stopped": True}


def _h_wait_for_stop(srv, conn, rid, args, progress, cancel):
    srv._require_connected()
    timeout_ms = srv._num(args, "timeoutMs", required=False, default=30000.0)
    deadline = time.monotonic() + timeout_ms / 1000.0
    while any(a.moving() for a in (srv.ax, srv.ay, srv.az)):
        if time.monotonic() > deadline:
            return {"stopped": False}
        if cancel.wait(0.03):
            return {"stopped": False}
    return {"stopped": True}


def _h_stepper_speed(srv, conn, rid, args):
    srv._require_connected()
    mod = args.get("modifier")
    if not isinstance(mod, int) or mod not in (1, 2, 3, 4):
        raise SimError("BAD_ARGS", "modifier must be an integer 1..4")
    with srv.lock:
        srv.speed_modifier = mod
    return {"modifier": mod}


# ------------------------------------------------------------- hardware

def _h_connect(srv, conn, rid, args):
    with srv.lock:
        srv.connected = True
    srv.log_event("Controller connected")
    return {"connected": True}


def _h_disconnect(srv, conn, rid, args):
    with srv.lock:
        srv.connected = False
        srv.live = False
    srv.log_event("Controller disconnected")
    return {"connected": False}


def _h_set_led(srv, conn, rid, args):
    srv._require_connected()
    power = srv._num(args, "power")
    if power < 0 or power > 100:
        raise SimError("BAD_ARGS", "power must be 0..100")
    with srv.lock:
        prev, srv.led_power = srv.led_power, power
    return {"power": power, "prevPower": prev}


def _h_select_wavelength(srv, conn, rid, args):
    srv._require_connected()
    nm = str(args.get("nm", "")).strip()
    if nm not in _WAVELENGTHS:
        raise SimError("BAD_ARGS", "nm must be 405 or 365")
    with srv.lock:
        prev, srv.wavelength = srv.wavelength, nm
        srv.sliced = False if prev != nm else srv.sliced
    return {"wavelength": nm, "prevWavelength": prev}


# -------------------------------------------------------------- imaging

def _h_grab_frame(srv, conn, rid, args):
    srv._require_connected()
    fmt = args.get("format", "png")
    if fmt not in ("png", "raw"):
        raise SimError("BAD_ARGS", "format must be 'png' or 'raw'")
    d = args.get("downsample", 2)
    if not isinstance(d, (int, float)) or int(d) < 1:
        raise SimError("BAD_ARGS", "downsample must be a positive integer")
    pixels, w, h = srv._frame(int(d))
    if fmt == "png":
        payload = png_encode_gray(pixels, w, h)
    else:
        # column-major mono buffer (MATLAB fr(:) convention)
        payload = bytes(pixels[y * w + x]
                        for x in range(w) for y in range(h))
    with srv.lock:
        # umPerPx here is the NATIVE full-res scale (before downsample),
        # matching the real app's grabFrame metadata (server >= 2607).
        meta = {"downsample": int(d), "umPerPx": _UM_PER_PX[srv.mag],
                "mag": f"x{srv.mag}", "wavelength": srv.wavelength,
                "stage": srv._pos()}
    return {"width": w, "height": h, "channels": 1, "format": fmt,
            "dataBase64": base64.b64encode(payload).decode("ascii"),
            **meta}


def _h_set_gain(srv, conn, rid, args):
    srv._require_connected()
    gain = srv._num(args, "gain")
    if gain < 0 or gain > 500:
        raise SimError("BAD_ARGS", "gain must be 0..500")
    with srv.lock:
        srv.gain = gain
    return {"gain": gain}


def _h_set_exposure(srv, conn, rid, args):
    us = args.get("us", args.get("ms"))
    if us is None:
        raise SimError("BAD_ARGS", "missing arg 'us'")
    try:
        us = float(us)
    except (TypeError, ValueError):
        raise SimError("BAD_ARGS", "us must be a number")
    us = max(1.0, min(30000.0, us))
    with srv.lock:
        srv.exposure_us = us
    out = {"us": us}
    if "us" not in args:
        out["note"] = "'ms' is a deprecated alias for 'us'"
    return out


def _h_capture_image(srv, conn, rid, args):
    srv._require_connected()
    path = args.get("file")
    if path is None:
        import tempfile
        path = os.path.join(tempfile.gettempdir(),
                            f"sim_capture_{int(time.time())}.png")
    pixels, w, h = srv._frame(1)
    with open(path, "wb") as f:
        f.write(png_encode_gray(pixels, w, h))
    return {"file": path}


def _h_start_live(srv, conn, rid, args):
    srv._require_connected()
    with srv.lock:
        changed = not srv.live
        srv.live = True
    return {"live": True, "changed": changed}


def _h_stop_live(srv, conn, rid, args):
    srv._require_connected()
    with srv.lock:
        changed = srv.live
        srv.live = False
    return {"live": False, "changed": changed}


def _h_auto_exposure(srv, conn, rid, args):
    srv._require_connected()
    b = srv._num(args, "brightness", required=False, default=None)
    if b is not None and (b < 1 or b > 100):
        raise SimError("BAD_ARGS", "brightness must be 1..100")
    with srv.lock:
        if b is not None:
            srv.auto_brightness = b
        # sim: converge instantly to a plausible exposure
        srv.exposure_us = round(40.0 * srv.auto_brightness, 1)
    return {"armed": True, "brightness": srv.auto_brightness}


def _h_get_focus_offset(srv, conn, rid, args):
    srv._require_connected()
    if not srv.live:
        raise SimError("INTERNAL", "live view not running")
    with srv.lock:
        offset = _FOCUS_Z - srv.az.pos()
    return {"offsetUm": round(offset, 2), "valid": True}


# --------------------------------------------------------------- design

def _h_load_design(srv, conn, rid, args):
    path = args.get("path")
    if not path or not isinstance(path, str):
        raise SimError("BAD_ARGS", "missing arg 'path'")
    if not os.path.isfile(path):
        raise SimError("BAD_ARGS", f"file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".gds", ".dxf", ".cif", ".oas", ".gbr", ".ger", ".gtl", ".gbl"):
        raise SimError("BAD_ARGS",
                       "path must be a .gds, .dxf, .cif, .oas, "
                       "or Gerber .gbr/.ger/.gtl/.gbl file")
    if ext == ".gds":
        meta = scan_gds(path)
    else:
        # .dxf/.cif/.oas/gerber: the sim does not parse these - fixed stub
        # metadata (the real app routes them through its own parsers).
        meta = {"layers": [1],
                "layersDetail": [{"layer": 1, "shapes": 1}],
                "bbox": [0.0, 100.0, 0.0, 100.0]}
    exp_layer = args.get("exposureLayer")
    if exp_layer is not None:
        exp_layer = int(exp_layer)
        if exp_layer not in meta["layers"]:
            raise SimError("BAD_ARGS",
                           f"exposureLayer {exp_layer} not in design")
    else:
        exp_layer = meta["layers"][0]
    wf_layer = args.get("writefieldLayer")
    if wf_layer is not None:
        wf_layer = int(wf_layer)
        if wf_layer not in meta["layers"]:
            raise SimError("BAD_ARGS",
                           f"writefieldLayer {wf_layer} not in design")
    with srv.lock:
        srv.design = {
            "file": os.path.basename(path), "path": path,
            "layers": meta["layers"], "layersDetail": meta["layersDetail"],
            "exposureLayer": exp_layer, "writefieldLayer": wf_layer,
            "bbox": list(meta["bbox"]), "rotation": 0.0, "scale": 1.0,
            "isGreyScale": False, "inverted": False,
        }
        srv.sliced = False
        srv.num_wf = 0
        srv.stale_progress = srv.paused_wf > 0
    srv.log_event(f"Design loaded: {os.path.basename(path)}")
    return {"file": srv.design["file"], "path": path,
            "layers": meta["layers"], "exposureLayer": exp_layer,
            "writefieldLayer": wf_layer, "bbox": list(meta["bbox"])}


def _require_design(srv) -> dict:
    if srv.design is None:
        raise SimError("NO_DESIGN", "no design loaded")
    return srv.design


def _h_get_design_info(srv, conn, rid, args):
    with srv.lock:
        if srv.design is None:
            return {"loaded": False}
        d = srv.design
        return {"loaded": True, "layers": d["layers"],
                "layersDetail": d["layersDetail"],
                "exposureLayer": d["exposureLayer"],
                "writefieldLayer": d["writefieldLayer"],
                "rotation": d["rotation"], "scale": d["scale"],
                "isGreyScale": d["isGreyScale"], "inverted": d["inverted"],
                "sourceFile": d["path"], "sliced": srv.sliced,
                "writeFieldRdy": srv.num_wf, "bbox": list(d["bbox"])}


def _h_get_design_preview(srv, conn, rid, args):
    _require_design(srv)
    return {"available": False,
            "reason": "vector design - use getDesignInfo bbox"}


def _h_slice(srv, conn, rid, args, progress, cancel):
    d = _require_design(srv)
    n = srv._wf_grid()
    for i in range(1, n + 1):
        if cancel.wait(0.04):
            with srv.lock:
                srv.sliced = False
            return {"sliced": False}
        progress({"phase": "slice", "wf": i, "totalWF": n})
    with srv.lock:
        srv.sliced = True
        srv.num_wf = n
    srv.log_event(f"Design sliced: {n} writefields")
    return {"sliced": True}


def _h_get_slice_stats(srv, conn, rid, args):
    with srv.lock:
        if not srv.sliced or srv.design is None:
            return {"sliced": False, "numWritefields": 0, "numClustered": 0,
                    "centerUnits": "um", "centersExtent": [0, 0, 0, 0]}
        bx = srv.design["bbox"]
        out = {"sliced": True, "numWritefields": srv.num_wf,
               "numClustered": srv.num_wf, "centerUnits": "um",
               "centersExtent": list(bx)}
        if args.get("includeGeometry"):
            wf_w, wf_h = _WRITEFIELD[srv.mag]
            centers = []
            boxes = []
            nx = max(1, int(math.ceil((bx[1] - bx[0]) / wf_w)))
            ny = max(1, int(math.ceil((bx[3] - bx[2]) / wf_h)))
            for iy in range(ny):
                for ix in range(nx):
                    cx = bx[0] + (ix + 0.5) * wf_w
                    cy = bx[2] + (iy + 0.5) * wf_h
                    centers.append([round(cx, 3), round(cy, 3)])
                    boxes.append([round(cx - wf_w / 2, 3),
                                  round(cx + wf_w / 2, 3),
                                  round(cy - wf_h / 2, 3),
                                  round(cy + wf_h / 2, 3)])
            out["centers"] = centers
            out["boxes"] = boxes
        return out


def _bbox_after(points) -> List[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), max(xs), min(ys), max(ys)]


def _h_translate_design(srv, conn, rid, args):
    d = _require_design(srv)
    dx = srv._num(args, "dx")
    dy = srv._num(args, "dy")
    with srv.lock:
        b = d["bbox"]
        d["bbox"] = [b[0] + dx, b[1] + dx, b[2] + dy, b[3] + dy]
        srv.sliced = False
        return {"bbox": list(d["bbox"]), "sliced": False}


def _pivot(args, srv, b) -> Tuple[float, float]:
    cx = srv._num(args, "cx", required=False, default=None)
    cy = srv._num(args, "cy", required=False, default=None)
    if (cx is None) != (cy is None):
        raise SimError("BAD_ARGS", "provide both cx and cy, or neither")
    if cx is None:
        return (b[0] + b[1]) / 2.0, (b[2] + b[3]) / 2.0
    return cx, cy


def _h_rotate_design(srv, conn, rid, args):
    d = _require_design(srv)
    deg = srv._num(args, "deg")
    with srv.lock:
        b = d["bbox"]
        cx, cy = _pivot(args, srv, b)
        rad = math.radians(deg)
        cos, sin = math.cos(rad), math.sin(rad)
        corners = [(b[0], b[2]), (b[1], b[2]), (b[1], b[3]), (b[0], b[3])]
        rotated = [(cx + (x - cx) * cos - (y - cy) * sin,
                    cy + (x - cx) * sin + (y - cy) * cos)
                   for x, y in corners]
        d["bbox"] = _bbox_after(rotated)
        d["rotation"] = (d["rotation"] + deg) % 360.0
        srv.sliced = False
        return {"bbox": list(d["bbox"]), "rotation": d["rotation"],
                "sliced": False}


def _h_scale_design(srv, conn, rid, args):
    d = _require_design(srv)
    factor = srv._num(args, "factor")
    if factor <= 0:
        raise SimError("BAD_ARGS", "factor must be > 0")
    with srv.lock:
        b = d["bbox"]
        cx, cy = _pivot(args, srv, b)
        d["bbox"] = [cx + (b[0] - cx) * factor, cx + (b[1] - cx) * factor,
                     cy + (b[2] - cy) * factor, cy + (b[3] - cy) * factor]
        d["scale"] = d["scale"] * factor
        srv.sliced = False
        return {"bbox": list(d["bbox"]), "scale": d["scale"],
                "sliced": False}


def _h_set_design_layers(srv, conn, rid, args):
    d = _require_design(srv)
    with srv.lock:
        changed = False
        if "exposureLayer" in args and args["exposureLayer"] is not None:
            layer = int(args["exposureLayer"])
            if layer not in d["layers"]:
                raise SimError("BAD_ARGS", f"layer {layer} not in design")
            changed = changed or d["exposureLayer"] != layer
            d["exposureLayer"] = layer
        if "writefieldLayer" in args:
            wf = args["writefieldLayer"]
            if wf is not None and not (isinstance(wf, float) and math.isnan(wf)):
                wf = int(wf)
                if wf not in d["layers"]:
                    raise SimError("BAD_ARGS", f"layer {wf} not in design")
            else:
                wf = None
            changed = changed or d["writefieldLayer"] != wf
            d["writefieldLayer"] = wf
        if changed:
            srv.sliced = False
        return {"exposureLayer": d["exposureLayer"],
                "writefieldLayer": d["writefieldLayer"],
                "layers": d["layers"], "sliced": srv.sliced}


# ------------------------------------------------------------ dose/expose

def _h_set_dose(srv, conn, rid, args):
    dose = srv._num(args, "dose", required=False, default=0.0)
    if dose < 0:
        raise SimError("BAD_ARGS", "dose must be >= 0")
    params = srv._dose_params(dose)
    with srv.lock:
        srv.dose = dose
        srv.override = None
    return params


def _h_get_expose_parameters(srv, conn, rid, args):
    dose = srv._num(args, "dose", required=False, default=None)
    with srv.lock:
        if dose is None:
            if srv.override is not None:
                out = dict(srv.override)
                out["valid"] = True
                return out
            dose = srv.dose
    if dose < 0:
        raise SimError("BAD_ARGS", "dose must be >= 0")
    params = srv._dose_params(dose)
    params["valid"] = True
    return params


def _h_set_expose_override(srv, conn, rid, args):
    power = srv._num(args, "power")
    duration = srv._num(args, "durationMs")
    if power < 0 or power > 1000:
        raise SimError("BAD_ARGS", "power must be 0..1000")
    if duration <= 0:
        raise SimError("BAD_ARGS", "durationMs must be > 0")
    packets = max(1, int(round(duration / _PACKET_MS)))
    quantized = packets * _PACKET_MS
    with srv.lock:
        srv.override = {"dose": round(power * quantized / _DOSE_DIV, 4),
                        "power": power,
                        "durationMs": round(quantized, 4),
                        "numPackets": packets}
        srv.dose = srv.override["dose"]
        return {"power": power, "durationMs": round(quantized, 4),
                "numPackets": packets}


def _h_focus_to(srv, conn, rid, args, progress, cancel):
    srv._require_motion_ok()
    target = args.get("target")
    keywords = {"expose": _FOCUS_Z - 20.0, "laser": _FOCUS_Z,
                "resist": _FOCUS_Z + 20.0}
    if isinstance(target, str):
        if target not in keywords:
            raise SimError("BAD_ARGS",
                           "target must be a number or expose/laser/resist")
        z = keywords[target]
    else:
        try:
            z = float(target)
        except (TypeError, ValueError):
            raise SimError("BAD_ARGS", "target must be a number or keyword")
        if not math.isfinite(z):
            raise SimError("BAD_ARGS", "target must be finite")
    srv._check_envelope(z=z)
    with srv.lock:
        srv.az.move_to(z)
    progress({"phase": "focus", "state": "moving"})
    while srv.az.moving():
        if cancel.wait(0.03) or srv.safe_mode:
            return {"success": False}
    return {"success": True}


def _h_expose(srv, conn, rid, args, progress, cancel):
    srv._require_emission_ok()
    _require_design(srv)
    if not srv.sliced:
        raise SimError("INTERNAL", "design not sliced - run slice first")
    n = srv.num_wf
    t0 = time.monotonic()
    done = 0
    with srv.lock:
        srv.exposing = True
        srv.total_wf = n
    srv.log_event("Exposure started")
    try:
        for i in range(1, n + 1):
            with srv.lock:
                srv.current_wf = i
            progress({"phase": "expose", "wf": i, "totalWF": n})
            if cancel.wait(0.15):
                with srv.lock:
                    srv.paused_wf = i
                    srv.stale_progress = False
                srv.log_event("Exposure aborted", level="warn")
                return {"exposed": False, "writefieldsDone": done,
                        "elapsedSec": round(time.monotonic() - t0, 2)}
            if srv.safe_mode:
                with srv.lock:
                    srv.paused_wf = i
                raise SimError("INTERLOCK", "e-stop during exposure")
            done = i
        with srv.lock:
            srv.paused_wf = 0
        srv.log_event("Exposure complete")
        return {"exposed": True, "writefieldsDone": done,
                "elapsedSec": round(time.monotonic() - t0, 2)}
    finally:
        with srv.lock:
            srv.exposing = False
            srv.current_wf = -1
            srv.total_wf = -1


def _h_abort_expose(srv, conn, rid, args):
    stopped = srv.cancel_active()
    return {"aborted": stopped, "laserOff": True, "stoppedQueue": stopped}


def _h_cancel(srv, conn, rid, args):
    busy_id = srv.busy_id()
    stopped = srv.cancel_active()
    return {"cancelled": stopped, "stoppedQueue": stopped,
            "laserOff": True, "busyId": busy_id}


# --------------------------------------------------------------- queue

def _h_queue_add(srv, conn, rid, args):
    x = srv._num(args, "x")
    y = srv._num(args, "y")
    dose = srv._num(args, "dose")
    focus = srv._num(args, "focus")
    enabled = bool(args.get("enabled", True))
    with srv.lock:
        srv.queue_open = True
        srv.queue.append({"x": x, "y": y, "dose": dose,
                          "focus": focus, "enabled": enabled})
        return {"rows": len(srv.queue)}


def _range_count(start: float, step: float, stop: float) -> int:
    if step == 0:
        if start == stop:
            return 1
        raise SimError("BAD_ARGS", "zero step with start != stop")
    n = int(math.floor((stop - start) / step + 1e-9)) + 1
    if n < 1:
        raise SimError("BAD_ARGS", "empty range")
    return n


def _h_queue_add_array(srv, conn, rid, args):
    ds = srv._num(args, "doseStart")
    dstep = srv._num(args, "doseStep")
    dstop = srv._num(args, "doseStop")
    fs = srv._num(args, "focusStart")
    fstep = srv._num(args, "focusStep")
    fstop = srv._num(args, "focusStop")
    xsp = srv._num(args, "xSpacing")
    ysp = srv._num(args, "ySpacing")
    if xsp <= 0 or ysp <= 0:
        raise SimError("BAD_ARGS", "spacing must be > 0")
    nd = _range_count(ds, dstep, dstop)
    nf = _range_count(fs, fstep, fstop)
    if nd * nf > 300:
        raise SimError("BAD_ARGS", f"{nd * nf} jobs exceeds the 300-job cap")
    with srv.lock:
        srv.queue_open = True
        for j in range(nf):
            for i in range(nd):
                srv.queue.append({
                    "x": round(i * xsp, 3), "y": round(j * ysp, 3),
                    "dose": round(ds + i * dstep, 4),
                    "focus": round(fs + j * fstep, 4), "enabled": True})
        return {"rows": len(srv.queue), "doseCount": nd, "focusCount": nf}


def _h_queue_list(srv, conn, rid, args):
    with srv.lock:
        return {"open": srv.queue_open, "rows": len(srv.queue),
                "enabledCount": sum(1 for j in srv.queue if j["enabled"]),
                "jobs": [dict(j) for j in srv.queue]}


def _h_queue_clear(srv, conn, rid, args):
    with srv.lock:
        if not srv.queue_open:
            raise SimError("NOT_CONNECTED", "queue window not open")
        srv.queue.clear()
        return {"rows": 0}


def _queue_index(srv, args) -> int:
    idx = args.get("index")
    if not isinstance(idx, int) or isinstance(idx, bool):
        raise SimError("BAD_ARGS", "index must be an integer (1-based)")
    if idx < 1 or idx > len(srv.queue):
        raise SimError("BAD_ARGS", f"index {idx} out of range")
    return idx


def _h_queue_remove(srv, conn, rid, args):
    with srv.lock:
        if not srv.queue_open:
            raise SimError("NOT_CONNECTED", "queue window not open")
        idx = _queue_index(srv, args)
        srv.queue.pop(idx - 1)
        return {"rows": len(srv.queue)}


def _h_queue_set_enabled(srv, conn, rid, args):
    with srv.lock:
        if not srv.queue_open:
            raise SimError("NOT_CONNECTED", "queue window not open")
        idx = _queue_index(srv, args)
        if "enabled" not in args:
            raise SimError("BAD_ARGS", "missing arg 'enabled'")
        srv.queue[idx - 1]["enabled"] = bool(args["enabled"])
        return {"index": idx, "enabled": srv.queue[idx - 1]["enabled"],
                "enabledCount": sum(1 for j in srv.queue if j["enabled"])}


def _h_queue_save(srv, conn, rid, args):
    path = args.get("path")
    if not path:
        raise SimError("BAD_ARGS", "missing arg 'path'")
    with srv.lock:
        rows = [dict(j) for j in srv.queue]
    with open(path, "w", encoding="utf-8") as f:
        for j in rows:
            f.write(f"{j['x']:g},{j['y']:g},{j['dose']:g},"
                    f"{j['focus']:g},{1 if j['enabled'] else 0}\n")
    return {"rows": len(rows), "path": path}


def _h_queue_load(srv, conn, rid, args):
    path = args.get("path")
    if not path:
        raise SimError("BAD_ARGS", "missing arg 'path'")
    if not os.path.isfile(path):
        raise SimError("BAD_ARGS", f"file not found: {path}")
    jobs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 4:
                continue
            try:
                x, y, dose, focus = (float(parts[0]), float(parts[1]),
                                     float(parts[2]), float(parts[3]))
            except ValueError:
                continue          # header or junk line
            enabled = True
            if len(parts) >= 5:
                enabled = parts[4].lower() not in ("0", "false", "no")
            jobs.append({"x": x, "y": y, "dose": dose,
                         "focus": focus, "enabled": enabled})
    with srv.lock:
        srv.queue_open = True
        srv.queue = jobs
        return {"rows": len(jobs)}


def _h_queue_start(srv, conn, rid, args, progress, cancel):
    srv._require_emission_ok()
    with srv.lock:
        if not srv.queue_open and not srv.queue:
            raise SimError("NOT_CONNECTED", "queue window not open")
        jobs = [(i + 1, dict(j)) for i, j in enumerate(srv.queue)
                if j["enabled"]]
    total = len(jobs)
    srv.log_event(f"Queue run started ({total} jobs)")
    with srv.lock:
        srv.exposing = True
        srv.total_wf = total
    try:
        for k, (row, job) in enumerate(jobs, start=1):
            with srv.lock:
                srv.current_wf = k
                srv.ax.move_to(job["x"])
                srv.ay.move_to(job["y"])
            progress({"phase": "queue", "row": row, "job": k,
                      "totalJobs": total, "x": job["x"], "y": job["y"]})
            while any(a.moving() for a in (srv.ax, srv.ay)):
                if cancel.wait(0.02):
                    break
            if cancel.wait(0.12) or srv.safe_mode:
                with srv.lock:
                    srv.paused_row = row
                srv.log_event("Queue run stopped", level="warn")
                return {"finished": False, "rows": k - 1}
        with srv.lock:
            srv.paused_row = 0
        srv.log_event("Queue run complete")
        return {"finished": True, "rows": total}
    finally:
        with srv.lock:
            srv.exposing = False
            srv.current_wf = -1
            srv.total_wf = -1


def _h_queue_stop(srv, conn, rid, args):
    with srv.lock:
        if not srv.queue_open:
            raise SimError("NOT_CONNECTED", "queue window not open")
    srv.cancel_active()
    return {"stopped": True}


def _h_get_resume_state(srv, conn, rid, args):
    with srv.lock:
        return {"pausedWF": srv.paused_wf,
                "staleProgress": srv.stale_progress,
                "pausedQueueRow": srv.paused_row}


# ------------------------------------------------------------- settings

def _h_get_settings(srv, conn, rid, args):
    with srv.lock:
        out = json.loads(json.dumps(srv.settings))
    out.pop("externalInterface", None)
    return out


def _split_path(path: str) -> List[str]:
    parts = [p for p in str(path).split(".") if p]
    if not parts:
        raise SimError("BAD_ARGS", "missing path")
    if parts[0] == "externalInterface":
        raise SimError("BAD_ARGS", "externalInterface is not accessible")
    return parts


def _h_get_setting(srv, conn, rid, args):
    if "path" not in args:
        raise SimError("BAD_ARGS", "missing arg 'path'")
    parts = _split_path(args["path"])
    with srv.lock:
        node: Any = srv.settings
        for p in parts:
            if not isinstance(node, dict) or p not in node:
                raise SimError("BAD_ARGS", f"path not found: {args['path']}")
            node = node[p]
    return {"path": args["path"], "value": node}


def _h_set_setting(srv, conn, rid, args):
    key = args.get("key")
    if not key or "." in str(key):
        raise SimError("BAD_ARGS", "key must be a top-level name (no dots)")
    if key == "externalInterface":
        raise SimError("BAD_ARGS", "externalInterface is not accessible")
    if "value" not in args:
        raise SimError("BAD_ARGS", "missing arg 'value'")
    with srv.lock:
        srv.settings[key] = args["value"]
    return {"key": key, "value": args["value"]}


def _h_set_setting_path(srv, conn, rid, args):
    if "path" not in args:
        raise SimError("BAD_ARGS", "missing arg 'path'")
    if "value" not in args:
        raise SimError("BAD_ARGS", "missing arg 'value'")
    parts = _split_path(args["path"])
    with srv.lock:
        node = srv.settings
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise SimError("BAD_ARGS", f"path blocked at '{p}'")
        node[parts[-1]] = args["value"]
    return {"path": args["path"], "value": args["value"]}


# ------------------------------------------------------- magnification

def _parse_mag(raw) -> str:
    s = str(raw).strip().lower().replace("x", "")
    try:
        v = float(s)
    except ValueError:
        raise SimError("BAD_ARGS", f"unknown magnification: {raw!r}")
    for m in _MAGS:
        if abs(float(m) - v) < 1e-9:
            return m
    raise SimError("BAD_ARGS", f"unknown magnification: {raw!r}")


def _mag_fields(srv, mag: str) -> dict:
    wf = _WRITEFIELD[mag]
    # Match the real app schema: writeFieldx (X) and writeField (Y) are
    # SEPARATE scalars, not one [x, y] list. maxWriteField (capabilities)
    # is the per-mag cap; here the setting equals the cap (in-range).
    return {"umPerPx": _UM_PER_PX[mag], "LSBperMicron": 3.02,
            "galvoOffset": [12.0, -8.0],
            "writeFieldx": wf[0], "writeField": wf[1],
            "doseTgt": srv.dose, "camExposure": srv.exposure_us,
            "gain": srv.gain}


def _h_get_mag_settings(srv, conn, rid, args):
    with srv.lock:
        mag = _parse_mag(args["mag"]) if args.get("mag") is not None else srv.mag
        wl = str(args.get("wavelength", srv.wavelength))
        if wl not in _WAVELENGTHS:
            raise SimError("BAD_ARGS", "wavelength must be 405 or 365")
        return {"mag": mag, "wavelength": wl, "fields": _mag_fields(srv, mag)}


def _h_set_mag_settings(srv, conn, rid, args):
    fields = args.get("fields")
    if not isinstance(fields, dict):
        raise SimError("BAD_ARGS", "fields must be an object")
    known = set(_mag_fields(srv, srv.mag))
    applied = [k for k in fields if k in known]
    ignored = [k for k in fields if k not in known]
    with srv.lock:
        mag = _parse_mag(args["mag"]) if args.get("mag") is not None else srv.mag
        if "umPerPx" in fields:
            try:
                _UM_PER_PX[mag] = float(fields["umPerPx"])
            except (TypeError, ValueError):
                raise SimError("BAD_ARGS", "umPerPx must be a number")
    return {"mag": mag, "wavelength": srv.wavelength,
            "applied": applied, "ignored": ignored}


def _h_set_magnification(srv, conn, rid, args):
    mag = _parse_mag(args.get("mag"))
    with srv.lock:
        srv.mag = mag
        srv.sliced = False
        return {"mag": mag, "wavelength": srv.wavelength,
                "umPerPx": _UM_PER_PX[mag]}


# --------------------------------------------------------------- system

def _h_align(srv, conn, rid, args):
    srv._require_motion_ok()
    mode = args.get("mode", "manual")
    if mode != "manual":
        raise SimError("BAD_ARGS", "mode must be 'manual'")
    return {"started": True, "mode": "manual"}


def _h_get_wafer_info(srv, conn, rid, args):
    return {"datum": [0.0, 0.0], "frame": {"valid": False},
            "edges": {"found": False}}


def _h_get_placement_info(srv, conn, rid, args):
    """Read-only micron offset chain: stageTarget = designPos + xyWarp +
    galvoOffset + alignOffset + waferDatum. The sim tracks a per-mag
    galvoOffset (see _mag_fields); the others are untracked here, so they
    read as zero."""
    with srv.lock:
        galvo = list(_mag_fields(srv, srv.mag)["galvoOffset"])
    xy_warp = [0.0, 0.0]
    align_offset = [0.0, 0.0]
    wafer_datum = [0.0, 0.0]
    total = [xy_warp[0] + galvo[0] + align_offset[0] + wafer_datum[0],
             xy_warp[1] + galvo[1] + align_offset[1] + wafer_datum[1]]
    return {"xyWarp": xy_warp, "galvoOffset": galvo,
            "alignOffset": align_offset, "waferDatum": wafer_datum,
            "total": total}


def _h_save_data(srv, conn, rid, args):
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "sim_data_temp.mat")
    with open(path, "wb") as f:
        f.write(b"SIMDATA\n")
    return {"saved": True, "file": path}


def _h_screenshot(srv, conn, rid, args):
    path = args.get("file")
    if path is None:
        import tempfile
        path = os.path.join(tempfile.gettempdir(),
                            f"sim_screenshot_{int(time.time())}.png")
    pixels, w, h = srv._frame(2)
    with open(path, "wb") as f:
        f.write(png_encode_gray(pixels, w, h))
    return {"file": path}


# ----------------------------------------------------- safety/telemetry

def _h_subscribe(srv, conn, rid, args):
    topics = args.get("topics")
    if not isinstance(topics, list) or not topics:
        raise SimError("BAD_ARGS", "topics must be a non-empty list")
    valid = {"state", "estop", "log", "error"}
    for t in topics:
        if t not in valid:
            raise SimError("BAD_ARGS", f"unknown topic '{t}'")
    conn.subs.update(topics)
    return {"subscribed": sorted(conn.subs)}


def _h_unsubscribe(srv, conn, rid, args):
    if "topics" not in args:
        raise SimError("BAD_ARGS", "missing arg 'topics'")
    topics = args.get("topics") or []
    if not topics:
        conn.subs.clear()
    else:
        conn.subs.difference_update(topics)
    return {"subscribed": sorted(conn.subs)}


def _h_acknowledge_estop(srv, conn, rid, args):
    if args.get("confirm") is not True:
        raise SimError("BAD_ARGS", "confirm:true required")
    with srv.lock:
        if not srv.connected:
            raise SimError("INTERLOCK", "controller disconnected")
        if srv.door != "closed":
            raise SimError("INTERLOCK", "door open - close it first")
        srv.safe_mode = False
    srv.log_event("E-stop acknowledged, safe mode cleared")
    return {"safeMode": False}


# ------------------------------------------------------ sim-only injectors

def _h_sim_estop(srv, conn, rid, args):
    active = bool(args.get("active", True))
    with srv.lock:
        srv.safe_mode = active
        if active:
            srv.ax.halt()
            srv.ay.halt()
    if active:
        srv.cancel_active()
        srv.broadcast({"event": "estop", "source": "sim", "safeMode": True},
                      topic="estop")
        srv.log_event("E-STOP triggered (sim)", level="warn")
    return {"safeMode": srv.safe_mode}


def _h_sim_door(srv, conn, rid, args):
    is_open = bool(args.get("open", True))
    with srv.lock:
        srv.door = "open" if is_open else "closed"
    srv.log_event(f"Door {'opened' if is_open else 'closed'} (sim)")
    return {"door": srv.door}


_HANDLERS = {
    "ping": _h_ping, "getState": _h_get_state,
    "getCapabilities": _h_get_capabilities,
    "listCommands": _h_list_commands, "getLicense": _h_get_license,
    "getPos": _h_get_pos, "goto": _h_goto, "gotoWait": _h_goto_wait,
    "jog": _h_jog, "home": _h_home, "stopStage": _h_stop_stage,
    "waitForStop": _h_wait_for_stop, "stepperSpeed": _h_stepper_speed,
    "connect": _h_connect, "disconnect": _h_disconnect,
    "setLED": _h_set_led, "selectWavelength": _h_select_wavelength,
    "grabFrame": _h_grab_frame, "setGain": _h_set_gain,
    "setExposure": _h_set_exposure, "captureImage": _h_capture_image,
    "startLive": _h_start_live, "stopLive": _h_stop_live,
    "autoExposure": _h_auto_exposure, "getFocusOffset": _h_get_focus_offset,
    "loadDesign": _h_load_design, "getDesignInfo": _h_get_design_info,
    "getDesignPreview": _h_get_design_preview, "slice": _h_slice,
    "getSliceStats": _h_get_slice_stats,
    "translateDesign": _h_translate_design,
    "rotateDesign": _h_rotate_design, "scaleDesign": _h_scale_design,
    "setDesignLayers": _h_set_design_layers,
    "setDose": _h_set_dose,
    "getExposeParameters": _h_get_expose_parameters,
    "setExposeOverride": _h_set_expose_override,
    "focusTo": _h_focus_to, "expose": _h_expose,
    "abortExpose": _h_abort_expose, "cancel": _h_cancel,
    "queueAdd": _h_queue_add, "queueAddArray": _h_queue_add_array,
    "queueLoad": _h_queue_load, "queueSave": _h_queue_save,
    "queueStart": _h_queue_start, "queueStop": _h_queue_stop,
    "queueList": _h_queue_list, "queueClear": _h_queue_clear,
    "queueRemove": _h_queue_remove, "queueSetEnabled": _h_queue_set_enabled,
    "getResumeState": _h_get_resume_state,
    "getSettings": _h_get_settings, "setSetting": _h_set_setting,
    "getSetting": _h_get_setting, "setSettingPath": _h_set_setting_path,
    "getMagSettings": _h_get_mag_settings,
    "setMagSettings": _h_set_mag_settings,
    "setMagnification": _h_set_magnification,
    "align": _h_align, "getWaferInfo": _h_get_wafer_info,
    "getPlacementInfo": _h_get_placement_info,
    "saveData": _h_save_data, "screenshot": _h_screenshot,
    "subscribe": _h_subscribe, "unsubscribe": _h_unsubscribe,
    "acknowledgeEstop": _h_acknowledge_estop,
    # sim-only injectors (not reported by listCommands)
    "simEstop": _h_sim_estop, "simDoor": _h_sim_door,
}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="BeamXplorer offline simulator (NDJSON TCP)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5760)
    ap.add_argument("--no-expose", action="store_true",
                    help="start with allowExpose=false (emission refused)")
    ap.add_argument("--safemode", action="store_true",
                    help="start in safeMode (e-stop latched)")
    ap.add_argument("--telemetry-hz", type=float, default=5.0)
    opts = ap.parse_args(argv)
    srv = SimServer(host=opts.host, port=opts.port,
                    allow_expose=not opts.no_expose,
                    safemode=opts.safemode, telemetry_hz=opts.telemetry_hz)
    srv.start()
    print(f"BeamXplorer sim on TCP:{srv.port} "
          f"(allowExpose={srv.allow_expose}, safeMode={srv.safe_mode})")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
