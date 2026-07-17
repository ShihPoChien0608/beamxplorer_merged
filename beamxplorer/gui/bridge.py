"""Threaded SDK bridge — the ONLY module that touches beamxplorer.client.

The SDK's telemetry + on_progress callbacks fire on the transport READER
thread. Tk is single-threaded and must be touched only from the main
thread. This bridge is the airlock:

* Reader-thread events (state/estop/log/error) and worker results are put
  on a ``queue.Queue``; a Tk ``root.after(40 ms)`` pump drains it on the
  main thread and dispatches to ``on(topic, cb)`` listeners.
* 5 Hz ``state`` events are COALESCED per pump tick (only the newest is
  delivered) so a slow UI never falls behind the stream.
* Two worker lanes:
    - **quick**: every synchronous RPC. stop_stage / cancel / abort_expose
      go here so STOP-class actions never queue behind anything.
    - **long-op**: the single-slot async ops (goto_wait, home, slice,
      focus_to, expose, queue_start). A client-side ``active_op`` mirror
      rejects a second long-op with a friendly message instead of eating a
      server BUSY round-trip.
* Error codes are mapped to plain operator sentences; the raw code/detail
  is echoed to the ``log`` topic (the Console tab shows it).

The bridge is Tk-free: it only needs a ``root`` for ``after`` scheduling,
injected at :meth:`start_pump`. That keeps it unit-testable with a fake
transport (see tests/test_gui_bridge.py).
"""

from __future__ import annotations

import queue
import threading
from typing import Any, Callable, Dict, List, Optional

from beamxplorer import BeamXplorer, BeamXplorerError


# Long-op commands (single async slot, mirror client-side).
LONG_OPS = {"goto_wait", "home", "slice", "focus_to", "expose",
            "queue_start", "wait_for_stop"}

# code -> operator sentence (raw detail still goes to the Console log).
_ERR_MESSAGES = {
    "NOT_CONNECTED": "Hardware not connected",
    "BUSY": "The machine is busy with another operation",
    "BAD_ARGS": "Invalid value",
    "LICENSE_DENIED": "Exposure is disabled by the license policy",
    "INTERLOCK": "Blocked by safety interlock — check e-stop and door",
    "NO_DESIGN": "No design is loaded",
    "TIMEOUT": "The operation timed out",
    "UNKNOWN_CMD": "Command not supported by this machine",
    "ORIGIN_DENIED": "Connection origin refused",
    "INTERNAL": "The machine reported an internal error",
}


def friendly_error(err: BeamXplorerError, context: str = "") -> str:
    """Map a typed SDK error to a plain sentence. Motion BAD_ARGS becomes a
    range hint; everything else uses the code table."""
    code = getattr(err, "code", "INTERNAL")
    if code == "BAD_ARGS" and context == "motion":
        return "Position outside stage limits"
    return _ERR_MESSAGES.get(code, str(err))


class _Signal:
    """A tiny reader-thread → pump message."""
    __slots__ = ("topic", "payload")

    def __init__(self, topic: str, payload: Any):
        self.topic = topic
        self.payload = payload


class Bridge:
    def __init__(self, host: str = "127.0.0.1", port: Optional[int] = None,
                 transport: str = "tcp"):
        self.host = host
        self.port = port
        self.transport = transport

        self.bx: Optional[BeamXplorer] = None
        self.connected = False
        self.last_state: Optional[dict] = None
        self.capabilities: Optional[dict] = None
        self.active_op: Optional[str] = None

        self._q: "queue.Queue[_Signal]" = queue.Queue()
        self._listeners: Dict[str, List[Callable[[Any], None]]] = {}
        self._root = None
        self._pump_scheduled = False
        self._alive = True

        # worker lanes
        self._quick = _Lane("bx-quick")
        self._long = _Lane("bx-long")
        self._op_lock = threading.Lock()

        # The pump forwards ("_result", (cb, value)) items to their callback
        # on the main thread — this is how worker results reach the UI.
        self.on("_result", self._route_result)

    @staticmethod
    def _route_result(item) -> None:
        cb, value = item
        try:
            cb(value)
        except Exception:
            pass

    # ------------------------------------------------------- listener API

    def on(self, topic: str, cb: Callable[[Any], None]) -> None:
        self._listeners.setdefault(topic, []).append(cb)

    def _emit_local(self, topic: str, payload: Any) -> None:
        """Dispatch on the main thread (called only from the pump)."""
        for cb in list(self._listeners.get(topic, [])):
            try:
                cb(payload)
            except Exception:
                pass

    def _post(self, topic: str, payload: Any) -> None:
        """Enqueue from ANY thread; the pump delivers it on the main thread."""
        self._q.put(_Signal(topic, payload))

    def log(self, message: str, level: str = "info") -> None:
        # Tee failures to the persistent error log. Every tab already funnels
        # through here, so this is the one place that catches them all — and the
        # Console tab it posts to dies with the process, which is exactly the
        # problem. `info` chatter is deliberately not persisted: the file is for
        # reading after something went wrong.
        if level in ("warn", "warning", "error"):
            try:
                from .. import errorlog
                errorlog.record(message, level=level, source="app")
            except Exception:
                pass
        self._post("log", {"message": message, "level": level})

    # --------------------------------------------------------------- pump

    def start_pump(self, root) -> None:
        self._root = root
        self._alive = True
        self._schedule_pump()

    def _schedule_pump(self) -> None:
        if self._root is not None and self._alive:
            self._root.after(40, self._pump)

    def _pump(self) -> None:
        if not self._alive:
            return
        latest_state: Optional[dict] = None
        drained: List[_Signal] = []
        try:
            while True:
                sig = self._q.get_nowait()
                if sig.topic == "state":
                    latest_state = sig.payload      # coalesce: keep newest
                else:
                    drained.append(sig)
        except queue.Empty:
            pass
        for sig in drained:
            self._emit_local(sig.topic, sig.payload)
        if latest_state is not None:
            self.last_state = latest_state
            self._emit_local("state", latest_state)
        self._schedule_pump()

    # ---------------------------------------------------------- connection

    def connect(self) -> None:
        if self.connected or self.bx is not None:
            return
        self.log(f"Connecting to {self.host}:{self._port()} "
                 f"({self.transport})…")
        self._quick.submit(self._do_connect)

    def _port(self) -> int:
        if self.port is not None:
            return self.port
        return 5761 if self.transport == "ws" else 5760

    def _do_connect(self) -> None:
        try:
            bx = BeamXplorer(host=self.host, port=self.port,
                             transport=self.transport, timeout=5.0)
            bx.connect()
        except Exception as e:
            self._post("connection", {"connected": False, "error": str(e)})
            self.log(f"Connect failed: {e}", "warn")
            return
        self.bx = bx
        self.connected = True
        # Subscribe to telemetry (callbacks land on the reader thread → _post).
        try:
            bx.subscribe(["state", "estop", "log", "error"],
                         self._on_reader_event)
        except Exception as e:
            self.log(f"Subscribe failed: {e}", "warn")
        # Level-triggered safety init: read capabilities once.
        try:
            self.capabilities = bx.get_capabilities()
        except Exception:
            self.capabilities = None
        self._post("connection", {"connected": True,
                                  "capabilities": self.capabilities})
        self.log("Connected")

    def disconnect(self) -> None:
        bx, self.bx = self.bx, None
        self.connected = False
        self.active_op = None

        def close():
            if bx is not None:
                try:
                    bx.unsubscribe()
                except Exception:
                    pass
                try:
                    bx.close()
                except Exception:
                    pass
            self._post("connection", {"connected": False})
            self.log("Disconnected")

        self._quick.submit(close)

    def _on_reader_event(self, ev: dict) -> None:
        """Runs on the SDK reader thread — only enqueue, never touch Tk."""
        kind = ev.get("event")
        if kind == "state":
            self._post("state", ev)
        elif kind == "estop":
            self._post("estop", ev)
        elif kind == "log":
            self._post("log", {"message": ev.get("message", ""),
                               "level": ev.get("level", "info")})
        elif kind == "error":
            self._post("log", {"message": f"[{ev.get('err')}] "
                               f"{ev.get('msg', '')}", "level": "error"})
            self._post("error", ev)

    # ----------------------------------------------------------- quick RPC

    def call(self, method: str, *args,
             on_result: Optional[Callable[[Any], None]] = None,
             on_error: Optional[Callable[[str], None]] = None,
             context: str = "", log_call: bool = True, **kwargs) -> None:
        """Run a synchronous SDK method on the quick lane. Results/errors are
        delivered on the MAIN thread via on_result/on_error."""
        def work():
            if self.bx is None:
                self._deliver_error(on_error, "Not connected", method)
                return
            fn = getattr(self.bx, method, None)
            if fn is None:
                self._deliver_error(on_error, f"No such command: {method}",
                                    method)
                return
            if log_call:
                self.log(f"→ {method}({_fmt_args(args, kwargs)})", "call")
            try:
                res = fn(*args, **kwargs)
            except BeamXplorerError as e:
                self.log(f"✗ {method}: {e}", "error")
                self._deliver_error(on_error,
                                    friendly_error(e, context), method)
                return
            except Exception as e:
                self.log(f"✗ {method}: {e}", "error")
                self._deliver_error(on_error, str(e), method)
                return
            if log_call:
                self.log(f"← {_fmt_result(res)}", "resp")
            if on_result is not None:
                self._post("_result", (on_result, res))
        self._quick.submit(work)

    def raw_call(self, cmd: str, args: Optional[dict] = None,
                 on_result: Optional[Callable[[Any], None]] = None) -> None:
        """Console escape hatch: send an arbitrary command by wire name."""
        def work():
            if self.bx is None:
                self.log("Not connected", "error")
                return
            self.log(f"→ {cmd} {args or {}}", "call")
            try:
                res = self.bx._t.call(cmd, args or {})
            except BeamXplorerError as e:
                self.log(f"✗ {cmd}: {e}", "error")
                return
            except Exception as e:
                self.log(f"✗ {cmd}: {e}", "error")
                return
            self.log(f"← {_fmt_result(res)}", "resp")
            if on_result is not None:
                self._post("_result", (on_result, res))
        self._quick.submit(work)

    def _deliver_error(self, on_error, message: str, method: str) -> None:
        if on_error is not None:
            self._post("_result", (on_error, message))

    # ------------------------------------------------------------ long ops

    def start_op(self, method: str, *args, label: str = "",
                 on_done: Optional[Callable[[dict], None]] = None,
                 on_error: Optional[Callable[[str], None]] = None,
                 on_progress: Optional[Callable[[dict], None]] = None,
                 context: str = "", **kwargs) -> bool:
        """Run a single-slot async op on the long-op lane. Returns False (and
        posts a friendly message) if another long-op is already running."""
        with self._op_lock:
            if self.active_op is not None:
                busy = self.active_op
                self._post("_result",
                           (on_error or (lambda m: None),
                            f"Already running: {busy.replace('_', ' ')}"))
                return False
            self.active_op = method

        label = label or method.replace("_", " ").title()
        self._post("op", {"active": True, "label": label, "percent": None})

        def progress_cb(payload: dict) -> None:
            # reader thread: enqueue for the main-thread progress listener
            self._post("op_progress", {"method": method, "payload": payload})
            if on_progress is not None:
                self._post("_result", (on_progress, payload))

        def work():
            if self.bx is None:
                self._finish_op(on_error, "Not connected", None, label)
                return
            fn = getattr(self.bx, method, None)
            if fn is None:
                self._finish_op(on_error, f"No such command: {method}",
                                None, label)
                return
            self.log(f"→ {method}({_fmt_args(args, kwargs)})", "call")
            try:
                res = fn(*args, on_progress=progress_cb, **kwargs)
            except BeamXplorerError as e:
                self.log(f"✗ {method}: {e}", "error")
                self._finish_op(on_error, friendly_error(e, context),
                                None, label)
                return
            except Exception as e:
                self.log(f"✗ {method}: {e}", "error")
                self._finish_op(on_error, str(e), None, label)
                return
            self.log(f"← {_fmt_result(res)}", "resp")
            self._finish_op(None, None, res, label, on_done)
        self._long.submit(work)
        return True

    def _finish_op(self, on_error, err: Optional[str], res: Optional[dict],
                   label: str, on_done=None) -> None:
        with self._op_lock:
            self.active_op = None
        self._post("op", {"active": False, "label": "Idle"})
        if err is not None:
            if on_error is not None:
                self._post("_result", (on_error, err))
        elif on_done is not None:
            self._post("_result", (on_done, res))

    # ----------------------------------------------- always-available stops

    def stop_stage(self) -> None:
        self.call("stop_stage", context="motion",
                  on_result=lambda r: self.log("Stage stopped"))

    def cancel_active(self) -> None:
        """Abort the running exposure/queue AND cancel the async op. Always
        on the quick lane so it never waits behind the long-op."""
        self.call("cancel", log_call=True,
                  on_result=lambda r: self.log("Cancelled"))

    def abort_expose(self) -> None:
        self.call("abort_expose",
                  on_result=lambda r: self.log("Exposure aborted"))

    def acknowledge_estop(self,
                          done: Optional[Callable[[bool, Optional[str]], None]]
                          = None) -> None:
        def ok(res):
            if done:
                done(True, None)
        def err(msg):
            if done:
                done(False, msg)
        self.call("acknowledge_estop", context="motion",
                  on_result=ok, on_error=err)

    # -------------------------------------------------- compute offload lane

    def run_compute(self, fn: Callable[[], Any],
                    on_done: Optional[Callable[[Any], None]] = None,
                    on_error: Optional[Callable[[str], None]] = None) -> None:
        """Run a CPU-bound callable off the Tk thread (e.g. AutoDraw pad
        detection / GDS writing). Result/error land on the main thread via
        the pump. A throwaway thread — unordered, use for one-shot compute."""
        def work():
            try:
                res = fn()
            except Exception as e:
                if on_error is not None:
                    self._post("_result", (on_error, f"{type(e).__name__}: {e}"))
                return
            if on_done is not None:
                self._post("_result", (on_done, res))
        threading.Thread(target=work, name="bx-compute", daemon=True).start()

    # --------------------------------------------------------------- teardown

    def shutdown(self) -> None:
        self._alive = False
        bx, self.bx = self.bx, None
        if bx is not None:
            try:
                bx.unsubscribe()
            except Exception:
                pass
            try:
                bx.close()
            except Exception:
                pass
        self._quick.shutdown()
        self._long.shutdown()


# ----------------------------------------------------------------- lane

class _Lane:
    """A single serialized worker thread processing submitted callables.

    One thread per lane guarantees ordering within a lane and isolation
    between lanes (a slow long-op never blocks a quick STOP)."""

    def __init__(self, name: str):
        self._q: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue()
        self._thread = threading.Thread(target=self._run, name=name,
                                        daemon=True)
        self._thread.start()

    def submit(self, fn: Callable[[], None]) -> None:
        self._q.put(fn)

    def _run(self) -> None:
        while True:
            fn = self._q.get()
            if fn is None:
                return
            try:
                fn()
            except Exception:
                pass

    def shutdown(self) -> None:
        self._q.put(None)


# ------------------------------------------------------------- formatting

def _fmt_args(args, kwargs) -> str:
    parts = [repr(a) for a in args]
    parts += [f"{k}={v!r}" for k, v in kwargs.items()
              if k not in ("on_progress",)]
    return ", ".join(parts)


def _fmt_result(res: Any) -> str:
    s = repr(res)
    return s if len(s) <= 200 else s[:197] + "…"
