"""Transports: TCP NDJSON (default) and WebSocket, sharing one protocol core.

Each call/response pair is keyed by an id allocated client-side. The
reader thread routes:

- `{"id":N,"ok":true,"result":...}`     -> resolves pending Future for id N
- `{"id":N,"ok":false,"err":...}`       -> raises mapped exception on Future N
- `{"id":N,"progress":...}`             -> calls per-id progress callback
- `{"id":N,"ok":true,"result":{"async":true,"started":true}}`
                                        -> initial of an async op; ignored
                                           by the sync future (we await the
                                           terminal); per-id `on_started`
                                           callback fires if provided
- `{"event":"...",...}`                 -> dispatched to event listeners

The reader runs as a daemon thread and dies when the socket closes.

Transports differ ONLY in byte framing:

- `TcpTransport` (alias `Transport`): one JSON object per LF-terminated line
  on 127.0.0.1:5760.
- `WsTransport`: RFC 6455 client on 127.0.0.1:5761 against the app's
  WsServer.m. That server sends exactly ONE JSON document per unmasked
  FIN=1 text frame (it strips the NDJSON newline before framing), never
  fragments its sends, never pings (it answers our pings with pongs), does
  not negotiate extensions, and rejects frames whose declared length
  exceeds 16 MB (close frame + drop-until-reconnect). It also does NOT
  close the TCP socket after a close handshake - MATLAB's tcpserver can't -
  so this client closes its own socket. The WS codec is hand-rolled stdlib
  on purpose: the interop matrix is exactly this one server, and the core
  SDK stays dependency-free.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import threading
from concurrent.futures import Future
from typing import Any, Callable, Dict, List, Optional, Tuple

from .errors import BeamXplorerError, BxTimeoutError, OriginDeniedError, err_for

_EOL = b"\n"

# Sentinel distinguishing "caller passed no timeout" (use default_timeout)
# from "caller passed timeout=None" (block indefinitely). Needed so a
# blocking async op like queue_start(timeout=None) actually blocks until the
# server finishes, instead of silently falling back to the 5s default.
_UNSET = object()

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# Opcodes (RFC 6455 5.2)
_OP_CONT, _OP_TEXT, _OP_BINARY = 0x0, 0x1, 0x2
_OP_CLOSE, _OP_PING, _OP_PONG = 0x8, 0x9, 0xA


# --------------------------------------------------------------------------
# Pure WS codec helpers (no socket, unit-testable offline)
# --------------------------------------------------------------------------

def _ws_accept_for(key: str) -> str:
    """Sec-WebSocket-Accept for a Sec-WebSocket-Key (RFC 6455 4.2.2)."""
    digest = hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _mask_bytes(mask: bytes, payload: bytes) -> bytes:
    """XOR `payload` with the repeating 4-byte `mask`.

    Whole-buffer int XOR: O(n) in C, no per-byte Python loop - matters for
    any future binary upload path; requests today are tiny.
    """
    if not payload:
        return payload
    reps = (len(payload) + 3) // 4
    key = int.from_bytes(mask * reps, "big") >> (8 * (reps * 4 - len(payload)))
    data = int.from_bytes(payload, "big")
    return (data ^ key).to_bytes(len(payload), "big")


def _ws_client_frame(
    opcode: int,
    payload: bytes,
    mask: Optional[bytes] = None,
    fin: bool = True,
) -> bytes:
    """Encode one client->server frame, MASKED (RFC requires client masking).

    fin=False starts/continues a fragmented message (tests use this to
    exercise WsServer's continuation reassembly; the SDK itself always
    sends whole frames).
    """
    if mask is None:
        mask = os.urandom(4)
    head = bytearray([(0x80 if fin else 0x00) | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        head.append(0x80 | n)
    elif n <= 0xFFFF:
        head.append(0x80 | 126)
        head += struct.pack(">H", n)
    else:
        head.append(0x80 | 127)
        head += struct.pack(">Q", n)
    return bytes(head) + mask + _mask_bytes(mask, payload)


class _WsFrameParser:
    """Incremental RFC 6455 frame parser.

    feed(chunk) returns a list of completed (opcode, payload) MESSAGES:
    fragmented data frames (opcode 0 continuations) are reassembled to one
    entry carrying the initial opcode; control frames (which may legally
    interleave between fragments and are never fragmented themselves) are
    returned as they complete. Handles masked and unmasked input and
    7/16/64-bit lengths. A declared length over `max_frame` raises
    BeamXplorerError - the session is not recoverable at that point.
    """

    def __init__(self, max_frame: int = 32 * 1024 * 1024) -> None:
        self.max_frame = max_frame
        self._buf = b""
        self._frag_opcode: Optional[int] = None
        self._frag_parts: List[bytes] = []

    def feed(self, chunk: bytes) -> List[Tuple[int, bytes]]:
        self._buf += chunk
        out: List[Tuple[int, bytes]] = []
        while True:
            frame = self._next_frame()
            if frame is None:
                return out
            fin, opcode, payload = frame
            if opcode in (_OP_CLOSE, _OP_PING, _OP_PONG):
                out.append((opcode, payload))       # control: never fragmented
                continue
            if opcode == _OP_CONT:
                if self._frag_opcode is None:
                    continue                        # stray continuation: drop
                self._frag_parts.append(payload)
                if fin:
                    out.append((self._frag_opcode, b"".join(self._frag_parts)))
                    self._frag_opcode = None
                    self._frag_parts = []
                continue
            if fin:
                out.append((opcode, payload))
            else:
                self._frag_opcode = opcode
                self._frag_parts = [payload]

    def _next_frame(self) -> Optional[Tuple[bool, int, bytes]]:
        buf = self._buf
        if len(buf) < 2:
            return None
        fin = bool(buf[0] & 0x80)
        opcode = buf[0] & 0x0F
        masked = bool(buf[1] & 0x80)
        length = buf[1] & 0x7F
        pos = 2
        if length == 126:
            if len(buf) < pos + 2:
                return None
            length = struct.unpack(">H", buf[pos:pos + 2])[0]
            pos += 2
        elif length == 127:
            if len(buf) < pos + 8:
                return None
            length = struct.unpack(">Q", buf[pos:pos + 8])[0]
            pos += 8
        if length > self.max_frame:
            raise BeamXplorerError(
                f"websocket frame of {length} bytes exceeds cap {self.max_frame}"
            )
        mask = b""
        if masked:
            if len(buf) < pos + 4:
                return None
            mask = buf[pos:pos + 4]
            pos += 4
        if len(buf) < pos + length:
            return None
        payload = buf[pos:pos + length]
        self._buf = buf[pos + length:]
        if masked:
            payload = _mask_bytes(mask, payload)
        return fin, opcode, payload


# --------------------------------------------------------------------------
# Protocol core (transport-independent)
# --------------------------------------------------------------------------

class BaseTransport:
    """id allocation, futures, callbacks, and message routing.

    Subclasses implement connect(), _send_json(), _reader_loop() and
    _close_socket() - i.e. only the byte framing.
    """

    def __init__(self, timeout: float = 5.0) -> None:
        self.default_timeout = timeout
        self._sock: Optional[socket.socket] = None
        self._reader: Optional[threading.Thread] = None
        self._reader_running = False
        self._next_id = 0
        self._id_lock = threading.Lock()
        self._pending: Dict[int, Future] = {}
        self._progress_callbacks: Dict[int, Callable[[dict], None]] = {}
        self._started_callbacks: Dict[int, Callable[[dict], None]] = {}
        self._event_listeners: List[Callable[[dict], None]] = []
        self._write_lock = threading.Lock()

    # ------------------------------------------------------------ lifecycle

    def _connect_once(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _send_json(self, msg: dict) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _reader_loop(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def _close_socket(self) -> None:
        # Snapshot-and-swap: close() runs from both the caller AND the
        # reader thread (its exit path), so self._sock can go None between
        # a check and a use. The local keeps this race-free.
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def close(self) -> None:
        self._reader_running = False
        # Fail any pending futures so callers don't hang forever.
        with self._id_lock:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(BeamXplorerError("connection closed"))
            self._pending.clear()
            self._progress_callbacks.clear()
            self._started_callbacks.clear()
        self._close_socket()

    def _start_reader(self, name: str) -> None:
        self._reader_running = True
        self._reader = threading.Thread(
            target=self._reader_loop, name=name, daemon=True
        )
        self._reader.start()

    def connect(self) -> None:
        """Connect with ONE retry on a reset during the handshake.

        MATLAB's tcpserver occasionally RSTs the very first connection
        after server (re)creation or connection churn - its accept-side
        callbacks aren't wired yet. One short-backoff retry absorbs that
        without masking real refusals (ConnectionRefused is not retried).
        """
        import time as _time
        try:
            self._connect_once()
            return
        except (ConnectionResetError, ConnectionAbortedError) as first:
            self._close_socket()
            _time.sleep(0.3)
            try:
                self._connect_once()
            except (ConnectionResetError, ConnectionAbortedError) as e:
                self._close_socket()
                raise BeamXplorerError(
                    f"connect failed after retry: {e}"
                ) from first

    # ----------------------------------------------------------- public RPC

    def call(
        self,
        cmd: str,
        args: Optional[dict] = None,
        timeout: Any = _UNSET,
        on_progress: Optional[Callable[[dict], None]] = None,
        on_started: Optional[Callable[[dict], None]] = None,
    ) -> Any:
        """Send a request and block until its TERMINAL response arrives.

        For async server-side commands (slice, expose, focusTo, home,
        queueStart), the server sends an initial `{started, async}`
        response followed by the terminal response. This method awaits
        only the terminal. `on_started` fires (on the reader thread) when
        the initial arrives.
        """
        if self._sock is None:
            raise BeamXplorerError("not connected; call connect() first")
        with self._id_lock:
            self._next_id += 1
            req_id = self._next_id
            fut: Future = Future()
            self._pending[req_id] = fut
            if on_progress is not None:
                self._progress_callbacks[req_id] = on_progress
            if on_started is not None:
                self._started_callbacks[req_id] = on_started
        try:
            self._send_json({"id": req_id, "cmd": cmd, "args": args or {}})
            # _UNSET -> default_timeout; an explicit None means block forever
            # (Future.result(timeout=None)); a number is that many seconds.
            wait = self.default_timeout if timeout is _UNSET else timeout
            return fut.result(timeout=wait)
        except TimeoutError as e:
            raise BxTimeoutError(
                f"timed out after {wait}s waiting for {cmd} (id={req_id})"
            ) from e
        finally:
            with self._id_lock:
                self._pending.pop(req_id, None)
                self._progress_callbacks.pop(req_id, None)
                self._started_callbacks.pop(req_id, None)

    def add_event_listener(self, callback: Callable[[dict], None]) -> None:
        self._event_listeners.append(callback)

    def remove_event_listener(self, callback: Callable[[dict], None]) -> None:
        try:
            self._event_listeners.remove(callback)
        except ValueError:
            pass

    # --------------------------------------------------------------- routing

    def _handle(self, msg: dict) -> None:
        # Unsolicited event
        if "event" in msg:
            for cb in list(self._event_listeners):
                try:
                    cb(msg)
                except Exception:
                    pass
            return

        # Progress for an in-flight call
        if "progress" in msg:
            req_id = msg.get("id")
            cb = self._progress_callbacks.get(req_id)
            if cb is not None:
                try:
                    cb(msg["progress"])
                except Exception:
                    pass
            return

        # Normal response
        req_id = msg.get("id")
        if req_id is None:
            return
        with self._id_lock:
            fut = self._pending.get(req_id)
        if fut is None or fut.done():
            return

        if msg.get("ok") is True:
            result = msg.get("result", {}) or {}
            # Detect the async "initial" response and let the caller
            # know without resolving the future.
            if (
                isinstance(result, dict)
                and result.get("async") is True
                and result.get("started") is True
            ):
                started_cb = self._started_callbacks.get(req_id)
                if started_cb is not None:
                    try:
                        started_cb(result)
                    except Exception:
                        pass
                return
            fut.set_result(result)
            return

        # Error
        code = msg.get("err", "INTERNAL")
        cls = err_for(code)
        fut.set_exception(cls(msg.get("msg", ""), code=code))


# --------------------------------------------------------------------------
# TCP NDJSON (the original transport, behavior unchanged)
# --------------------------------------------------------------------------

class TcpTransport(BaseTransport):
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5760,
        timeout: float = 5.0,
    ) -> None:
        super().__init__(timeout=timeout)
        self.host = host
        self.port = port
        self._recv_buf = b""

    def _connect_once(self) -> None:
        import time as _time
        self._sock = socket.create_connection(
            (self.host, self.port), timeout=self.default_timeout
        )
        # MATLAB's tcpserver needs a tick after accept() to wire up its
        # ConnectionChangedFcn + data callback before it can receive data
        # cleanly. Sending too early triggers a RST. ~50 ms is plenty.
        _time.sleep(0.1)

        # tcpserver also carries over un-flushed output from prior client
        # sessions into the new connection's recv buffer, with arbitrary
        # delay - a simple timeout-drain is unreliable. Instead do a
        # proper sync handshake: send a ping with a sentinel negative id
        # and read until we see its response, discarding everything that
        # comes before. Real session ids (1, 2, ...) only start after.
        sync_id = -1
        sync_req = json.dumps({
            "id": sync_id, "cmd": "ping", "args": {}
        }) + "\n"
        self._sock.sendall(sync_req.encode("utf-8"))
        self._sock.settimeout(self.default_timeout)
        buf = b""
        seen = False
        while not seen:
            try:
                chunk = self._sock.recv(65536)
            except OSError as e:
                self._sock.close()
                self._sock = None
                raise BeamXplorerError(f"sync handshake failed: {e}") from e
            if not chunk:
                self._sock.close()
                self._sock = None
                raise BeamXplorerError("server closed during sync handshake")
            buf += chunk
            while _EOL in buf:
                line, buf = buf.split(_EOL, 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if msg.get("id") == sync_id:
                    seen = True
                    break
        # Anything still in `buf` is post-sync data we want the reader to
        # see normally.
        self._recv_buf = buf
        # The reader is a blocking read loop; we keep the connect timeout
        # off so the reader doesn't spam OSError on idle.
        self._sock.settimeout(None)
        self._start_reader("bx-reader")

    def _send_json(self, msg: dict) -> None:
        sock = self._sock   # snapshot: close() may null the attribute
        if sock is None:
            raise BeamXplorerError("not connected")
        line = (json.dumps(msg) + "\n").encode("utf-8")
        with self._write_lock:
            sock.sendall(line)

    def _reader_loop(self) -> None:
        while self._reader_running and self._sock is not None:
            try:
                chunk = self._sock.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            self._recv_buf += chunk
            while _EOL in self._recv_buf:
                line, self._recv_buf = self._recv_buf.split(_EOL, 1)
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                self._handle(msg)
        # Reader exited; flag everyone waiting.
        self.close()


# Backward-compat alias: existing code (client.py, e2e harness, user
# scripts) imports Transport and gets the TCP behavior unchanged.
Transport = TcpTransport


# --------------------------------------------------------------------------
# WebSocket (RFC 6455 client for WsServer.m)
# --------------------------------------------------------------------------

class WsTransport(BaseTransport):
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5761,
        timeout: float = 5.0,
        origin: Optional[str] = None,
        max_frame: int = 32 * 1024 * 1024,
    ) -> None:
        super().__init__(timeout=timeout)
        self.host = host
        self.port = port
        # Origin is OPTIONAL: WsServer allows a missing Origin header
        # (non-browser client). Pass one mainly to exercise the allowlist.
        self.origin = origin
        self._parser = _WsFrameParser(max_frame=max_frame)

    # ------------------------------------------------------------ handshake

    def _connect_once(self) -> None:
        import time as _time
        self._parser = _WsFrameParser(max_frame=self._parser.max_frame)  # fresh state on (re)connect
        self._sock = socket.create_connection(
            (self.host, self.port), timeout=self.default_timeout
        )
        # Same tcpserver settle as the TCP transport (5761 is a tcpserver too).
        _time.sleep(0.1)

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        lines = [
            "GET / HTTP/1.1",
            f"Host: {self.host}:{self.port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        if self.origin is not None:
            lines.append(f"Origin: {self.origin}")
        request = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
        self._sock.settimeout(self.default_timeout)
        self._sock.sendall(request)

        # Read the full response head. Un-flushed bytes from a prior WS
        # session can precede it (tcpserver output carryover), so locate
        # the FIRST "HTTP/1.1 " in the stream and parse from there.
        buf = b""
        while b"\r\n\r\n" not in buf:
            try:
                chunk = self._sock.recv(65536)
            except OSError as e:
                self._abort_connect()
                raise BeamXplorerError(f"ws handshake failed: {e}") from e
            if not chunk:
                self._abort_connect()
                raise BeamXplorerError("server closed during ws handshake")
            buf += chunk
            if len(buf) > 1024 * 1024:
                self._abort_connect()
                raise BeamXplorerError("ws handshake: no HTTP response found")

        start = buf.find(b"HTTP/1.1 ")
        if start < 0:
            self._abort_connect()
            raise BeamXplorerError("ws handshake: no HTTP status line")
        head_end = buf.index(b"\r\n\r\n", start)
        head = buf[start:head_end].decode("latin-1")
        leftover = buf[head_end + 4:]

        status_line = head.split("\r\n", 1)[0]
        if " 101" not in status_line:
            self._abort_connect()
            if " 403" in status_line:
                raise OriginDeniedError(
                    f"origin denied by server allowlist ({status_line})"
                )
            raise BeamXplorerError(f"ws upgrade refused: {status_line}")

        accept = None
        for header in head.split("\r\n")[1:]:
            name, _, value = header.partition(":")
            if name.strip().lower() == "sec-websocket-accept":
                accept = value.strip()
        if accept != _ws_accept_for(key):
            self._abort_connect()
            raise BeamXplorerError("ws handshake: bad Sec-WebSocket-Accept")

        # Bytes after the headers are already frames (e.g. an estop event
        # can legally arrive before our first request).
        pre_msgs = self._parser.feed(leftover) if leftover else []

        # Same id=-1 sync drain as TCP, inside text frames: discard any
        # stale responses from a prior session until our ping answers.
        sync_id = -1
        self._send_json({"id": sync_id, "cmd": "ping", "args": {}})
        seen = False
        for op, payload in pre_msgs:
            if self._sync_scan(op, payload, sync_id):
                seen = True
        while not seen:
            try:
                chunk = self._sock.recv(65536)
            except OSError as e:
                self._abort_connect()
                raise BeamXplorerError(f"ws sync handshake failed: {e}") from e
            if not chunk:
                self._abort_connect()
                raise BeamXplorerError("server closed during ws sync handshake")
            for op, payload in self._parser.feed(chunk):
                if self._sync_scan(op, payload, sync_id):
                    seen = True

        self._sock.settimeout(None)
        self._start_reader("bx-ws-reader")

    def _abort_connect(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass
        self._sock = None

    def _sync_scan(self, opcode: int, payload: bytes, sync_id: int) -> bool:
        """Process one pre-reader message during the sync drain."""
        if opcode == _OP_PING:
            self._send_frame(_OP_PONG, payload)
            return False
        if opcode != _OP_TEXT:
            return False
        try:
            msg = json.loads(payload.decode("utf-8").strip())
        except (json.JSONDecodeError, UnicodeDecodeError):
            return False
        return msg.get("id") == sync_id

    # -------------------------------------------------------------- framing

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        sock = self._sock   # snapshot: close() may null the attribute
        if sock is None:
            raise BeamXplorerError("not connected")
        frame = _ws_client_frame(opcode, payload)
        with self._write_lock:
            sock.sendall(frame)

    def _send_json(self, msg: dict) -> None:
        self._send_frame(_OP_TEXT, json.dumps(msg).encode("utf-8"))

    def _close_socket(self) -> None:
        # Best-effort close frame first; WsServer acks it but never closes
        # the TCP side itself, so we must.
        try:
            self._send_frame(_OP_CLOSE, b"")
        except (OSError, BeamXplorerError):
            pass
        super()._close_socket()

    def _reader_loop(self) -> None:
        while self._reader_running and self._sock is not None:
            try:
                chunk = self._sock.recv(65536)
            except OSError:
                break
            if not chunk:
                break
            try:
                messages = self._parser.feed(chunk)
            except BeamXplorerError:
                break   # framing broken (oversize) - unrecoverable session
            closing = False
            for opcode, payload in messages:
                if opcode == _OP_TEXT:
                    try:
                        msg = json.loads(payload.decode("utf-8").strip())
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    self._handle(msg)
                elif opcode == _OP_PING:
                    try:
                        self._send_frame(_OP_PONG, payload)
                    except OSError:
                        closing = True
                elif opcode == _OP_CLOSE:
                    closing = True
                # binary + pong: ignored (binary is reserved for future use)
            if closing:
                break
        # Reader exited; flag everyone waiting.
        self.close()
