"""High-level BeamXplorer client.

Wraps the NDJSON transport in a typed, IDE-friendly surface. Every method
maps 1:1 to a server RPC command (see ExternalAPI/ApiDispatch.m on the
MATLAB side).

Long-running async commands (slice, expose, focus_to, home, queue_start)
take an optional `timeout=` and `on_progress=` callback. The call returns
only when the server emits the terminal response.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional, Union

from .transport import TcpTransport, WsTransport


class BeamXplorer:
    """Localhost RPC client for a running BeamXplorer instance."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        timeout: float = 5.0,
        transport: str = "tcp",
        origin: Optional[str] = None,
    ) -> None:
        """transport: 'tcp' (NDJSON, default port 5760) or 'ws' (WebSocket,
        default port 5761). An explicit `port` always wins. `origin` is only
        meaningful for 'ws' (exercises the server's Origin allowlist; a
        missing Origin is allowed for non-browser clients)."""
        if transport == "tcp":
            self._t = TcpTransport(
                host=host, port=5760 if port is None else port, timeout=timeout
            )
        elif transport == "ws":
            self._t = WsTransport(
                host=host, port=5761 if port is None else port,
                timeout=timeout, origin=origin,
            )
        else:
            raise ValueError(f"transport must be 'tcp' or 'ws', got {transport!r}")
        self._sub_callbacks: list = []   # event listeners we registered

    # --------------------------------------------------- context manager API

    def __enter__(self) -> "BeamXplorer":
        self._t.connect()
        return self

    def __exit__(self, *exc) -> None:
        self._t.close()

    def connect(self) -> None:
        self._t.connect()

    def close(self) -> None:
        self._t.close()

    # ------------------------------------------------------------- liveness

    def ping(self) -> dict:
        return self._t.call("ping")

    def get_state(self) -> dict:
        return self._t.call("getState")

    # --------------------------------------------------------------- motion

    def get_position(self) -> dict:
        return self._t.call("getPos")

    def goto(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
    ) -> dict:
        args: dict = {}
        if x is not None:
            args["x"] = float(x)
        if y is not None:
            args["y"] = float(y)
        if z is not None:
            args["z"] = float(z)
        return self._t.call("goto", args)

    def jog(self, axis: str, delta: float) -> dict:
        return self._t.call("jog", {"axis": axis, "delta": float(delta)})

    def stop_stage(self) -> dict:
        return self._t.call("stopStage")

    def home(self, timeout: float = 60.0,
             on_progress: Optional[Callable[[dict], None]] = None) -> dict:
        return self._t.call("home", timeout=timeout, on_progress=on_progress)

    # ----------------------------------------------------- hardware control

    def hw_connect(self) -> dict:
        return self._t.call("connect")

    def hw_disconnect(self) -> dict:
        return self._t.call("disconnect")

    def set_led(self, power: float) -> dict:
        return self._t.call("setLED", {"power": float(power)})

    def set_exposure(self, us: float) -> dict:
        """Set camera exposure in MICROSECONDS (1..30000; 30 ms max).

        v0.2.0 rename: the old `ms` name was wrong - the value was always
        microseconds (ASI driver control). Same number, same behavior;
        only the name is honest now.
        """
        return self._t.call("setExposure", {"us": float(us)})

    def select_wavelength(self, nm: Union[str, int]) -> dict:
        """Switch the exposure LED (405/365). Since v0.2.0 this performs the
        FULL GUI-equivalent switch (calibration-profile swap included) via
        the Settings window - which must exist, like set_magnification."""
        return self._t.call("selectWavelength", {"nm": nm})

    # -------------------------------------------------------------- design

    def load_design(
        self,
        path: str,
        exposure_layer: Optional[int] = None,
        writefield_layer: Optional[int] = None,
    ) -> dict:
        args: dict = {"path": str(path)}
        if exposure_layer is not None:
            args["exposureLayer"] = int(exposure_layer)
        if writefield_layer is not None:
            args["writefieldLayer"] = int(writefield_layer)
        return self._t.call("loadDesign", args)

    def slice(
        self,
        timeout: float = 120.0,
        on_progress: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        return self._t.call("slice", timeout=timeout, on_progress=on_progress)

    def align(self, mode: str = "manual") -> dict:
        return self._t.call("align", {"mode": mode})

    def focus_to(
        self,
        target: Union[str, float],
        timeout: float = 60.0,
        on_progress: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        return self._t.call(
            "focusTo", {"target": target},
            timeout=timeout, on_progress=on_progress,
        )

    # ---------------------------------------------------------- job queue

    def queue_add(
        self,
        x: float,
        y: float,
        dose: float,
        focus: float,
        enabled: bool = True,
    ) -> dict:
        return self._t.call("queueAdd", {
            "x": float(x), "y": float(y),
            "dose": float(dose), "focus": float(focus),
            "enabled": bool(enabled),
        })

    def queue_load(self, path: str) -> dict:
        return self._t.call("queueLoad", {"path": str(path)})

    def queue_save(self, path: str) -> dict:
        return self._t.call("queueSave", {"path": str(path)})

    def queue_start(
        self,
        timeout: Optional[float] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        return self._t.call("queueStart", timeout=timeout, on_progress=on_progress)

    def queue_stop(self) -> dict:
        return self._t.call("queueStop")

    def queue_list(self) -> dict:
        """Read the queue table: {open, rows, enabledCount,
        jobs:[{x,y,dose,focus,enabled}]} (x/y microns). Does not open the
        queue window - closed window reports {open:false, rows:0}."""
        return self._t.call("queueList")

    def queue_clear(self) -> dict:
        """Delete every queued job (queue window must be open)."""
        return self._t.call("queueClear")

    def queue_remove(self, index: int) -> dict:
        """Delete one job row (1-based, as shown in the queue window)."""
        return self._t.call("queueRemove", {"index": int(index)})

    def queue_set_enabled(self, index: int, enabled: bool) -> dict:
        """Enable/disable one job row without deleting it."""
        return self._t.call("queueSetEnabled", {
            "index": int(index), "enabled": bool(enabled),
        })

    def get_resume_state(self) -> dict:
        """Exposure/queue resume position: {pausedWF, staleProgress,
        pausedQueueRow} - 0 means none. Read-only; the resume SETTERS stay
        in the app UI (right-click Expose/Start)."""
        return self._t.call("getResumeState")

    # ------------------------------------------------------------- expose

    def expose(
        self,
        timeout: Optional[float] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        return self._t.call("expose", timeout=timeout, on_progress=on_progress)

    # ------------------------------------------------------------- imaging

    def grab_frame(self, format: str = "png", downsample: int = 2) -> dict:
        """downsample>1 is an area-average (not a stride pick); `raw` format
        is single-channel only - use png for color frames.

        The result also carries alignment metadata (server >= 2607):
        downsample (echo), umPerPx (native full-res um/px; effective scale
        for this frame = umPerPx * downsample), mag, wavelength, and
        stage {x, y, z} read right after the grab (NaN when the stage is
        not connected)."""
        return self._t.call("grabFrame", {
            "format": format, "downsample": int(downsample),
        })

    def set_gain(self, gain: float) -> dict:
        """Camera gain, driver units 0..500 (662MM offset applied app-side).
        A camera re-init resets gain - re-apply after start_live()."""
        return self._t.call("setGain", {"gain": float(gain)})

    def capture_image(self, file: Optional[str] = None) -> dict:
        """Save a processed capture (crop/upscale/sharpen - the Capture
        button pipeline) to `file` or the app's Captures folder. The write
        is synchronous: the returned path exists."""
        args: dict = {}
        if file is not None:
            args["file"] = str(file)
        return self._t.call("captureImage", args)

    def start_live(self) -> dict:
        """Start the live camera view (idempotent - never toggles it off)."""
        return self._t.call("startLive")

    def auto_exposure(self, brightness: Optional[float] = None) -> dict:
        """Arm the auto-brightness ramp (target 1..100; None = keep current).
        Fire-and-forget: convergence happens in the live-view timer, so the
        live view must be running for it to act."""
        args: dict = {}
        if brightness is not None:
            args["brightness"] = float(brightness)
        return self._t.call("autoExposure", args)

    def stop_live(self) -> dict:
        """Stop the live camera view (idempotent - never re-inits)."""
        return self._t.call("stopLive")

    # --------------------------------------------------------------- focus

    def get_focus_offset(self) -> dict:
        """Measured distance-to-focus in microns (grabs+scores one frame;
        needs the live view running and focus calibration present).
        {offsetUm, valid} - offsetUm is null when valid is false."""
        return self._t.call("getFocusOffset")

    # ------------------------------------------------------------- settings

    def get_settings(self) -> dict:
        return self._t.call("getSettings")

    def set_setting(self, key: str, value: Any) -> dict:
        return self._t.call("setSetting", {"key": key, "value": value})

    def get_setting(self, path: str) -> dict:
        """Read one settings.json value by dotted path (e.g. 'calibration.gamma')."""
        return self._t.call("getSetting", {"path": str(path)})

    def set_setting_path(self, path: str, value: Any) -> dict:
        """Set a nested settings.json value by dotted path (externalInterface.* refused)."""
        return self._t.call("setSettingPath", {"path": str(path), "value": value})

    # ----------------------------------------------------------- discovery

    def list_commands(self) -> dict:
        return self._t.call("listCommands")

    def get_capabilities(self) -> dict:
        return self._t.call("getCapabilities")

    def cancel(self) -> dict:
        """Abort whatever async op is running (exposure / queue run)."""
        return self._t.call("cancel")

    def abort_expose(self) -> dict:
        return self._t.call("abortExpose")

    # ------------------------------------------------- motion (blocking forms)

    def goto_wait(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        timeout: float = 120.0,
        on_progress: Optional[Callable[[dict], None]] = None,
    ) -> dict:
        """Absolute move that blocks until motion completes."""
        args: dict = {}
        if x is not None:
            args["x"] = float(x)
        if y is not None:
            args["y"] = float(y)
        if z is not None:
            args["z"] = float(z)
        return self._t.call("gotoWait", args, timeout=timeout, on_progress=on_progress)

    def wait_for_stop(self, timeout_ms: int = 30000, timeout: float = 60.0) -> dict:
        return self._t.call(
            "waitForStop", {"timeoutMs": int(timeout_ms)}, timeout=timeout
        )

    def stepper_speed(self, modifier: int) -> dict:
        """Stage speed modifier 1..4 (UI default 3). Applies to later API
        moves; any internal blocking move (goto_wait, exposure, focus)
        forces 3 back - re-apply after those if it matters."""
        return self._t.call("stepperSpeed", {"modifier": int(modifier)})

    # --------------------------------------------------------- exposure / dose

    def set_dose(self, dose: float) -> dict:
        return self._t.call("setDose", {"dose": float(dose)})

    def get_expose_parameters(self, dose: Optional[float] = None) -> dict:
        """Preview dose -> power/duration/packets without mutating state."""
        args = {} if dose is None else {"dose": float(dose)}
        return self._t.call("getExposeParameters", args)

    def set_expose_override(self, power: float, duration_ms: float) -> dict:
        return self._t.call(
            "setExposeOverride", {"power": float(power), "durationMs": float(duration_ms)}
        )

    # ----------------------------------------------- design introspection

    def get_design_info(self) -> dict:
        return self._t.call("getDesignInfo")

    def get_design_preview(self, max_px: Optional[int] = None) -> dict:
        """Preview bitmap of a RASTER (BMP/greyscale) design as base64 PNG
        ({available:false, reason} for vector designs - use the bbox).
        max_px clamps the longest side (default 1024, range 16..4096)."""
        args: dict = {}
        if max_px is not None:
            args["maxPx"] = int(max_px)
        return self._t.call("getDesignPreview", args)

    def get_slice_stats(self, include_geometry: bool = False) -> dict:
        return self._t.call("getSliceStats", {"includeGeometry": bool(include_geometry)})

    def translate_design(self, dx: float, dy: float) -> dict:
        return self._t.call("translateDesign", {"dx": float(dx), "dy": float(dy)})

    def rotate_design(
        self, deg: float, cx: Optional[float] = None, cy: Optional[float] = None
    ) -> dict:
        args: dict = {"deg": float(deg)}
        if cx is not None:
            args["cx"] = float(cx)
        if cy is not None:
            args["cy"] = float(cy)
        return self._t.call("rotateDesign", args)

    def scale_design(
        self, factor: float, cx: Optional[float] = None, cy: Optional[float] = None
    ) -> dict:
        args: dict = {"factor": float(factor)}
        if cx is not None:
            args["cx"] = float(cx)
        if cy is not None:
            args["cy"] = float(cy)
        return self._t.call("scaleDesign", args)

    def set_design_layers(
        self,
        exposure_layer: Optional[int] = None,
        writefield_layer: Optional[int] = None,
    ) -> dict:
        args: dict = {}
        if exposure_layer is not None:
            args["exposureLayer"] = int(exposure_layer)
        if writefield_layer is not None:
            args["writefieldLayer"] = writefield_layer
        return self._t.call("setDesignLayers", args)

    # ---------------------------------------------------------- queue array

    def queue_add_array(
        self,
        dose: tuple,
        focus: tuple,
        x_spacing: float,
        y_spacing: float,
        add_labels: bool = True,
    ) -> dict:
        """Append a 2D dose x focus matrix. `dose`/`focus` are (start, step, stop)."""
        ds, dstep, dstop = dose
        fs, fstep, fstop = focus
        return self._t.call("queueAddArray", {
            "doseStart": float(ds), "doseStep": float(dstep), "doseStop": float(dstop),
            "focusStart": float(fs), "focusStep": float(fstep), "focusStop": float(fstop),
            "xSpacing": float(x_spacing), "ySpacing": float(y_spacing),
            "addLabels": bool(add_labels),
        })

    # --------------------------------------------------- magnification / cal

    def set_magnification(self, mag: Union[str, float]) -> dict:
        """Switch the active objective (2.5/5/10/20/50). Re-keys calibration."""
        return self._t.call("setMagnification", {"mag": mag})

    def get_placement_info(self) -> dict:
        """Read-only micron offset chain the exposure path adds to design
        coordinates: stageTarget = designPos + xyWarp + galvoOffset
        + alignOffset + waferDatum. Result keys: xyWarp, galvoOffset,
        alignOffset, waferDatum, total (each [x, y] in microns; NaN pair
        when the app cannot read a field)."""
        return self._t.call("getPlacementInfo")

    def get_mag_settings(
        self, mag: Optional[Union[str, float]] = None,
        wavelength: Optional[Union[str, int]] = None,
    ) -> dict:
        args: dict = {}
        if mag is not None:
            args["mag"] = mag
        if wavelength is not None:
            args["wavelength"] = wavelength
        return self._t.call("getMagSettings", args)

    def set_mag_settings(
        self, fields: dict,
        mag: Optional[Union[str, float]] = None,
        wavelength: Optional[Union[str, int]] = None,
    ) -> dict:
        args: dict = {"fields": dict(fields)}
        if mag is not None:
            args["mag"] = mag
        if wavelength is not None:
            args["wavelength"] = wavelength
        return self._t.call("setMagSettings", args)

    # ----------------------------------------------------------- telemetry

    def subscribe(
        self,
        topics: Iterable[str],
        callback: Callable[[dict], None],
    ) -> dict:
        """Subscribe to telemetry topics and register an event callback.

        Topics: any of "state", "estop", "log", "error". The callback receives
        the full event dict (e.g. `{"event":"state","pos":...,"fps":29.8}`)
        and is invoked on the transport reader thread, so do minimal work
        and avoid touching shared state without locks.
        """
        self._t.add_event_listener(callback)
        self._sub_callbacks.append(callback)
        return self._t.call("subscribe", {"topics": list(topics)})

    def unsubscribe(self, topics: Optional[Iterable[str]] = None) -> dict:
        result = self._t.call(
            "unsubscribe", {"topics": list(topics) if topics else []}
        )
        if not topics:
            # Full unsubscribe: remove the event listeners we registered so
            # they neither leak nor keep firing on the reader thread.
            for cb in self._sub_callbacks:
                self._t.remove_event_listener(cb)
            self._sub_callbacks.clear()
        return result

    def acknowledge_estop(self) -> dict:
        """Clear the soft safeMode flag. Requires confirm and (server-side) a
        closed door; the hardware interlock still gates the laser."""
        return self._t.call("acknowledgeEstop", {"confirm": True})

    # --------------------------------------------------------------- system

    def get_license(self) -> dict:
        """License tier only ({tier, code, name, allowExpose?}) - never
        blob contents or machine binding."""
        return self._t.call("getLicense")

    def get_wafer_info(self) -> dict:
        """Wafer datum / round-wafer frame / last edge-detection summary."""
        return self._t.call("getWaferInfo")

    def save_data(self) -> dict:
        """Checkpoint app state to private/data_temp.mat (the mid-session
        checkpoint; data.mat itself is only written at shutdown)."""
        return self._t.call("saveData")

    def screenshot(self, file: Optional[str] = None) -> dict:
        """Full-window app PNG with a faithful GL preview; returns the
        written path (no base64 - read the file, the client is local)."""
        args: dict = {}
        if file is not None:
            args["file"] = str(file)
        return self._t.call("screenshot", args)
