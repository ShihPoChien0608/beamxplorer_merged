"""Exception hierarchy mirroring the server's error codes.

The server returns errors as `{"id":N,"ok":false,"err":"CODE","msg":"..."}`.
The transport maps each CODE to a typed Python exception so callers can
catch by class instead of string-matching error fields.
"""


class BeamXplorerError(Exception):
    """Base class for all beamxplorer-py errors."""

    code: str = "INTERNAL"

    def __init__(self, message: str = "", code: str = ""):
        super().__init__(message)
        if code:
            self.code = code

    def __str__(self) -> str:
        return f"[{self.code}] {super().__str__()}"


class NotConnectedError(BeamXplorerError):
    code = "NOT_CONNECTED"


class BusyError(BeamXplorerError):
    code = "BUSY"


class BadArgsError(BeamXplorerError):
    code = "BAD_ARGS"


class LicenseDeniedError(BeamXplorerError):
    code = "LICENSE_DENIED"


class InterlockError(BeamXplorerError):
    code = "INTERLOCK"


class NoDesignError(BeamXplorerError):
    code = "NO_DESIGN"


class BxTimeoutError(BeamXplorerError):
    """Server-side TIMEOUT (distinct from Python's built-in TimeoutError)."""

    code = "TIMEOUT"


class UnknownCommandError(BeamXplorerError):
    code = "UNKNOWN_CMD"


class OriginDeniedError(BeamXplorerError):
    code = "ORIGIN_DENIED"


class InternalError(BeamXplorerError):
    code = "INTERNAL"


_ERR_MAP = {
    "NOT_CONNECTED": NotConnectedError,
    "BUSY": BusyError,
    "BAD_ARGS": BadArgsError,
    "LICENSE_DENIED": LicenseDeniedError,
    "INTERLOCK": InterlockError,
    "NO_DESIGN": NoDesignError,
    "TIMEOUT": BxTimeoutError,
    "UNKNOWN_CMD": UnknownCommandError,
    "ORIGIN_DENIED": OriginDeniedError,
    "INTERNAL": InternalError,
}


def err_for(code: str) -> type:
    """Return the exception class for a server error code."""
    return _ERR_MAP.get(code, BeamXplorerError)
