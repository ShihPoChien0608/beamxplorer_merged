"""beamxplorer - Python client for BeamXplorer / LaserLitho external API."""

from .client import BeamXplorer
from .errors import (
    BeamXplorerError,
    NotConnectedError,
    BusyError,
    BadArgsError,
    LicenseDeniedError,
    InterlockError,
    NoDesignError,
    BxTimeoutError,
    UnknownCommandError,
    OriginDeniedError,
    InternalError,
)

__version__ = "0.3.2"

__all__ = [
    "BeamXplorer",
    "BeamXplorerError",
    "NotConnectedError",
    "BusyError",
    "BadArgsError",
    "LicenseDeniedError",
    "InterlockError",
    "NoDesignError",
    "BxTimeoutError",
    "UnknownCommandError",
    "OriginDeniedError",
    "InternalError",
]
