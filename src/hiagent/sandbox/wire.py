"""Messages between the host and the confined cell worker over a socket pair.

Both ends exchange pickles. The host reads worker messages only through :class:`HostUnpickler`,
which admits plain data (and numpy arrays when numpy is present) but refuses arbitrary classes, so
a cell cannot smuggle code into the host through the RPC channel. Values a bridge returns are
produced in the *host* and sent to the worker with :func:`send`; the worker trusts the host.
"""
from __future__ import annotations

import io
import pickle
from multiprocessing.connection import Connection
from typing import Any

#: Classes the host will unpickle from the worker: plain containers and numpy, nothing callable.
_ALLOWED = {
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "complex"), ("builtins", "slice"),
    ("builtins", "range"), ("builtins", "bytearray"), ("collections", "OrderedDict"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
}


class HostUnpickler(pickle.Unpickler):
    """Unpickler the host uses for worker messages: only safe data types."""

    def find_class(self, module: str, name: str):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        if module == "numpy.dtypes" and name.endswith("DType"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"the cell worker may not send {module}.{name}")


def send(conn: Connection, message: Any) -> None:
    conn.send_bytes(pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL))


def recv_trusted(conn: Connection) -> Any:
    """Worker side: a message from the host (trusted)."""
    return pickle.loads(conn.recv_bytes())


def recv_untrusted(conn: Connection) -> Any:
    """Host side: a message from the worker (restricted to safe data types)."""
    return HostUnpickler(io.BytesIO(conn.recv_bytes())).load()


__all__ = ("HostUnpickler", "recv_trusted", "recv_untrusted", "send")
