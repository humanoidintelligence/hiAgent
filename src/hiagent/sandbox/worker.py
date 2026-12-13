"""The confined process that runs the model's Python cells.

Started by :class:`hiagent.sandbox.host.Kernel` with one end of a socket pair. It imports what cells
may use, confines itself (:mod:`hiagent.sandbox.confine` + :mod:`hiagent.sandbox.guards`), then
serves ``("exec", code)`` requests:
each cell runs in one persistent namespace (variables survive between cells), its output is
captured, and every ``robot.<name>(...)`` call is forwarded to the host and waits for the answer.

A cell gets ``robot`` (a proxy whose attribute calls RPC to the host), plus ``math`` and, if
available, ``numpy``. Robot calls do not count against the cell's CPU limit. The host may end a
cell mid-call (the episode is over): that raises :class:`EpisodeStopped` inside the cell.
"""
from __future__ import annotations

import ast
import io
import linecache
import os
import resource
import signal
import sys
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

from hiagent.sandbox import wire
from hiagent.sandbox.confine import confine
from hiagent.sandbox.guards import cell_builtins

OUTPUT_CAP = 200_000
MEMORY_CAP = 8 << 30  # address space of the worker


class CellTimeout(BaseException):
    """CPU time for one cell exhausted."""


class EpisodeStopped(BaseException):
    """The host ended the cell because the episode is over."""


class RobotError(RuntimeError):
    """A robot/tool call failed on the host side."""


class _Capture(io.TextIOBase):
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.size = 0
        self.dropped = 0

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        if self.size < OUTPUT_CAP:
            self.parts.append(s[: OUTPUT_CAP - self.size])
            self.dropped += max(0, len(s) - (OUTPUT_CAP - self.size))
        else:
            self.dropped += len(s)
        self.size += len(s)
        return len(s)

    def text(self) -> str:
        out = "".join(self.parts)
        if self.dropped:
            out += f"\n[... {self.dropped} more characters of output dropped]"
        return out


class _Proxy:
    """``robot`` inside a cell: ``robot.foo(a, b=1)`` sends ``("foo", (a,), {"b": 1})`` to the host."""

    def __init__(self, rpc) -> None:
        self.__dict__["_rpc"] = rpc

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        rpc = self.__dict__["_rpc"]
        return lambda *args, **kwargs: rpc(name, args, kwargs)


class Worker:
    def __init__(self, conn: Connection, workspace: Path, cpu_s: float, note: str = "") -> None:
        self.conn = conn
        self.note = note
        self.workspace = workspace
        self.cpu_s = cpu_s
        self.cell_index = 0
        self.call_id = 0
        self.ns: dict = {"__name__": "__cell__", "__builtins__": cell_builtins(workspace)}
        self.ns["robot"] = _Proxy(self._rpc)
        try:
            import numpy
            self.ns["np"] = numpy
        except Exception:  # noqa: BLE001, S110 - numpy is optional; absence is not an error
            pass
        import math
        self.ns["math"] = math
        self.ns["RobotError"] = RobotError

    def _rpc(self, name, args, kwargs):
        # Robot calls do not count against the cell's CPU time; pause the timer around the round trip.
        remaining, _ = signal.setitimer(signal.ITIMER_PROF, 0)
        self.call_id += 1
        call_id = self.call_id
        try:
            wire.send(self.conn, ("call", call_id, name, args, kwargs))
            while True:
                msg = wire.recv_trusted(self.conn)
                kind = msg[0]
                if kind == "stop":
                    raise EpisodeStopped(msg[1])
                if kind not in ("result", "error") or msg[1] != call_id:
                    continue  # an answer to a call interrupted earlier
                if kind == "result":
                    return msg[2]
                _, _, etype, text = msg
                if etype == "ValueError":
                    raise ValueError(text)
                if etype == "TypeError":
                    raise TypeError(text)
                raise RobotError(text)
        finally:
            if remaining > 0:
                signal.setitimer(signal.ITIMER_PROF, remaining)

    def run_cell(self, code: str) -> tuple[str, str | None, bool]:
        """Run one cell; return (output, error text or None, stopped)."""
        self.cell_index += 1
        filename = f"<cell {self.cell_index}>"
        linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
        capture = _Capture()
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = capture
        error = None
        stopped = False

        def on_cpu_limit(signum, frame):
            raise CellTimeout()

        signal.signal(signal.SIGPROF, on_cpu_limit)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.setitimer(signal.ITIMER_PROF, self.cpu_s)
        try:
            tree = ast.parse(code, filename, "exec")
            tail = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                tail = ast.Expression(tree.body.pop().value)
            exec(compile(tree, filename, "exec"), self.ns)  # noqa: S102 - running the cell is the point
            if tail is not None:
                value = eval(compile(tail, filename, "eval"), self.ns)
                if value is not None:
                    print(repr(value))
        except CellTimeout:
            error = (f"CellTimeout: the cell used more than {self.cpu_s:.0f} s of computing time "
                     "and was stopped (robot calls do not count). Variables so far are kept.")
        except EpisodeStopped as exc:
            error = f"EpisodeOver: {exc}"
            stopped = True
        except KeyboardInterrupt:
            error = "Interrupted: the cell was idle too long (sleeping or waiting) and was stopped."
        except SyntaxError as exc:
            error = "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
        except BaseException as exc:  # noqa: BLE001 - everything the cell raises is reported
            error = _cell_traceback(exc, filename)
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            sys.stdout, sys.stderr = old_out, old_err
        return capture.text(), error, stopped

    def serve(self) -> None:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # the host interrupts cells, never the loop
        wire.send(self.conn, ("ready", os.getpid(), self.note))
        while True:
            try:
                msg = wire.recv_trusted(self.conn)
            except (EOFError, OSError):
                return
            if msg[0] == "exec":
                t0 = time.time()
                out, err, stopped = self.run_cell(msg[1])
                wire.send(self.conn, ("done", out, err, stopped, time.time() - t0))
            elif msg[0] == "quit":
                return


def _cell_traceback(exc: BaseException, filename_prefix: str = "<cell") -> str:
    frames = [f for f in traceback.extract_tb(exc.__traceback__)
              if f.filename.startswith("<cell")]
    lines = []
    if frames:
        lines.append("Traceback (cell lines):")
        for f in frames[-6:]:
            src = f"  {f.line.strip()}" if f.line else ""
            lines.append(f"  line {f.lineno}:{src}")
    text = str(exc)
    lines.append(f"{type(exc).__name__}: {text}" if text else type(exc).__name__)
    return "\n".join(lines)


def main(argv: list[str]) -> None:
    fd, workspace = int(argv[0]), Path(argv[1])
    cpu_s = float(argv[2]) if len(argv) > 2 else 120.0
    conn = Connection(fd)
    workspace.mkdir(parents=True, exist_ok=True)
    os.chdir(workspace)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_CAP, MEMORY_CAP))
    except (ValueError, OSError):
        pass
    read_only = sorted({sys.prefix, sys.base_prefix, sys.exec_prefix,
                        "/usr", "/lib", "/lib64", "/etc", "/dev/null", "/dev/urandom"})
    note = confine(workspace, read_only, allow_exec=False)
    Worker(conn, workspace, cpu_s, note).serve()


if __name__ == "__main__":
    main(sys.argv[1:])
