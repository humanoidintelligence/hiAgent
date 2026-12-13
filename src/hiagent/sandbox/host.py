"""Host side of the cell sandbox: start the worker, run cells, answer the cell's robot calls.

The worker is a fresh interpreter (``python -I``: no environment, no user site) that confines
itself before it runs any cell. ``robot.<name>(...)`` calls arrive as ``("call", id, name, args,
kwargs)`` and are answered by the ``dispatch`` callback (a :class:`~hiagent.run.Bridge`'s ``call``);
when the episode ends mid-call the host answers ``("stop", reason)``, which ends the cell.

Watchdogs beyond the worker's own CPU limit: a cell that neither calls the robot nor finishes for
``idle_s`` is interrupted, and so is one running longer than ``total_s``. A worker that does not
return from an interrupt is killed and replaced; its variables are lost and the result says so.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Callable

from hiagent.sandbox import wire

#: Bootstrap for the isolated worker (``python -I`` drops sys.path entries and the environment, so
#: we re-add the path to import hiagent from the HIAGENT_SYS_PATH the host exports).
BOOT = ("import os,sys; sys.path[:0]=[p for p in os.environ.get('HIAGENT_SYS_PATH','')"
        ".split(os.pathsep) if p]; from hiagent.sandbox.worker import main; main(sys.argv[1:])")
GRACE_S = 10.0

Dispatch = Callable[[str, tuple, dict], Any]


@dataclass
class CellResult:
    """The outcome of one cell.

    Attributes:
        output: Captured stdout/stderr text.
        error: The error text if the cell raised, else ``None``.
        stopped: The episode ended during the cell.
        restarted: The worker was replaced; the cell's variables are gone.
        elapsed: Wall-clock seconds.
        calls: One record per robot call the cell made (name, timing, error).
    """

    output: str
    error: str | None
    stopped: bool = False
    restarted: bool = False
    elapsed: float = 0.0
    calls: list[dict] = field(default_factory=list)


class CallFailed(Exception):
    """Raised by ``dispatch`` for a call the cell should see as an error of the given type."""

    def __init__(self, kind: str, text: str) -> None:
        super().__init__(text)
        self.kind = kind
        self.text = text


class Stop(Exception):
    """Raised by ``dispatch`` when the episode is over: the cell is ended."""


class Kernel:
    """Runs cells in a confined worker and answers their robot calls through ``dispatch``."""

    def __init__(self, workspace: Path, dispatch: Dispatch, *, cpu_s: float = 120.0,
                 idle_s: float = 150.0, total_s: float = 1800.0, python: str | None = None,
                 log: Callable[[dict], None] | None = None) -> None:
        self.workspace = Path(workspace).resolve()
        self.dispatch = dispatch
        self.cpu_s = cpu_s
        self.idle_s = idle_s
        self.total_s = total_s
        self.python = python or sys.executable
        self.log = log or (lambda event: None)
        self.proc: subprocess.Popen | None = None
        self.conn: Connection | None = None
        self.sandbox_note = ""
        self.starts = 0

    def start(self) -> None:
        self.close()
        self.workspace.mkdir(parents=True, exist_ok=True)
        ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(self.workspace),
            "LANG": "C.UTF-8",
            "TMPDIR": str(self.workspace),
            # The worker is started with -I (isolated), so it needs the path to import hiagent.
            "HIAGENT_SYS_PATH": os.pathsep.join(p for p in sys.path if p),
        }
        self.proc = subprocess.Popen(
            [self.python, "-I", "-B", "-c", BOOT, str(theirs.fileno()), str(self.workspace),
             str(self.cpu_s)],
            pass_fds=(theirs.fileno(),), env=env, cwd=str(self.workspace),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=open(self.workspace.parent / "worker.err", "ab")  # noqa: SIM115 - handed to Popen
            if self.workspace.parent.is_dir() else subprocess.DEVNULL,
            start_new_session=True)
        theirs.close()
        self.conn = Connection(ours.detach())
        self.starts += 1
        deadline = time.monotonic() + 60.0
        while not self.conn.poll(1.0):
            if self.proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"the cell worker did not start (exit {self.proc.poll()})")
        msg = wire.recv_untrusted(self.conn)
        if msg[0] != "ready":
            raise RuntimeError(f"the cell worker sent {msg[0]!r} instead of 'ready'")
        self.sandbox_note = str(msg[2]) if len(msg) > 2 else ""
        self.log({"kind": "worker_start", "pid": msg[1], "sandbox": self.sandbox_note})

    def close(self) -> None:
        if self.conn is not None:
            try:
                wire.send(self.conn, ("quit",))
            except OSError:
                pass
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.wait(2.0)
            except subprocess.TimeoutExpired:
                self._kill()
        if self.conn is not None:
            self.conn.close()
        self.proc = None
        self.conn = None

    def _kill(self) -> None:
        if self.proc is None:
            return
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            self.proc.wait(5.0)
        except subprocess.TimeoutExpired:
            pass

    def run(self, code: str) -> CellResult:
        restarted = False
        if self.proc is None or self.proc.poll() is not None:
            restarted = self.starts > 0
            self.start()
        t0 = time.monotonic()
        wire.send(self.conn, ("exec", code))
        calls: list[dict] = []
        last = t0
        interrupted_at = None
        why = ""
        stop_reason = None
        while True:
            now = time.monotonic()
            if interrupted_at is None:
                if now - last > self.idle_s:
                    why = f"stopped after {self.idle_s:.0f}s idle. Variables so far are kept."
                elif now - t0 > self.total_s:
                    why = f"stopped after {self.total_s / 60:.0f} min total. Variables so far are kept."
                if why:
                    self.log({"kind": "cell_interrupt", "why": why})
                    os.kill(self.proc.pid, signal.SIGINT)
                    interrupted_at = now
            elif now - interrupted_at > GRACE_S:
                self._kill()
                self.close()
                return CellResult("", f"Interrupted: {why} The worker was restarted: variables lost.",
                                  stopped=stop_reason is not None, restarted=True,
                                  elapsed=now - t0, calls=calls)
            if not self.conn.poll(1.0):
                if self.proc.poll() is not None:
                    return self._died(t0, calls, stop_reason)
                continue
            try:
                msg = wire.recv_untrusted(self.conn)
            except (EOFError, OSError):
                return self._died(t0, calls, stop_reason)
            kind = msg[0] if isinstance(msg, tuple) and msg else None
            if kind == "done":
                _, out, err, stopped, _elapsed = msg
                return CellResult(str(out), None if err is None else str(err),
                                  stopped=bool(stopped) or stop_reason is not None,
                                  restarted=restarted, elapsed=time.monotonic() - t0, calls=calls)
            if kind != "call" or len(msg) != 5:
                continue
            _, call_id, name, args, kwargs = msg
            if stop_reason is not None:
                wire.send(self.conn, ("stop", stop_reason))
                continue
            t_call = time.monotonic()
            record = {"name": str(name), "t": round(t_call - t0, 3)}
            try:
                value = self.dispatch(str(name), tuple(args), dict(kwargs))
                wire.send(self.conn, ("result", call_id, value))
            except Stop as exc:
                stop_reason = str(exc) or "the episode is over"
                record["stop"] = stop_reason
                wire.send(self.conn, ("stop", stop_reason))
            except CallFailed as exc:
                record["error"] = f"{exc.kind}: {exc.text}"[:300]
                wire.send(self.conn, ("error", call_id, exc.kind, exc.text))
            except Exception as exc:  # noqa: BLE001 - a host bug must not crash the episode
                text = f"robot.{name} failed: {type(exc).__name__}: {exc}"
                record["error"] = text[:300]
                wire.send(self.conn, ("error", call_id, "RobotError", text))
            calls.append(record)
            last = time.monotonic()

    def _died(self, t0, calls, stop_reason) -> CellResult:
        code = self.proc.poll() if self.proc is not None else None
        self.close()
        hint = " (out of memory?)" if code in (-9, 137) else ""
        return CellResult("", f"the cell worker stopped unexpectedly (exit {code}){hint}; "
                          "it will be restarted for the next cell: variables are lost.",
                          stopped=stop_reason is not None, restarted=True,
                          elapsed=time.monotonic() - t0, calls=calls)


__all__ = ("CallFailed", "CellResult", "Kernel", "Stop")
