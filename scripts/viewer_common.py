"""Pieces shared by the dock panels of the napari viewer: colorbars, tube geometry and the killable solver process.

colorbar_of finds the colorbar overlay of a layer. tube_mesh builds the tube surfaces of vessels. SolverRun runs one
job of scripts.solver_worker in a separate process (never a thread: a solver may never finish and a crash must not
take the viewer down), polls it from a Qt timer and cleans up after it; spawn and terminate tie that process (and what
it starts) to the viewer process. Both panels that solve (blood flow and oxygen) use it.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import weakref
from collections.abc import Callable
from ctypes import wintypes
from pathlib import Path

import napari
import numpy as np
from napari.components.overlays import ColorBarOverlay
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QWidget

WORKSPACE = Path(__file__).resolve().parents[1]
SIDES = 8
VERTICES_PER_TUBE = 2 * SIDES


def colorbar_of(layer: napari.layers.Layer) -> ColorBarOverlay:
    """Return the colorbar overlay of a layer (a Points layer has a face colorbar, the others one colorbar).

    Args:
        layer: Any napari layer that can show a colorbar (not Labels).

    Returns:
        Its colorbar overlay.
    """
    return layer.face_colorbar if hasattr(layer, "face_colorbar") else layer.colorbar


def tube_mesh(
    start: np.ndarray, end: np.ndarray, start_radius: np.ndarray, end_radius: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build one open tube (a prism or cone frustum with SIDES sides) per segment.

    Tube i owns vertices [i * VERTICES_PER_TUBE, (i + 1) * VERTICES_PER_TUBE) (the ring around its
    start, then the ring around its end) and triangles [2 * SIDES * i, 2 * SIDES * (i + 1)).

    Args:
        start: (N, 3) segment start points.
        end: (N, 3) segment end points.
        start_radius: (N,) tube radius around the start point.
        end_radius: (N,) tube radius around the end point.

    Returns:
        (N * VERTICES_PER_TUBE, 3) vertices and (2 * SIDES * N, 3) triangle vertex indices.
    """
    axis = end - start
    length = np.linalg.norm(axis, axis=1, keepdims=True)
    axis = np.where(length > 0, axis / np.where(length > 0, length, 1.0), [1.0, 0.0, 0.0])
    helper = np.where(np.abs(axis[:, :1]) > 0.9, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    v = np.cross(axis, u)
    angle = np.linspace(0.0, 2.0 * np.pi, SIDES, endpoint=False)[None, :, None]
    ring = np.cos(angle) * u[:, None, :] + np.sin(angle) * v[:, None, :]
    vertices = np.concatenate(
        [
            start[:, None, :] + start_radius[:, None, None] * ring,
            end[:, None, :] + end_radius[:, None, None] * ring,
        ],
        axis=1,
    ).reshape(-1, 3)
    side = np.arange(SIDES)
    following = (side + 1) % SIDES
    local = np.concatenate(
        [
            np.stack([side, following, SIDES + side], axis=1),
            np.stack([following, SIDES + following, SIDES + side], axis=1),
        ]
    )
    offsets = VERTICES_PER_TUBE * np.arange(len(start))
    return vertices, (local[None] + offsets[:, None, None]).reshape(-1, 3)


if sys.platform == "win32":
    # A job object with kill-on-close: every process in it dies when the last handle to it closes, which Windows
    # does for a viewer process that is killed without any cleanup. Descendants of a member join the job.
    _JOB_KILL_ON_CLOSE, _JOB_EXTENDED_LIMITS, _CREATE_SUSPENDED = 0x2000, 9, 0x4
    _OPEN_PROCESS_RIGHTS = 0x0100 | 0x0001 | 0x0800  # set quota, terminate, suspend and resume
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.restype = ctypes.c_int32  # NTSTATUS: negative means failure

    class _BasicLimits(ctypes.Structure):
        """JOBOBJECT_BASIC_LIMIT_INFORMATION."""

        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        """JOBOBJECT_EXTENDED_LIMIT_INFORMATION."""

        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]


def spawn(command: list[str], **popen_arguments) -> tuple[subprocess.Popen, int | None]:
    """Start a process that dies with this one, even if this one is killed (on Windows; elsewhere only on kill).

    The process is created suspended, put into a new job object with kill-on-close and then resumed, so that it
    and everything it starts belong to the job from its first instruction.

    Args:
        command: Program and arguments.
        **popen_arguments: Further subprocess.Popen arguments (no creationflags).

    Returns:
        The process and its job handle (None if not on Windows).
    """
    if sys.platform != "win32":
        return subprocess.Popen(command, **popen_arguments), None
    job = _kernel32.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _JOB_KILL_ON_CLOSE
        if not _kernel32.SetInformationJobObject(
            job, _JOB_EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        process = subprocess.Popen(
            command, creationflags=subprocess.CREATE_NO_WINDOW | _CREATE_SUSPENDED, **popen_arguments
        )
        handle = _kernel32.OpenProcess(_OPEN_PROCESS_RIGHTS, False, process.pid)
        try:
            if not handle or not _kernel32.AssignProcessToJobObject(job, handle):
                raise ctypes.WinError(ctypes.get_last_error())
            status = _ntdll.NtResumeProcess(handle)
            if status < 0:
                raise OSError(f"NtResumeProcess failed with NTSTATUS 0x{status & 0xFFFFFFFF:08X}: the child cannot run")
        except OSError:
            process.kill()
            process.wait()
            raise
        finally:
            if handle:
                _kernel32.CloseHandle(handle)
    except OSError:
        _kernel32.CloseHandle(job)
        raise
    return process, job


def terminate(process: subprocess.Popen, job: int | None) -> None:
    """Kill a process started by spawn together with everything it started, and wait until it is gone.

    Args:
        process: The process.
        job: Its job handle from spawn (closed here).

    Returns:
        None.
    """
    if job is not None:
        _kernel32.TerminateJobObject(job, 1)
        _kernel32.CloseHandle(job)
    process.kill()
    process.wait()


_pending: list[Path] = []  # temp folders of ended runs that a dying process may still hold


def sweep(timeout: float = 0.0) -> None:
    """Delete the temp folders of ended runs, retrying for up to timeout seconds while a dying process holds one.

    Args:
        timeout: Seconds to keep retrying.

    Returns:
        None.
    """
    deadline = time.monotonic() + timeout
    while True:
        for folder in list(_pending):
            shutil.rmtree(folder, ignore_errors=True)
            if not folder.exists():
                _pending.remove(folder)
        if not _pending or time.monotonic() >= deadline:
            return
        time.sleep(0.05)


_runs: weakref.WeakSet = weakref.WeakSet()  # the SolverRuns that exist (weak, so a closed panel can be freed)


def release_all() -> None:
    """Kill the process of every SolverRun and delete their temp folders, waiting a few seconds (interpreter exit).

    Returns:
        None.
    """
    for run in list(_runs):
        run.kill()
    sweep(5.0)


atexit.register(release_all)


class SolverRun:
    """One killable solver process at a time, fed and read through files in a fresh temp folder.

    The solve itself never runs on the GUI thread: start returns at once and a timer polls the process. The GUI
    thread does wait for a killed process to die (milliseconds) and takes over a finished result by unpickling it
    (and the caller then builds its display), which for a result of several hundred thousand grid points blocks it
    for up to about a second. The process and its descendants are killed and the temp folder (which also holds the
    solver's own temporary files) is deleted after the run ended in any way (result, error, death, stop, owner
    destroyed, interpreter exit); a killed process may still hold a file for a moment, so the deletion is retried
    by a timer. A viewer process that is killed hard takes the solver with it (see spawn), but its temp folder
    stays.
    """

    def __init__(
        self, owner: QWidget, tick: Callable[[int], None], done: Callable[[object, str, str], None]
    ) -> None:
        """Create an idle runner whose timers and cleanup belong to a widget.

        Args:
            owner: Widget that parents the timers; when it is destroyed a running process is killed.
            tick: Called every 100 ms while the process runs, with the elapsed whole seconds.
            done: Called once when the run ended by itself, with (outcome, error text, error tooltip): the
                worker's result and "" on success, else None, a one-line message and a tooltip (the exception
                type name and the last lines of the solver log, or "").

        Returns:
            None.
        """
        self.tick, self.done = tick, done
        self.process: subprocess.Popen | None = None
        self.job: int | None = None
        self.folder = Path()
        self.started = 0.0
        self.timer = QTimer(owner)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.poll)
        self.cleaner = QTimer(owner)
        self.cleaner.setInterval(100)
        self.cleaner.timeout.connect(self.clean)
        weak = weakref.WeakMethod(self.release)  # a strong reference in the connection would keep the panel alive
        owner.destroyed.connect(lambda *_: weak() and weak()())  # the viewer window closed during a run
        _runs.add(self)  # the interpreter may exit without destroying the widget

    def start(self, kind: str, arguments: tuple) -> bool:
        """Start a worker process on a job; the caller guarantees that none is running.

        If the job cannot be written or the process cannot be started, the folder is deleted and done is called
        with a one-line error at once.

        Args:
            kind: Job kind understood by scripts.solver_worker, "netflow", "oxygen" or "whole_tree".
            arguments: Picklable arguments of that kind.

        Returns:
            True if the process runs, False if it could not be started.
        """
        sweep()
        self.folder = Path(tempfile.mkdtemp(prefix=f"{kind}_"))
        try:
            (self.folder / "tmp").mkdir()  # the worker's temp folder: what a solver leaves in it is deleted too
            with open(self.folder / "job.pkl", "wb") as file:
                pickle.dump((kind, arguments), file)
            environment = {**os.environ, "TEMP": str(self.folder / "tmp"), "TMP": str(self.folder / "tmp")}
            with open(self.folder / "stderr.txt", "wb") as error_file:
                self.process, self.job = spawn(
                    [
                        sys.executable,
                        "-m",
                        "scripts.solver_worker",
                        str(self.folder / "job.pkl"),
                        str(self.folder / "result.pkl"),
                    ],
                    cwd=WORKSPACE,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=error_file,
                )
        except Exception as error:  # noqa: BLE001 - whatever fails here must become a message, not a traceback dialog
            _pending.append(self.folder)
            sweep()
            self.cleaner.start()
            self.done(None, f"Run failed: the solver could not be started: {error}", type(error).__name__)
            return False
        self.started = time.monotonic()
        self.timer.start()
        return True

    def poll(self) -> None:
        """Report the elapsed time of the running process, or take over its result, error or death.

        Returns:
            None.
        """
        code = self.process.poll()
        if code is None:
            self.tick(int(time.monotonic() - self.started))
            return
        result_file = self.folder / "result.pkl"
        outcome, error, tooltip = None, "", ""
        if result_file.exists():
            try:
                with open(result_file, "rb") as file:
                    succeeded, payload = pickle.load(file)  # written by the worker into this run's own temp folder
            except Exception as problem:  # noqa: BLE001 - an unreadable result must end the run, not raise forever
                error, tooltip = f"Run failed: the result could not be read: {problem}", type(problem).__name__
            else:
                if succeeded:
                    outcome = payload
                else:
                    error, tooltip = f"Run failed: {payload[1]}", payload[0]
        else:
            lines = (self.folder / "stderr.txt").read_text(errors="replace").strip().splitlines()
            error = f"Run failed: solver process exited with code {code}" + (f": {lines[-1]}" if lines else "")
        self.stop()
        self.done(outcome, error, tooltip)

    def stop(self) -> None:
        """Kill the process if it still exists, delete its folder (soon, if still held) and stop the timer.

        This is the caller's cancel and also ends every run; it waits only for the process to die, which takes
        milliseconds.

        Returns:
            None.
        """
        self.kill()
        self.timer.stop()
        if _pending:
            self.cleaner.start()

    def clean(self) -> None:
        """Try again to delete the folders of killed runs, and stop trying once none is left.

        Returns:
            None.
        """
        sweep()
        if not _pending:
            self.cleaner.stop()

    def kill(self) -> None:
        """Kill the process (and its descendants), wait for it and delete its temp folder if it is not held.

        It touches no widget, so it may also run while the owner is being destroyed or at interpreter exit.
        No-op without a run.

        Returns:
            None.
        """
        process, job, self.process, self.job = self.process, self.job, None, None
        if process is not None:
            terminate(process, job)
            _pending.append(self.folder)
            sweep()

    def release(self) -> None:
        """Kill the process and delete its folder, waiting a few seconds for a dying process (owner or interpreter
        exit).

        Returns:
            None.
        """
        self.kill()
        sweep(5.0)
