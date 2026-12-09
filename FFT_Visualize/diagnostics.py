"""Crash safety, logging, and error reporting for the analyzer.

Why this module exists: **an exception escaping a Qt slot terminates the
process.** PyQt's default excepthook calls `qFatal()`, which aborts — measured
on this install as exit `0xC0000409` with no traceback, no dialog, and nothing
written anywhere. A single bad frame in `update_frame()` (which runs ~30x a
second across fourteen plots) would take the whole application down mid-capture
with no indication of why.

Three layers, each covering what the one before it cannot:

1. `install_excepthook()` — a process-wide net. Anything that escapes any slot
   is logged and shown instead of aborting.
2. `@guard` — for individual slots, so a handler that fails leaves the rest of
   the UI usable and reports itself in place.
3. `RateLimitedErrors` — for the render loop, where a fault repeats every frame
   and 30 dialogs a second would be worse than the fault.

Everything is also written to a log file, so a problem that happened an hour
ago is still diagnosable.
"""
from __future__ import annotations

import functools
import inspect
import logging
import logging.handlers
import os
import sys
import tempfile
import time
import traceback

LOG_NAME = "fft_analyzer.log"

_log = logging.getLogger("fft")
_log_path = None


def log_path():
    return _log_path


def setup_logging(directory=None, level=logging.INFO):
    """Log to a file next to the tools, falling back to the temp directory.

    The fallback matters: the install may sit somewhere unwritable (Program
    Files, a read-only share), and losing logging entirely is a poor trade for
    tidiness.
    """
    global _log_path
    if _log.handlers:
        return _log_path

    directory = directory or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for candidate in (directory, tempfile.gettempdir()):
        try:
            path = os.path.join(candidate, LOG_NAME)
            # Rotating, not plain: a fault that repeats writes a traceback per
            # report, and an uncapped log grows until the disk does complain.
            # 1 MB x 3 keeps enough history to diagnose yesterday's problem.
            handler = logging.handlers.RotatingFileHandler(
                path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
            break
        except OSError:
            continue
    else:
        handler = logging.StreamHandler(sys.stderr)
        path = None

    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)-7s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    _log.addHandler(handler)
    _log.setLevel(level)
    _log.propagate = False
    _log_path = path
    _log.info("=" * 60)
    _log.info("session start | python %s | %s", sys.version.split()[0], sys.platform)
    return path


def log_exception(context, exc_info=None):
    _log.error("%s\n%s", context,
               "".join(traceback.format_exception(*(exc_info or sys.exc_info()))).rstrip())


def log_info(msg, *args):
    _log.info(msg, *args)


# --------------------------------------------------------------- excepthook --
def dialogs_suppressed():
    """True when nobody is there to dismiss a modal.

    A blocking dialog is the right response for a person at the screen and the
    wrong one for a script: `--report` bench automation, or a headless run,
    would hang forever on a message box. Those cases log instead.
    """
    return bool(os.environ.get("FFT_NO_ERROR_DIALOG")
                or os.environ.get("QT_QPA_PLATFORM") == "offscreen")


def install_excepthook(parent_getter=None, show_dialogs=True):
    """Replace the default hook so an escaped exception is reported, not fatal.

    `parent_getter` returns the window a dialog should attach to, looked up
    lazily because the hook is installed before any window exists.
    `show_dialogs=False` (or a suppressing environment) keeps it log-only.
    """
    from PyQt6 import QtWidgets

    shown = {"count": 0}
    quiet = not show_dialogs or dialogs_suppressed()

    def hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return

        text = "".join(traceback.format_exception(exc_type, exc, tb)).rstrip()
        _log.error("unhandled exception\n%s", text)

        # Cap the dialogs. A fault in a repeating callback can raise many times
        # before anyone clicks anything, and burying the screen in modals makes
        # the app harder to recover from than the fault itself.
        shown["count"] += 1
        if quiet or shown["count"] > 3:
            return

        try:
            parent = parent_getter() if parent_getter else None
            box = QtWidgets.QMessageBox(parent)
            box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
            box.setWindowTitle("Unexpected error")
            box.setText(f"{exc_type.__name__}: {exc}")
            info = "The application is still running. "
            if _log_path:
                info += f"Details were written to:\n{_log_path}"
            if shown["count"] == 3:
                info += "\n\nFurther errors will be logged but not shown."
            box.setInformativeText(info)
            box.setDetailedText(text)
            box.exec()
        except Exception:
            # The reporter itself must never be the thing that kills the app.
            print(text, file=sys.stderr)

    sys.excepthook = hook
    return hook


# -------------------------------------------------------------------- guard --
def guard(method):
    """Wrap a slot so a failure inside it cannot abort the process.

    The exception is logged and re-surfaced through the window's own status
    line where it has one, so the failure is visible without a modal.

    The wrapper TRIMS surplus positional arguments to what the wrapped method
    actually accepts. This is not a nicety -- Qt decides how many arguments to
    deliver by inspecting the slot, and `QPushButton.clicked` carries a
    `checked` bool that a plain `def _on_click(self)` is never sent. Wrapping
    it in `*args` makes the slot look variadic, so Qt starts delivering that
    bool and every such handler dies with

        TypeError: _on_connect_click() takes 1 positional argument but 2 were given

    which is exactly how a crash-safety decorator managed to break the Connect,
    Calibrate and Generate-report buttons.
    """
    spec = inspect.getfullargspec(method)
    # None means "pass everything through": the method already declares *args.
    max_positional = None if spec.varargs else len(spec.args)

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if max_positional is not None:
            args = args[:max_positional - 1]    # -1 for self
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            log_exception(f"{type(self).__name__}.{method.__name__} failed")
            report = getattr(self, "report_ui_error", None)
            if callable(report):
                try:
                    report(f"{method.__name__}: {type(exc).__name__}: {exc}")
                except Exception:
                    pass
            return None
    return wrapper


class RateLimitedErrors:
    """Tracks repeated failures in a loop that runs many times a second.

    A render fault repeats every frame. Reporting each one floods the log and
    the UI; reporting none hides it. This reports the first, then at most one
    per `interval`, and says how many were suppressed — and `should_stop()`
    tells the caller when a fault is persistent enough that continuing to
    re-run the broken path is pointless.
    """

    def __init__(self, interval=5.0, stop_after=20):
        self.interval = interval
        self.stop_after = stop_after
        self.total = 0
        self.consecutive = 0
        self._last_report = 0.0

    def record(self, exc):
        """Returns a message to show, or None if this one should stay quiet."""
        self.total += 1
        self.consecutive += 1
        now = time.monotonic()
        if self.consecutive == 1 or (now - self._last_report) >= self.interval:
            self._last_report = now
            extra = f" ({self.total} total)" if self.total > 1 else ""
            return f"{type(exc).__name__}: {exc}{extra}"
        return None

    def ok(self):
        """Call after a clean pass; a recovered fault should not accumulate
        toward the stop threshold."""
        self.consecutive = 0

    def should_stop(self):
        return self.consecutive >= self.stop_after
