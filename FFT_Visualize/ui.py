"""
Real-time FFT test bench: scrolling time-domain waveform next to its
live frequency-domain spectrum, driven by a synthetic dynamic test signal.

Run:
    python ui.py
    python ui.py --wave chirp --freq 20 --freq2 80
    python ui.py --wave sine --freq 440 --samplerate 44100

Use the waveform dropdown to switch signal live, and the sliders to change
the base frequency / noise level while it's running.

Or analyze a live ESP32 ADC feed instead of a synthetic signal (see
main.c, which streams decimated ADC samples over the same USB-UART used
for flashing/logging):
    python ui.py --serial              # pick the port from a GUI list
    python ui.py --serial COM5
    python ui.py --serial /dev/ttyUSB0 --baud 3000000

(FFT.py is kept as a thin backward-compatible launcher -- `python FFT.py`
and `import FFT` both still work exactly as before, delegating here.)
"""
import argparse
import csv
import datetime
import itertools
import os
import queue
import re
import sys
import time

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtGui, QtSvg, QtWidgets

try:
    import serial
except ImportError:
    serial = None

try:
    import pyqtgraph.opengl as gl
except ImportError:
    gl = None

try:
    import psutil
except ImportError:
    psutil = None

from dsp import (
    FILTER_MODES,
    MUSIC_RANGES,
    NOTE_NAMES,
    STFT_OVERLAPS,
    STFT_SEGMENTS,
    analyze_music,
    compute_stft,
    freq_to_note,
    FILTER_TAP_CHOICES,
    StreamFilter,
    WAVE_TYPES,
    WINDOW_FUNCTIONS,
    classify_waveform,
    compute_duty_cycle,
    compute_enob,
    compute_goertzel,
    compute_noise_metrics,
    compute_pulse_metrics,
    compute_real_cepstrum,
    compute_sfdr,
    compute_sinad,
    compute_snr,
    compute_thd,
    compute_time_domain_stats,
    design_fir,
    find_cepstrum_peak,
    find_harmonics,
    find_peak,
    find_second_peak,
    format_density,
    generate_chunk,
    parse_goertzel_targets,
)
from protocol import (CONNECT_TIMEOUT_S, SAFE_RATE_MAX_HZ, SAMPLE_RATES_HZ,
                      SerialReader, clear_queue)
from calibration import (CHANNEL_NAMES as CAL_CHANNEL_NAMES, SUSPECT_RESIDUAL_V,
                         Calibration, ChannelCal)
import characterize
import report as report_mod
from diagnostics import (RateLimitedErrors, guard, install_excepthook,
                         log_exception, log_info, log_path, setup_logging)


SPECTROGRAM_HISTORY = 120

# 3D FFT waterfall: caps how many (decimated) frequency bins feed the GL
# surface mesh, independent of the FFT window size (which can be up to
# several thousand bins) -- keeps the vertex count, and so the per-frame
# mesh/normal rebuild cost, bounded regardless of --window.
GL3D_MAX_FREQ_BINS = 150

# Drift Analysis panel: selectable metrics, each tracked as a rolling
# history over time, with its own unit (they don't share a common scale,
# so only one is plotted at a time rather than overlaid).
DRIFT_METRICS = ["Frequency", "DC Bias", "Noise Floor", "THD", "SINAD", "Die Temperature"]
DRIFT_UNITS = {
    "Frequency": "Hz",
    "DC Bias": "V",
    "Noise Floor": "dB",
    "THD": "%",
    "SINAD": "dB",
    "Die Temperature": "°C",
}

# Performance Benchmark panel: named wall-clock stages of update_frame(),
# timed in the order they actually run (see the perf_t_* markers there).
# "Other" covers the small remaining housekeeping (history/snapshot
# bookkeeping) not worth its own named stage.
PERF_STAGE_NAMES = ["Total", "Acquire+FFT", "Detection", "Cepstrum", "Goertzel", "Duty Cycle", "Spectrogram/3D", "Other"]

# Graphs section: (group caption, [checkbox labels]) -- purely a sidebar
# organization aid so 12 checkboxes read as 3 clusters instead of one
# undifferentiated list. Labels must match the keys used when building the
# checkboxes in _build_sidebar().
# 0 = decide from the available width. With 14 graphs stacked in one column a
# 1600x980 window showed two of them; the rest were a scroll away, so comparing
# a spectrum against its spectrogram meant scrolling between them.
PLOT_COLUMN_CHOICES = (("Automatic", 0), ("1 column", 1),
                       ("2 columns", 2), ("3 columns", 3))
PLOT_COLUMN_MIN_WIDTH = 520      # narrower than this and axis labels start colliding

GRAPH_GROUPS = [
    ("Core", ["Time domain", "Frequency domain", "Phase spectrum", "Bode plot", "Spectrogram"]),
    ("Trends", ["Noise floor & SNR trend", "Drift Analysis", "Performance Benchmark", "CPU / RAM Usage"]),
    ("Advanced", ["Cepstrum Analysis", "Goertzel Analyzer", "3D FFT (waterfall)"]),
    ("Time-frequency", ["STFT"]),
    ("Music", ["Musical note bands"]),
]

# One-line tooltip per Graphs checkbox, shown on hover instead of a
# permanent hint label -- with 12 graphs, a fixed 2-3 line hint under each
# one would roughly double the sidebar's length.
GRAPH_TOOLTIPS = {
    "Time domain": "Scrolling waveform, AC-coupled (DC bias removed) in live mode.",
    "Frequency domain": "Live spectrum: peak/2nd-peak markers, peak-hold, delta cursors, hover readout.",
    "Phase spectrum": "Instantaneous phase per bin; blanked out below the noise floor (meaningless there).",
    "Bode plot": "Magnitude and phase together on one shared frequency axis (dual Y axis).",
    "Spectrogram": "Scrolling time x frequency x magnitude waterfall (2D, color-mapped).",
    "Noise floor & SNR trend": "Rolling history of the noise floor and SNR over time.",
    "Drift Analysis": "Rolling history of a selectable metric: frequency, DC bias, noise floor, THD, SINAD, or die temperature.",
    "Performance Benchmark": "Wall-clock time per pipeline stage, each frame -- this app's own cost, not the signal's.",
    "CPU / RAM Usage": "This process's CPU% and RAM (MB) over time. Requires psutil.",
    "Cepstrum Analysis": "IFFT(log|FFT|) -- reveals periodic structure in the spectrum itself (pitch / echo delay).",
    "Goertzel Analyzer": "Exact magnitude at specific target frequencies, not snapped to the FFT's bin grid.",
    "3D FFT (waterfall)": "Rotatable OpenGL view of the same spectrogram data. Requires PyOpenGL.",
    "STFT": "True short-time FFT of the captured buffer -- segment length and overlap set the time/frequency trade-off.",
    "Musical note bands": "Spectrum folded into semitone-wide bands, with the detected note and its tuning error in cents.",
}


# Switching serial port from the running app (see FFTBenchWindow._on_connect_click)
# replaces the whole window rather than mutating one in place -- fs-dependent state
# (self.freqs, spectrogram history sizing, etc.) is only ever derived once, in
# __init__, so building a fresh window reuses that already-correct path instead of
# duplicating it. PyQt doesn't keep a shown top-level widget alive on its own; this
# list is what stops the replacement window from being garbage-collected out from
# under the user the moment _on_connect_click() returns.
_window_refs = []


class _CardWatcher(QtCore.QObject):
    """Repacks the plot grid whenever a card is shown or hidden.

    Watching the events rather than editing each call site: cards are toggled
    from the Graphs checkboxes, the DSP-Lab switch, the duty-cycle switch and
    the show/hide-all buttons, and a missed one would leave a hole in the grid.
    """

    def __init__(self, window):
        super().__init__(window)
        self._window = window

    def eventFilter(self, obj, event):
        if event.type() in (QtCore.QEvent.Type.Show, QtCore.QEvent.Type.Hide):
            window = self._window
            # Enabling a second graph is an unambiguous request to stop
            # showing only one, so leave the maximised view rather than
            # fighting it, and keep the graph they just switched on.
            if (event.type() == QtCore.QEvent.Type.Show
                    and window._maximised_card is not None
                    and obj is not window._maximised_card):
                window._exit_maximised(also_show=obj)
            window._schedule_plot_relayout()
        return False


class _MaximiseWatcher(QtCore.QObject):
    """Double-click anywhere on a graph to blow it up to the whole window.

    Filtering the events rather than subclassing sixteen plot widgets, and
    filtering every descendant rather than only the card: a PlotWidget is a
    QGraphicsView, so the double-click lands on its viewport, and the axes,
    legend and colour bar are separate children again. An event filter runs
    before the target's own handler, so pyqtgraph never sees it.
    """

    def __init__(self, window):
        super().__init__(window)
        self._window = window
        self._owner = {}          # watched widget -> the card it belongs to

    def watch(self, card):
        for widget in [card] + card.findChildren(QtWidgets.QWidget):
            widget.installEventFilter(self)
            self._owner[widget] = card

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.MouseButtonDblClick:
            card = self._owner.get(obj)
            if card is not None:
                self._window._toggle_maximised(card)
                return True
        return False


class _PlotsContainer(QtWidgets.QWidget):
    """The plot area. Recomputes the column count when the window is resized,
    so "Automatic" actually follows the window instead of being decided once
    at startup."""

    def __init__(self, window):
        super().__init__()
        self._window = window

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if not self._window.plot_columns:
            self._window._schedule_plot_relayout()


class ScrollGuard(QtCore.QObject):
    """Stops the mouse wheel from silently retuning the instrument.

    Every combo, spin box and slider lives inside the sidebar's scroll area,
    and Qt delivers the wheel to whichever widget is under the cursor. So
    scrolling down the sidebar with the pointer anywhere over a control did
    not scroll: it changed that control's value. Measured on the real window,
    17 of 22 controls behaved this way -- a scroll could switch the digital
    filter on, change the trigger mode, or move the concert-pitch reference,
    with the only clue being the value itself.

    A control still responds to the wheel once it has keyboard focus, which is
    the usual convention: click it, then wheel. Un-focused, the event is passed
    up to the scroll area so the column scrolls as the user intended.
    """

    def __init__(self, area, parent=None):
        super().__init__(parent)
        self._area = area

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Type.Wheel and not obj.hasFocus():
            if self._area is not None:
                QtWidgets.QApplication.sendEvent(self._area.viewport(), event)
            return True
        return False


# QDial/QScrollBar are deliberately absent: neither appears in the sidebar, and
# a scroll bar must keep its wheel.
WHEEL_GUARDED = (QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox, QtWidgets.QSlider)


def guard_scroll_area(area):
    """Install a ScrollGuard on every wheel-stealing control inside `area`.

    Done by walking the tree rather than at each construction site: there are
    22 such controls built across ~600 lines, and one forgotten call is an
    invisible bug -- the control just quietly changes under a scroll.
    """
    guard = ScrollGuard(area, area)
    n = 0
    for child in area.findChildren(WHEEL_GUARDED):
        # StrongFocus so the wheel no longer *grants* focus (the Qt default for
        # a combo is WheelFocus); click and tab still do.
        child.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        child.installEventFilter(guard)
        n += 1
    area._scroll_guard = guard      # the filter must outlive this call
    return n


class ReportWorker(QtCore.QThread):
    """Runs the characterization and writes the report off the GUI thread.

    Doing it inline froze the window: Qt cannot process paint or scroll events
    while a slot is running, so the scrollbars stopped moving and the plots
    stopped repainting until the report finished. Measured at ~234 ms for the
    analysis and file write alone, before the browser launch on top of that.

    The worker touches no widgets — it computes, writes two files, and reports
    back through signals, which is the only thread-safe way to reach the UI.
    """

    done = QtCore.pyqtSignal(object, str, str)   # report, html path, csv path
    failed = QtCore.pyqtSignal(str)

    def __init__(self, signal, fs, channel, cal_channel, is_quiet,
                 dropped, notes, port, parent=None):
        super().__init__(parent)
        # `signal` must already be a COPY. The render loop keeps mutating the
        # live buffer, and analysing it from another thread while it is being
        # written would sample two different captures at once.
        self._args = (signal, fs, channel, cal_channel, is_quiet, dropped, notes, port)

    def run(self):
        signal, fs, channel, cal_channel, is_quiet, dropped, notes, port = self._args
        try:
            rep = characterize.run_characterization(
                signal, fs, channel=channel,
                cal_channel=cal_channel, is_quiet_input=is_quiet,
                dropped=dropped, notes=notes, port=port)
            html_path, csv_path = report_mod.write_report(rep, cal_channel)
            self.done.emit(rep, html_path, csv_path)
        except Exception as exc:
            log_exception("report generation failed")
            self.failed.emit(f"{type(exc).__name__}: {exc}")


def open_in_browser(path):
    r"""Open a local file in the default browser without blocking the UI.

    Not `webbrowser.open(f"file://{path}")`: on Windows that produces
    `file://c:\dir\file.html`, where `c:` parses as the HOSTNAME and the
    backslashes are invalid — the URL resolves to nothing. Qt builds the
    correct `file:///c:/dir/file.html` and hands off asynchronously.
    """
    url = QtCore.QUrl.fromLocalFile(os.path.abspath(path))
    return QtGui.QDesktopServices.openUrl(url)


class CalibrationDialog(QtWidgets.QDialog):
    """Guided multi-point calibration for one channel.

    The user applies a known voltage, types what it actually is, and captures.
    Two points are the minimum (they determine gain and offset); more points
    tighten the fit and let the residual say something about linearity.

    Captures average the whole display buffer rather than taking one sample --
    a single reading carries the converter's full noise, which would be fitted
    as if it were gain error.
    """

    def __init__(self, window, channel, parent=None):
        super().__init__(parent)
        self.window = window
        self.channel = channel
        self.result_cal = None
        self.setWindowTitle(f"Calibrate {CAL_CHANNEL_NAMES.get(channel, channel)}")
        self.setMinimumWidth(560)

        layout = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Apply a known voltage to the input, enter its true value (from a "
            "meter you trust), then Capture. Repeat for at least two levels — "
            "spread them across the range you actually use, since the fit is "
            "only reliable between the points you give it."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color:#9ca3af;")
        layout.addWidget(intro)

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Reference (V)", "Measured (V)", "Error (mV)"])
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Reference:"))
        self.ref_spin = QtWidgets.QDoubleSpinBox()
        self.ref_spin.setDecimals(4)
        self.ref_spin.setSingleStep(0.1)
        self.ref_spin.setRange(-100.0, 100.0)      # range before value
        self.ref_spin.setValue(0.0)
        self.ref_spin.setSuffix(" V")
        row.addWidget(self.ref_spin)
        self.capture_btn = QtWidgets.QPushButton("Capture")
        self.capture_btn.setObjectName("primaryButton")
        self.capture_btn.clicked.connect(self._on_capture)
        row.addWidget(self.capture_btn)
        self.remove_btn = QtWidgets.QPushButton("Remove selected")
        self.remove_btn.setObjectName("ghostButton")
        self.remove_btn.clicked.connect(self._on_remove)
        row.addWidget(self.remove_btn)
        layout.addLayout(row)

        self.status = QtWidgets.QLabel("No points captured yet.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color:#9ca3af;")
        layout.addWidget(self.status)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Save
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        self.save_button = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Save)
        self.save_button.setEnabled(False)
        layout.addWidget(buttons)

        # Seed with the existing calibration's points so a fit can be extended
        # or corrected instead of restarted from scratch.
        existing = window.calibration.get(channel)
        self.points = list(existing.points)
        self._refresh()

    def _measure(self):
        """Average of the live buffer for the channel being calibrated."""
        buf = (self.window.buffer if self.channel == self.window.source_channel
               else self.window.buffer_other)
        if buf is None or not len(buf):
            return None
        return float(np.mean(buf))

    def _on_capture(self):
        measured = self._measure()
        if measured is None:
            self.status.setText("Nothing captured — no samples in the buffer yet.")
            return
        self.points.append((float(self.ref_spin.value()), measured))
        self._refresh()

    def _on_remove(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            if 0 <= r < len(self.points):
                del self.points[r]
        self._refresh()

    def _refresh(self):
        self.table.setRowCount(len(self.points))
        for i, (ref, meas) in enumerate(self.points):
            for col, text in enumerate((f"{ref:.4f}", f"{meas:.4f}",
                                        f"{(meas - ref) * 1000:+.2f}")):
                item = QtWidgets.QTableWidgetItem(text)
                item.setFlags(item.flags() & ~QtCore.Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(i, col, item)

        cal, err = ChannelCal.fit(self.points) if len(self.points) >= 2 else (None, None)
        if cal is None:
            self.status.setText(err or f"{len(self.points)} point(s) — capture at "
                                       f"least two at different levels.")
            self.save_button.setEnabled(False)
            return

        msg = cal.describe()
        if cal.max_residual_v > SUSPECT_RESIDUAL_V:
            msg += (f"\n\nWorst point is {cal.max_residual_v * 1000:.1f} mV off the fit — "
                    f"large enough to suggest a mistyped reference or a probe on the "
                    f"wrong pin rather than converter nonlinearity. Check before saving.")
        self.status.setText(msg)
        self.save_button.setEnabled(True)
        self.result_cal = cal

    def _on_save(self):
        if self.result_cal is None:
            return
        self.accept()


class SerialPortDialog(QtWidgets.QDialog):
    """Qt dialog to pick a serial port and connect to the ESP32.

    exec() returns Accepted once a live SerialReader (with sample_rate
    already populated) is available as self.reader / self.port, or
    Rejected if the user closes the window.
    """

    def __init__(self, default_baud, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Connect to board")
        self.setMinimumWidth(420)
        self.reader = None
        self.port = None
        self._pending_reader = None
        self._pending_port = None
        self._deadline = 0.0

        self._poll_timer = QtCore.QTimer(self)
        self._poll_timer.setInterval(100)
        self._poll_timer.timeout.connect(self._poll)

        layout = QtWidgets.QGridLayout(self)

        layout.addWidget(QtWidgets.QLabel("Serial port:"), 0, 0)
        self.port_combo = QtWidgets.QComboBox()
        layout.addWidget(self.port_combo, 0, 1, 1, 2)
        refresh_btn = QtWidgets.QPushButton("Refresh")
        refresh_btn.clicked.connect(self._refresh_ports)
        layout.addWidget(refresh_btn, 0, 3)

        layout.addWidget(QtWidgets.QLabel("Baud rate:"), 1, 0)
        self.baud_edit = QtWidgets.QLineEdit(str(default_baud))
        layout.addWidget(self.baud_edit, 1, 1)

        self.status_label = QtWidgets.QLabel("Select a port and click Connect.")
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("dialogStatus")
        layout.addWidget(self.status_label, 2, 0, 1, 4)

        self.connect_btn = QtWidgets.QPushButton("Connect")
        self.connect_btn.setDefault(True)
        self.connect_btn.clicked.connect(self._on_connect)
        layout.addWidget(self.connect_btn, 3, 0, 1, 4)

        self._refresh_ports()

    def _refresh_ports(self):
        import serial.tools.list_ports as list_ports

        current = self.port_combo.currentData()
        self.port_combo.clear()
        ports = list(list_ports.comports())
        for p in ports:
            self.port_combo.addItem(f"{p.device} — {p.description}", p.device)
        if current is not None:
            i = self.port_combo.findData(current)
            if i >= 0:
                self.port_combo.setCurrentIndex(i)

    def _on_connect(self):
        if self.port_combo.count() == 0:
            self.status_label.setText("No serial ports found. Plug in the board and Refresh.")
            return
        port = self.port_combo.currentData()
        try:
            baud = int(self.baud_edit.text())
        except ValueError:
            self.status_label.setText("Baud rate must be an integer.")
            return

        self.connect_btn.setEnabled(False)
        self.status_label.setText(f"Connecting to {port} @ {baud}...")

        try:
            reader = SerialReader(port, baud)
            reader.start()
        except Exception as exc:
            self.status_label.setText(f"Failed to open {port}: {exc}")
            self.connect_btn.setEnabled(True)
            return

        self._pending_reader = reader
        self._pending_port = port
        self._deadline = time.time() + CONNECT_TIMEOUT_S
        self._poll_timer.start()

    def _poll(self):
        reader = self._pending_reader
        if reader.sample_rate is not None:
            self._poll_timer.stop()
            self.reader = reader
            self.port = self._pending_port
            self.accept()
            return
        if time.time() > self._deadline:
            self._poll_timer.stop()
            why = reader.error
            reader.stop()
            if why:
                msg = f"{self._pending_port}: {why}"
            else:
                msg = (
                    f"No data from {self._pending_port} within {CONNECT_TIMEOUT_S:.0f}s — "
                    "this may be the wrong port. On an STM32 board two ports appear: "
                    "the target's USB CDC (0483:5740) carries the samples, the ST-Link "
                    "VCP carries only debug text. Try the other one."
                )
            self.status_label.setText(msg)
            self.connect_btn.setEnabled(True)



def save_snapshot_csv(
    t_axis,
    buffer,
    freqs,
    mag,
    db,
    peak_freq,
    peak_db,
    harmonics,
    second_peak,
    snr_db,
    noise_floor_db,
    thd_percent,
    sfdr_db,
    amplitude_pp,
    rms,
    crest_factor,
    dc_bias,
    sinad_db,
    enob,
    duty_cycle,
    waveform_shape,
    rms_noise,
    noise_density,
    integrated_noise,
):
    """Write the current time/frequency snapshot plus summary stats to CSV."""
    fname = f"fft_snapshot_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    with open(fname, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["# peak_freq_hz", f"{peak_freq:.4f}"])
        writer.writerow(["# peak_db", f"{peak_db:.2f}"])
        if second_peak is not None:
            second_freq, second_db, _idx = second_peak
            writer.writerow(["# second_peak_freq_hz", f"{second_freq:.4f}"])
            writer.writerow(["# second_peak_db", f"{second_db:.2f}"])
        else:
            writer.writerow(["# second_peak_freq_hz", ""])
            writer.writerow(["# second_peak_db", ""])
        for h, (h_freq, h_db, _idx) in sorted(harmonics.items()):
            writer.writerow([f"# harmonic{h}_freq_hz", f"{h_freq:.4f}"])
            writer.writerow([f"# harmonic{h}_db", f"{h_db:.2f}"])
        writer.writerow(["# dc_bias", f"{dc_bias:.4f}"])
        writer.writerow(["# amplitude_pp", f"{amplitude_pp:.4f}"])
        writer.writerow(["# rms", f"{rms:.4f}"])
        writer.writerow(["# crest_factor", f"{crest_factor:.3f}"])
        writer.writerow(["# snr_db", f"{snr_db:.2f}"])
        writer.writerow(["# sinad_db", f"{sinad_db:.2f}"])
        writer.writerow(["# enob_bits", f"{enob:.2f}"])
        writer.writerow(["# noise_floor_db", f"{noise_floor_db:.2f}"])
        writer.writerow(["# thd_percent", f"{thd_percent:.3f}" if thd_percent is not None else ""])
        writer.writerow(["# sfdr_db", f"{sfdr_db:.2f}"])
        writer.writerow(["# duty_cycle_percent", f"{duty_cycle:.3f}"])
        writer.writerow(["# waveform_shape", waveform_shape])
        writer.writerow(["# rms_noise_v", f"{rms_noise:.6f}"])
        writer.writerow(["# noise_density_v_per_sqrt_hz", f"{noise_density:.9f}"])
        writer.writerow(["# integrated_noise_v", f"{integrated_noise:.6f}"])
        writer.writerow([])
        writer.writerow(["time_s", "amplitude", "freq_hz", "magnitude", "magnitude_db"])
        for row in itertools.zip_longest(t_axis, buffer, freqs, mag, db, fillvalue=""):
            writer.writerow(row)
    return fname


# --- Look & feel -----------------------------------------------------------
# One cohesive dark theme for both the Qt chrome and the plots, instead of
# matplotlib's default light-gray-on-white. Bigger fonts and higher-contrast
# accent colors so the four panels stay readable side by side.
BG = "#11141a"
PANEL_BG = "#171b23"
GRID_FG = "#8b93a7"
TEXT_FG = "#e5e7eb"
ACCENT_TIME = "#3b82f6"
ACCENT_FREQ = "#f97316"
ACCENT_NOISE_FLOOR = "#94a3b8"
ACCENT_SNR = "#22c55e"
ACCENT_OK = "#22c55e"
ACCENT_PEAK_HOLD = "#fbbf24"
ACCENT_PHASE = "#a78bfa"
ACCENT_CURSOR_A = "#38bdf8"
ACCENT_CURSOR_B = "#fb7185"
ACCENT_DRIFT = "#2dd4bf"
ACCENT_CEPSTRUM = "#f472b6"
ACCENT_GOERTZEL = "#fb923c"
ACCENT_DUTY = "#a3e635"
ACCENT_CPU = "#fbbf24"
ACCENT_RAM = "#60a5fa"
ACCENT_TRIGGER = "#ef4444"
ACCENT_CH_B = "#a3e635"   # secondary channel trace (time + spectrum)
ACCENT_MUSIC = "#c084fc"  # musical note bands

# --------------------------------------------------------------- themes -----
# The names above stay the DARK palette so nothing that reads them at import
# time changes meaning; set_theme() rebinds them.
#
# A light theme needs its own accents, not just inverted chrome. Measured
# against a white panel, 16 of the 18 dark accents fall below the 3:1 WCAG
# threshold for graphical objects -- lime at 1.51:1, amber at 1.67:1 -- so on
# white they read as pale smears. Each light accent below is the same hue
# darkened until it clears 3.4:1.
THEME_NAMES = ("Dark", "Light")
DEFAULT_THEME = "Dark"

_DARK_ACCENTS = {
    "ACCENT_TIME": "#3b82f6", "ACCENT_FREQ": "#f97316",
    "ACCENT_NOISE_FLOOR": "#94a3b8", "ACCENT_SNR": "#22c55e",
    "ACCENT_OK": "#22c55e", "ACCENT_PEAK_HOLD": "#fbbf24",
    "ACCENT_PHASE": "#a78bfa", "ACCENT_CURSOR_A": "#38bdf8",
    "ACCENT_CURSOR_B": "#fb7185", "ACCENT_DRIFT": "#2dd4bf",
    "ACCENT_CEPSTRUM": "#f472b6", "ACCENT_GOERTZEL": "#fb923c",
    "ACCENT_DUTY": "#a3e635", "ACCENT_CPU": "#fbbf24",
    "ACCENT_RAM": "#60a5fa", "ACCENT_TRIGGER": "#ef4444",
    "ACCENT_CH_B": "#a3e635", "ACCENT_MUSIC": "#c084fc",
}

_LIGHT_ACCENTS = {
    "ACCENT_TIME": "#3b82f6", "ACCENT_FREQ": "#e65e00",
    "ACCENT_NOISE_FLOOR": "#7589a5", "ACCENT_SNR": "#189f49",
    "ACCENT_OK": "#189f49", "ACCENT_PEAK_HOLD": "#af7e00",
    "ACCENT_PHASE": "#9471fc", "ACCENT_CURSOR_A": "#0293d3",
    "ACCENT_CURSOR_B": "#fe425d", "ACCENT_DRIFT": "#1c9889",
    "ACCENT_CEPSTRUM": "#f53c9c", "ACCENT_GOERTZEL": "#e36600",
    "ACCENT_DUTY": "#62950f", "ACCENT_CPU": "#af7e00",
    "ACCENT_RAM": "#2988fd", "ACCENT_TRIGGER": "#ef4444",
    "ACCENT_CH_B": "#62950f", "ACCENT_MUSIC": "#af5eff",
}

THEMES = {
    "Dark": dict(_DARK_ACCENTS, BG="#11141a", PANEL_BG="#171b23",
                 GRID_FG="#8b93a7", TEXT_FG="#e5e7eb",
                 CARD_BORDER="#262b36", INPUT_BG="#171b23",
                 INPUT_BORDER="#2f3542", BUTTON_BG="#1f2430",
                 BUTTON_HOVER="#262c3a", MUTED_FG="#9ca3af",
                 BANNER_BG="#2a1416", BANNER_BORDER="#7f2a2f",
                 BANNER_FG="#fecaca", PERF_TOTAL="#f8fafc",
                 TRACK_BG="#2a2f3b", CHECK_BORDER="#3a4152",
                 GHOST_HOVER="#1c2029", DISABLED_FG="#5b6472",
                 SAVE_BG="#16321f", SAVE_BORDER="#1f5c34",
                 SAVE_HOVER="#1b3f27", PRIMARY_FG="#0b0f17",
                 PRIMARY_BORDER="#2563eb", PRIMARY_HOVER="#5a95f7",
                 SELECT_BG="#1e293b", TAB_BG="#141821", MENU_HOVER="#232936",
                 HINT_FG="#8892a4", WARN_FG="#f59e0b", ERROR_FG="#f87171",
                 STATE_BUSY="#38bdf8", STATE_STOPPED="#fb7185",
                 STATE_PAUSED="#fbbf24", STATE_LIVE="#34d399",
                 SPECTROGRAM_CMAP="inferno"),
    "Light": dict(_LIGHT_ACCENTS, BG="#f4f6f9", PANEL_BG="#ffffff",
                  GRID_FG="#5b6675", TEXT_FG="#0f172a",
                  CARD_BORDER="#d8dee7", INPUT_BG="#ffffff",
                  INPUT_BORDER="#c3ccd8", BUTTON_BG="#eef1f6",
                  BUTTON_HOVER="#e2e8f0", MUTED_FG="#5b6675",
                  BANNER_BG="#fef2f2", BANNER_BORDER="#fca5a5",
                  BANNER_FG="#991b1b", PERF_TOTAL="#334155",
                  TRACK_BG="#d4dae4", CHECK_BORDER="#aab4c2",
                  GHOST_HOVER="#e8edf4", DISABLED_FG="#98a2b3",
                  SAVE_BG="#dcfce7", SAVE_BORDER="#4ade80",
                  SAVE_HOVER="#bbf7d0", PRIMARY_FG="#ffffff",
                  PRIMARY_BORDER="#1d4ed8", PRIMARY_HOVER="#1e4fd8",
                  SELECT_BG="#dbeafe", TAB_BG="#e9edf3", MENU_HOVER="#eef1f6",
                  HINT_FG="#64707f", WARN_FG="#b45309", ERROR_FG="#b91c1c",
                  STATE_BUSY="#0369a1", STATE_STOPPED="#be123c",
                  STATE_PAUSED="#b45309", STATE_LIVE="#047857",
                  SPECTROGRAM_CMAP="viridis"),
}

CARD_BORDER = THEMES["Dark"]["CARD_BORDER"]
INPUT_BG = THEMES["Dark"]["INPUT_BG"]
INPUT_BORDER = THEMES["Dark"]["INPUT_BORDER"]
BUTTON_BG = THEMES["Dark"]["BUTTON_BG"]
BUTTON_HOVER = THEMES["Dark"]["BUTTON_HOVER"]
MUTED_FG = THEMES["Dark"]["MUTED_FG"]
BANNER_BG = THEMES["Dark"]["BANNER_BG"]
BANNER_BORDER = THEMES["Dark"]["BANNER_BORDER"]
BANNER_FG = THEMES["Dark"]["BANNER_FG"]
PERF_TOTAL = THEMES["Dark"]["PERF_TOTAL"]
TRACK_BG = THEMES["Dark"]["TRACK_BG"]
CHECK_BORDER = THEMES["Dark"]["CHECK_BORDER"]
GHOST_HOVER = THEMES["Dark"]["GHOST_HOVER"]
DISABLED_FG = THEMES["Dark"]["DISABLED_FG"]
SAVE_BG = THEMES["Dark"]["SAVE_BG"]
SAVE_BORDER = THEMES["Dark"]["SAVE_BORDER"]
SAVE_HOVER = THEMES["Dark"]["SAVE_HOVER"]
PRIMARY_FG = THEMES["Dark"]["PRIMARY_FG"]
PRIMARY_BORDER = THEMES["Dark"]["PRIMARY_BORDER"]
PRIMARY_HOVER = THEMES["Dark"]["PRIMARY_HOVER"]
SELECT_BG = THEMES["Dark"]["SELECT_BG"]
TAB_BG = THEMES["Dark"]["TAB_BG"]
MENU_HOVER = THEMES["Dark"]["MENU_HOVER"]
HINT_FG = THEMES["Dark"]["HINT_FG"]
WARN_FG = THEMES["Dark"]["WARN_FG"]
ERROR_FG = THEMES["Dark"]["ERROR_FG"]
STATE_BUSY = THEMES["Dark"]["STATE_BUSY"]
STATE_STOPPED = THEMES["Dark"]["STATE_STOPPED"]
STATE_PAUSED = THEMES["Dark"]["STATE_PAUSED"]
STATE_LIVE = THEMES["Dark"]["STATE_LIVE"]
SPECTROGRAM_CMAP = THEMES["Dark"]["SPECTROGRAM_CMAP"]

ACTIVE_THEME = DEFAULT_THEME


def theme_color_map(from_theme, to_theme):
    """Old colour -> new colour for every key that differs between two themes.

    Lets a theme change re-pen existing plot items by looking up what they are
    currently drawn in, instead of every call site having to register which
    accent it used.
    """
    a, b = THEMES[from_theme], THEMES[to_theme]
    return {a[k].lower(): b[k] for k in a if k in b and a[k].lower() != b[k].lower()}


def set_theme(name):
    """Rebind the module-level colour names to one palette. Returns its dict."""
    global ACTIVE_THEME
    palette = THEMES.get(name) or THEMES[DEFAULT_THEME]
    ACTIVE_THEME = name if name in THEMES else DEFAULT_THEME
    globals().update(palette)
    # Anything derived from the accents has to be rebuilt, not left holding
    # values captured under the previous palette.
    _rebuild_derived_colors()
    return palette

# One color per Performance Benchmark stage -- reuses each feature's own
# accent color where there's a natural match (Cepstrum/Goertzel), so the
# benchmark plot's legend visually ties back to the panel it's timing.
# Rebuilt by set_theme(). Defining it as a literal here would freeze it to
# whichever palette was active at import, which is exactly what left all seven
# of these dark on a white panel.
PERF_STAGE_COLORS = {}


def _rebuild_derived_colors():
    PERF_STAGE_COLORS.clear()
    PERF_STAGE_COLORS.update({
        "Total": PERF_TOTAL,
        "Acquire+FFT": ACCENT_FREQ,
        "Detection": ACCENT_SNR,
        "Cepstrum": ACCENT_CEPSTRUM,
        "Goertzel": ACCENT_GOERTZEL,
        "Duty Cycle": ACCENT_DUTY,
        "Spectrogram/3D": ACCENT_DRIFT,
        "Other": GRID_FG,
    })


_rebuild_derived_colors()

# 1.5px reads thin/faint once antialiased on most displays; the primary
# data curves (the actual signal, not overlays like peak-hold or cursors)
# get a heavier weight so they stand out clearly against the dark panels.
CURVE_WIDTH = 2.5

def set_label_tone(label, tone):
    """Recolour a status label by name rather than by inline stylesheet.

    An inline `setStyleSheet("color: #ef4444")` outranks the application sheet
    and is a fixed literal, so those labels kept their dark-theme colour on a
    white panel. Switching the objectName instead lets the active theme decide.
    Qt caches the resolved style per widget, so it has to be re-polished.
    """
    name = {"hint": "hintLabel", "warn": "warnLabel", "error": "errorLabel"}[tone]
    if label.objectName() == name:
        return
    label.setObjectName(name)
    label.setStyleSheet("")          # drop any inline rule left from before
    label.style().unpolish(label)
    label.style().polish(label)


def build_stylesheet():
    return f"""
QWidget {{
    background: {BG};
    color: {TEXT_FG};
    font-size: 13px;
}}
QMainWindow, QDialog {{ background: {BG}; }}
QLabel#sectionTitle {{ font-size: 14px; font-weight: 600; color: {TEXT_FG}; }}
QLabel#statsLabel {{
    font-family: Consolas, monospace;
    font-size: 13px;
    background: {PANEL_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 6px;
    padding: 10px;
}}
QLabel#modeLabel {{ color: {MUTED_FG}; font-size: 12px; }}
/* The three tones small status text comes in. Set via set_label_tone() so a
   theme change repaints them, which inline colours could not do. */
QLabel#hintLabel {{ color: {HINT_FG}; font-size: 11px; }}
QLabel#warnLabel {{ color: {WARN_FG}; font-size: 11px; }}
QLabel#errorLabel {{ color: {ERROR_FG}; font-size: 11px; }}
QLabel#statusState {{ font-weight: 700; letter-spacing: 0.06em; padding-right: 6px; }}
QLabel#statusState[state="busy"]    {{ color: {STATE_BUSY}; }}
QLabel#statusState[state="stopped"] {{ color: {STATE_STOPPED}; }}
QLabel#statusState[state="paused"]  {{ color: {STATE_PAUSED}; }}
QLabel#statusState[state="nodata"]  {{ color: {STATE_PAUSED}; }}
QLabel#statusState[state="live"]    {{ color: {STATE_LIVE}; }}
QLabel#groupCaption {{
    color: {HINT_FG};
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.5px;
}}
QLabel#errorBanner {{
    background: {BANNER_BG};
    border: 1px solid {BANNER_BORDER};
    border-left: 4px solid #ef4444;
    border-radius: 6px;
    color: {BANNER_FG};
    padding: 9px 12px;
    font-size: 12.5px;
}}
QStatusBar {{
    background: {PANEL_BG};
    border-top: 1px solid {CARD_BORDER};
    color: {MUTED_FG};
    font-size: 12px;
}}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ background: transparent; padding: 2px 4px; }}
QLabel#appTitle {{ font-size: 18px; font-weight: 700; color: {TEXT_FG}; }}
QLabel#dialogStatus {{ color: {MUTED_FG}; }}
QComboBox, QLineEdit {{
    background: {PANEL_BG};
    border: 1px solid {INPUT_BORDER};
    border-radius: 4px;
    padding: 4px 6px;
}}
QPushButton {{
    background: {BUTTON_BG};
    border: 1px solid {INPUT_BORDER};
    border-radius: 5px;
    padding: 7px 10px;
}}
QPushButton:hover {{ background: {BUTTON_HOVER}; }}
QPushButton:disabled {{ color: {DISABLED_FG}; }}
QPushButton#saveButton {{ background: {SAVE_BG}; border-color: {SAVE_BORDER}; font-weight: 600; }}
QPushButton#saveButton:hover {{ background: {SAVE_HOVER}; }}
QPushButton#primaryButton {{
    background: {ACCENT_TIME};
    border: 1px solid {PRIMARY_BORDER};
    color: {PRIMARY_FG};
    font-weight: 600;
}}
QPushButton#primaryButton:hover {{ background: {PRIMARY_HOVER}; }}
QPushButton#primaryButton:disabled {{ background: {BUTTON_BG}; border-color: {INPUT_BORDER}; color: {DISABLED_FG}; }}
QPushButton#ghostButton {{
    background: transparent;
    border: 1px solid {INPUT_BORDER};
    color: {GRID_FG};
    padding: 5px 10px;
}}
QPushButton#ghostButton:hover {{ background: {GHOST_HOVER}; color: {TEXT_FG}; }}
QSlider::groove:horizontal {{ height: 4px; background: {TRACK_BG}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {ACCENT_TIME};
    width: 14px; height: 14px; margin: -6px 0; border-radius: 7px;
}}
QCheckBox {{ spacing: 8px; padding: 2px 0; }}
QCheckBox::indicator {{
    width: 15px; height: 15px;
    border: 1px solid {CHECK_BORDER};
    border-radius: 4px;
    background: {PANEL_BG};
}}
QCheckBox::indicator:hover {{ border-color: {ACCENT_TIME}; }}
QCheckBox::indicator:checked {{ background: {ACCENT_TIME}; border-color: {ACCENT_TIME}; }}
QCheckBox:disabled {{ color: {DISABLED_FG}; }}
QFrame#sectionCard {{
    background: {PANEL_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 8px;
}}
QFrame#plotCard {{
    background: {PANEL_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 8px;
}}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {INPUT_BORDER}; border-radius: 5px; min-height: 24px; }}
QScrollBar::handle:vertical:hover {{ background: {CHECK_BORDER}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {INPUT_BORDER}; border-radius: 5px; min-width: 24px; }}
QScrollBar::handle:horizontal:hover {{ background: {CHECK_BORDER}; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}

/* Focus is now load-bearing: an unfocused control ignores the mouse wheel
   (see ScrollGuard), so which one has focus has to be visible rather than
   inferred from the platform's faint default. */
QComboBox:focus, QLineEdit:focus, QAbstractSpinBox:focus {{
    border: 1px solid {ACCENT_TIME};
}}
QSlider:focus::handle:horizontal {{ border: 2px solid {TEXT_FG}; }}
QPushButton:focus {{ border: 1px solid {ACCENT_TIME}; }}
QCheckBox:focus {{ color: {ACCENT_TIME}; }}

QAbstractSpinBox {{
    background: {INPUT_BG};
    border: 1px solid {INPUT_BORDER};
    border-radius: 4px;
    padding: 4px 6px;
}}
QComboBox:disabled, QLineEdit:disabled, QAbstractSpinBox:disabled {{
    color: {DISABLED_FG};
    background: {BUTTON_BG};
}}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{
    background: {PANEL_BG};
    border: 1px solid {CARD_BORDER};
    selection-background-color: {SELECT_BG};
    selection-color: {TEXT_FG};
    outline: none;
}}

QMenuBar {{
    background: {PANEL_BG};
    color: {TEXT_FG};
    border-bottom: 1px solid {CARD_BORDER};
    padding: 2px 4px;
}}
QMenuBar::item {{ background: transparent; padding: 5px 10px; border-radius: 4px; }}
QMenuBar::item:selected {{ background: {MENU_HOVER}; }}
QMenu {{
    background: {PANEL_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 6px;
    padding: 4px;
}}
QMenu::item {{ padding: 6px 28px 6px 22px; border-radius: 4px; }}
QMenu::item:selected {{ background: {SELECT_BG}; }}
QMenu::item:disabled {{ color: {DISABLED_FG}; }}
QMenu::separator {{ height: 1px; background: {CARD_BORDER}; margin: 4px 8px; }}

QTabWidget::pane {{ border: none; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{
    background: {TAB_BG};
    color: {MUTED_FG};
    padding: 7px 6px;
    margin-right: 2px;
    border: 1px solid transparent;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}}
QTabBar::tab:hover {{ color: {TEXT_FG}; }}
QTabBar::tab:selected {{
    background: {PANEL_BG};
    color: {TEXT_FG};
    border-color: {CARD_BORDER};
    border-bottom-color: {PANEL_BG};
    font-weight: 600;
}}

QDockWidget {{ color: {TEXT_FG}; font-weight: 600; }}
QDockWidget::title {{
    background: {PANEL_BG};
    border: 1px solid {CARD_BORDER};
    border-radius: 6px;
    padding: 6px 8px;
    text-align: left;
}}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:hover {{ background: {ACCENT_TIME}; }}

QToolTip {{
    background: {PANEL_BG};
    color: {TEXT_FG};
    border: 1px solid {CARD_BORDER};
    padding: 6px 8px;
}}
"""


# How axis tick numbers are printed. pyqtgraph's default factors a common
# multiplier out of small values and annotates the axis "(x0.001)", so a
# 20.48 ms time axis shows ticks 0/5/10/15/20 -- compact, but you have to do
# the multiplication yourself, and on a dB or dimensionless axis the factor is
# meaningless.
AXIS_NUMBER_MODES = ("Raw values", "SI prefix", "Scale factor")
DEFAULT_AXIS_NUMBER_MODE = "Raw values"

# Read by style_axis_numbers() at theming time so plots are built in the right
# mode rather than restyled a moment later. A one-element list so the value is
# read live, not captured.
_active_axis_number_mode = ["Raw values"]


def style_axis_numbers(ax, mode):
    """Apply one AXIS_NUMBER_MODES setting to a single axis.

    enableAutoSIPrefix(False) is NOT sufficient on its own: it calls
    updateAutoSIPrefix(), which recomputes autoSIPrefixScale unconditionally,
    so the ticks stay scaled by 1000 while the "(x0.001)" annotation that
    explained them disappears -- silently wrong by three decades. The scale has
    to be forced back to 1.0 afterwards. That trap is why this is a function
    rather than one call at each site.
    """
    text = getattr(ax, "_fft_label", None)
    units = getattr(ax, "_fft_units", None)
    if text is None:
        # Labelled somewhere other than apply_plot_theme: keep its text and
        # only take control of the scaling.
        text = re.sub(r"<[^>]+>", "", ax.labelText or "").strip()
        units = None

    with_units = f"{text} ({units})" if units else text

    if mode == "SI prefix" and units:
        # A real unit to prefix: "Time in window (ms)", which then follows the
        # data instead of needing a mental multiply.
        ax.enableAutoSIPrefix(True)
        ax.setLabel(text, units=units, color=GRID_FG)
    elif mode == "Scale factor":
        ax.enableAutoSIPrefix(True)
        ax.setLabel(with_units, color=GRID_FG)
    else:
        # "Raw values" -- and "SI prefix" on an axis with no unit to prefix,
        # since a bare multiplier on a dB or dimensionless axis is noise.
        ax.enableAutoSIPrefix(False)
        ax.setLabel(with_units, color=GRID_FG)
        ax.autoSIPrefixScale = 1.0      # must follow the disable; see above
        ax.labelUnitPrefix = ""
        ax._updateLabel()


def apply_plot_theme(plot_item, title, xlabel, ylabel, xunits=None, yunits=None):
    """Theme a plot.

    `xunits`/`yunits` name the axis's SI unit where it has one, and must NOT
    also appear in the label text: the unit is recomposed into the label for
    each axis-number mode, so passing it twice would render it twice.
    """
    plot_item.setTitle(title, color=TEXT_FG, size="12pt")
    plot_item.showGrid(x=True, y=True, alpha=0.25)
    for side, text, units in (("bottom", xlabel, xunits), ("left", ylabel, yunits)):
        ax = plot_item.getAxis(side)
        # Stashed on the axis so the mode can change later without the caller
        # having to re-declare what the axis means.
        ax._fft_label = text
        ax._fft_units = units
        ax.setTextPen(GRID_FG)
        style_axis_numbers(ax, _active_axis_number_mode[0])


def build_app_icon():
    """Small spectrum-bars glyph, drawn in code rather than loaded from an
    image file so the app has a real window/taskbar icon without shipping
    a binary asset alongside a single-file script."""
    size = 64
    pixmap = QtGui.QPixmap(size, size)
    pixmap.fill(QtCore.Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    painter.setPen(QtCore.Qt.PenStyle.NoPen)
    painter.setBrush(QtGui.QColor(BG))
    painter.drawRoundedRect(0, 0, size, size, 14, 14)

    bar_heights = [0.35, 0.6, 0.9, 0.55, 0.75]
    bar_colors = [ACCENT_TIME, ACCENT_FREQ, ACCENT_SNR, ACCENT_PHASE, ACCENT_FREQ]
    margin, gap = 10, 5
    n = len(bar_heights)
    bar_w = (size - 2 * margin - gap * (n - 1)) / n
    for i, (h_frac, color) in enumerate(zip(bar_heights, bar_colors)):
        bar_h = (size - 2 * margin) * h_frac
        x = margin + i * (bar_w + gap)
        y = size - margin - bar_h
        painter.setBrush(QtGui.QColor(color))
        painter.drawRoundedRect(QtCore.QRectF(x, y, bar_w, bar_h), 2, 2)
    painter.end()
    return QtGui.QIcon(pixmap)


class FFTBenchWindow(QtWidgets.QMainWindow):
    def __init__(self, args, live, reader, port_label, fs):
        super().__init__()
        self.args = args
        self.live = live
        self.reader = reader
        self.port_label = port_label
        self.fs = fs

        self.window_size = args.window
        self.samples_per_frame = max(1, int(fs / args.fps))
        self.buffer = np.zeros(self.window_size)
        self.window_name = args.fft_window
        self.window_func = None
        self.mag_scale = None
        self._recompute_window()
        self.t_axis = np.linspace(0, self.window_size / fs, self.window_size, endpoint=False)
        self.freqs = np.fft.rfftfreq(self.window_size, d=1 / fs)
        self.freq_display_max = self._compute_freq_display_max(fs)

        # Digital filter, applied to incoming samples before they reach the
        # display buffer -- so the FFT, the time trace and every derived metric
        # all see the same filtered signal.
        # Which acquisition channel drives the display and all analysis.
        # 0 = ADS8681 (external 16-bit), 1 = STM32 internal 12-bit ADC.
        self.source_channel = 1 if getattr(args, "channel", 1) == 2 else 0
        # Second channel, plotted alongside the first. Only the SELECTED
        # channel feeds self.buffer and therefore every measurement -- this
        # one is display-only, so the readings stay unambiguous.
        self.show_both = bool(getattr(args, "show_both", False))
        self.buffer_other = np.zeros(args.window)
        self.power_avg_b = None

        # Render-loop fault tracking. update_frame() runs ~30x a second across
        # every enabled plot; an exception escaping it would abort the process
        # (PyQt turns an escaped slot exception into qFatal), so it is guarded
        # and its failures are rate-limited rather than reported per frame.
        self._render_errors = RateLimitedErrors(interval=5.0, stop_after=20)
        self._render_stopped = False
        self._report_worker = None

        # Adaptive frame pacing. A frame costing more than its interval leaves
        # the GUI thread no idle time at all, and scrolling, repainting and
        # every other control stop responding -- measured at 80 ms/frame with a
        # 131,072-point window and all fourteen plots on, against a 33 ms
        # budget. The interval stretches to fit what a frame actually costs.
        #
        # Defined HERE, with the rest of the early state, because _build_ui()
        # constructs the status bar and reads them; defining them alongside the
        # timer further down meant the window could not be built at all.
        self.theme_name = getattr(args, "theme", None) or DEFAULT_THEME
        if self.theme_name not in THEMES:
            self.theme_name = DEFAULT_THEME
        set_theme(self.theme_name)

        self._frame_cost_ms = 0.0
        self._requested_interval_ms = max(1, int(1000 / args.fps))
        self._current_interval_ms = self._requested_interval_ms
        # Samples the display had to discard because it fell behind. Shown in
        # the status bar so "the trace looks wrong" has an explanation.
        self._backlog_dropped = 0

        # Axis tick formatting. Set BEFORE the plots are built so every axis
        # comes up in the chosen mode rather than being restyled afterwards.
        self.axis_number_mode = getattr(args, "axis_numbers", None) or DEFAULT_AXIS_NUMBER_MODE
        if self.axis_number_mode not in AXIS_NUMBER_MODES:
            self.axis_number_mode = DEFAULT_AXIS_NUMBER_MODE
        _active_axis_number_mode[0] = self.axis_number_mode

        # Calibration. Loaded once at startup; a missing file yields an empty
        # calibration that behaves as identity, so this is always safe.
        self.calibration, cal_err = Calibration.load()
        self.calibration.enabled = not getattr(args, "no_calibration", False)
        self._cal_load_error = cal_err

        # STFT
        self.stft_nperseg = int(getattr(args, "stft_nperseg", 256))
        self.stft_overlap = float(getattr(args, "stft_overlap", 0.75))

        # Musical analysis
        self.music_range = getattr(args, "music_range", "Full (A0–C8)")
        self.a4_hz = float(getattr(args, "a4", 440.0))

        self.filter_mode = args.filter_mode
        self.filter_f_low = float(args.filter_low)
        self.filter_f_high = float(args.filter_high)
        self.filter_numtaps = int(args.filter_taps)
        self.stream_filter = StreamFilter()

        self.spec_history = np.full((SPECTROGRAM_HISTORY, len(self.freqs)), -100.0)
        self.noise_history_len = SPECTROGRAM_HISTORY
        self.noise_time_axis = np.linspace(-self.noise_history_len / args.fps, 0, self.noise_history_len)
        self.noise_floor_history = np.full(self.noise_history_len, -100.0)
        self.snr_history = np.full(self.noise_history_len, 0.0)

        # 3D FFT waterfall: same rolling time x frequency x magnitude data
        # as the 2D spectrogram (self.spec_history), just decimated along
        # the frequency axis to bound the GL mesh's vertex count.
        self.gl3d_freq_stride = max(1, len(self.freqs) // GL3D_MAX_FREQ_BINS)

        # Rolling history for the Drift Analysis panel -- one array per
        # selectable metric, all sharing the same time base as the Noise
        # floor/SNR trend above. Kept as plain floats (not dB-scaled or
        # otherwise transformed) since each metric has its own natural unit.
        self.drift_histories = {name: np.full(self.noise_history_len, 0.0) for name in DRIFT_METRICS}
        self.drift_metric = "Frequency"

        # Cepstrum Analysis: only the first half is meaningful (the real
        # cepstrum of a real signal is symmetric about window_size/2).
        self.quefrency_axis = np.arange(self.window_size // 2) / fs

        # Goertzel Analyzer: user-editable list of specific target
        # frequencies to measure exactly (not snapped to the FFT bin
        # grid). Defaults to mains hum (50/60 Hz) and its 2nd harmonic --
        # an arbitrary but broadly useful starting point.
        self.goertzel_targets_text = "50, 60, 120"
        self.goertzel_targets = parse_goertzel_targets(self.goertzel_targets_text, fs)

        # Performance Benchmark: rolling per-stage frame time (ms), sharing
        # the same history length/time base as the Noise floor/Drift panels.
        # Seeded at a small positive epsilon, not 0.0 -- the plot's log Y
        # axis can't represent log10(0), and real perf_counter() deltas are
        # always > 0 anyway.
        self.perf_histories = {name: np.full(self.noise_history_len, 1e-3) for name in PERF_STAGE_NAMES}
        self.perf_stage_ms = {name: 0.0 for name in PERF_STAGE_NAMES}

        # CPU/RAM usage (this process, not system-wide) -- psutil.Process
        # is stateful for cpu_percent(): the first call just primes the
        # baseline (result is meaningless/0), and every later call returns
        # usage *since the previous call*, which happens to be exactly the
        # non-blocking, per-frame sampling this app needs.
        self.psutil_process = None
        if psutil is not None:
            try:
                self.psutil_process = psutil.Process()
                self.psutil_process.cpu_percent(None)
            except Exception:
                self.psutil_process = None
        self.cpu_history = np.full(self.noise_history_len, 0.0)
        self.ram_history = np.full(self.noise_history_len, 0.0)

        # Duty Cycle Analyzer Mode: off by default -- the threshold-
        # crossing measurements it computes are meaningless for a
        # continuous tone/noise signal and only worth the per-frame cost
        # for square/pulse/PWM-like signals.
        self.duty_cycle_mode = False

        self.n = 0
        self.wave = args.wave
        self.freq = args.freq
        self.freq2 = args.freq2
        self.noise = args.noise
        self.fps = float(args.fps)
        self.last_frame_time = None
        self.last_snapshot = None
        self.paused = False

        # Power-domain exponential averaging of the spectrum (like a real
        # analyzer's "trace averaging"), so the displayed curve and all the
        # readings derived from it settle down instead of jumping every
        # frame -- especially needed at high sample rates, where each
        # window covers a short, disjoint (non-overlapping) slice of
        # signal. Averaging happens in power (mag**2), not dB, since
        # averaging logs is statistically biased.
        self.spectrum_alpha = 1.0 - args.averaging / 100.0
        self.power_avg = None

        self.log_freq_axis = False

        # Max-hold overlay: the highest dB seen at each bin since the last
        # reset, like a real analyzer's peak-hold trace -- catches
        # intermittent spurs that come and go between frames, which the
        # live/averaged trace alone can miss.
        self.show_peak_hold = True
        self.peak_hold = np.full(len(self.freqs), -100.0)

        self.show_cursors = False

        self.dsp_lab_mode = False
        # Read by _build_menus() and _build_plots(); the saved value is applied
        # in _load_settings() once the actions exist to reflect it.
        self.plot_columns = getattr(args, "plot_columns", None) or 0
        self._relayout_pending = False
        # Which card, if any, is currently filling the window, and everything
        # needed to put the layout back exactly as it was.
        self._maximised_card = None
        self._maximised_state = None

        # Oscilloscope trigger for the Time domain plot only -- FFT and every
        # other analysis keep running continuously off the live rolling
        # buffer regardless of trigger state (see _update_trigger), exactly
        # as before triggering was added; only the trace fed to
        # self.time_curve is affected.
        self.trigger_mode = "Free Run"  # "Free Run" | "Normal" | "Single"
        self.trigger_edge = "Rising"  # "Rising" | "Falling"
        self.trigger_level = 0.0
        self.trigger_pretrigger_pct = 50.0
        self.trigger_armed = True
        self._trigger_still_needed = None  # None = searching for an edge; int = post-trigger fill countdown
        self._trigger_prev_sample = 0.0
        self.scope_capture = None

        title = f"FFT Test Bench — Live ESP32 ADC ({port_label} @ {fs:.0f} Hz)" if live else "FFT Test Bench"
        self.setWindowTitle(title)
        self.setWindowIcon(build_app_icon())
        self._build_ui()
        self._setup_shortcuts()

        self.settings = QtCore.QSettings("FFTBench", "ESP32FFTVisualizer")
        self._load_settings()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(int(1000 / args.fps))

    def _setup_shortcuts(self):
        """Keys with no menu item of their own.

        Everything else is bound to its QAction in _build_menus(), which both
        shows the key next to the item and keeps a single handler per key --
        binding a key here *and* on an action gives Qt two window-context
        handlers, which it reports as an ambiguous overload and then fires
        neither.
        """
        self._shortcuts = []   # strong refs: QShortcut is parented, but Python GC can still race it
        for key, slot in (("F5", self._on_reconnect_clicked),
                          ("Ctrl+Shift+C", self._on_calibrate_click)):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.activated.connect(slot)
            self._shortcuts.append(sc)

    def _settings_checkbox_key(self, label):
        return "graphs/" + label.replace(" ", "_").replace("/", "-")

    @staticmethod
    def _settings_number(s, key, cast):
        """Reads a persisted number, or None if the key was never written.

        s.value(key, type=X, defaultValue=None) is NOT a reliable "missing
        key" check under PyQt6 -- it coerces a missing value to X's
        zero-value (0, 0.0, ...) instead of returning None, silently
        zeroing the caller's setting on a fresh install where the key was
        never written. s.contains() + an explicit cast sidesteps that.
        """
        if not s.contains(key):
            return None
        return cast(s.value(key))

    def _load_settings(self):
        """Best-effort restore of last session's window size/position and
        control state. Every read has a fallback to the current (just-
        built) default, so a first run, a settings file from an older
        version with missing keys, or a corrupted value all just fall
        back to defaults rather than raising."""
        s = self.settings
        geometry = s.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        # Dock placement/visibility and the sidebar width are part of "where I
        # left it" just as much as the window size is.
        state = s.value("window/state")
        if state is not None:
            self.restoreState(state)
        splitter = s.value("window/splitter")
        if splitter is not None:
            self._splitter.restoreState(splitter)

        if getattr(self.args, "plot_columns", None) is None:
            columns = self._settings_number(s, "display/plot_columns", int)
            if columns is not None and columns in [v for _, v in PLOT_COLUMN_CHOICES]:
                self._set_plot_columns(columns)

        for label, checkbox in self._graph_checkboxes.items():
            checked = s.value(self._settings_checkbox_key(label), None)
            if checked is not None:
                checkbox.setChecked(str(checked).lower() == "true")

        window_name = s.value("spectrum/fft_window")
        if window_name in WINDOW_FUNCTIONS:
            self.window_combo.setCurrentText(window_name)
        averaging = self._settings_number(s, "spectrum/averaging", int)
        if averaging is not None:
            self.averaging_slider.setValue(averaging)
        log_axis = s.value("spectrum/log_axis")
        if log_axis is not None:
            self.log_axis_checkbox.setChecked(str(log_axis).lower() == "true")
        peak_hold = s.value("spectrum/peak_hold")
        if peak_hold is not None:
            self.peak_hold_checkbox.setChecked(str(peak_hold).lower() == "true")
        # An explicit flag outranks the saved setting: one the user typed this
        # run should not be silently overridden by one they chose in a previous
        # one. Both of these use default=None so "not given" is answerable.
        if getattr(self.args, "theme", None) is None:
            saved_theme = s.value("display/theme")
            if saved_theme in THEMES and saved_theme != self.theme_name:
                self.theme_combo.setCurrentText(saved_theme)

        if getattr(self.args, "axis_numbers", None) is None:
            axis_numbers = s.value("display/axis_numbers")
            if axis_numbers in AXIS_NUMBER_MODES:
                self.axis_numbers_combo.setCurrentText(axis_numbers)
        drift_metric = s.value("spectrum/drift_metric")
        if drift_metric in DRIFT_METRICS:
            self.drift_metric_combo.setCurrentText(drift_metric)
        goertzel_targets_text = s.value("spectrum/goertzel_targets")
        if goertzel_targets_text:
            self.goertzel_freqs_edit.setText(goertzel_targets_text)
            self._on_goertzel_targets_change()

        # Trigger mode itself is deliberately not restored -- always starts
        # on Free Run so a forgotten Single-mode setting from last session
        # can't leave the Time domain plot looking silently stuck on launch.
        trigger_edge = s.value("trigger/edge")
        if trigger_edge in ("Rising", "Falling"):
            self.trigger_edge_combo.setCurrentText(trigger_edge)
        trigger_level = self._settings_number(s, "trigger/level", float)
        if trigger_level is not None:
            self.trigger_level_slider.setValue(int(round(trigger_level * 100)))
        trigger_pretrigger = self._settings_number(s, "trigger/pretrigger_pct", float)
        if trigger_pretrigger is not None:
            self.trigger_pretrigger_slider.setValue(int(round(trigger_pretrigger)))

    def _save_settings(self):
        # Leave the full-window view first: otherwise the session would be
        # saved with one graph on, no sidebar and no dock, and reopen that way.
        self._exit_maximised()
        s = self.settings
        s.setValue("window/geometry", self.saveGeometry())
        for label, checkbox in self._graph_checkboxes.items():
            s.setValue(self._settings_checkbox_key(label), checkbox.isChecked())
        s.setValue("spectrum/fft_window", self.window_name)
        s.setValue("spectrum/averaging", self.averaging_slider.value())
        s.setValue("spectrum/log_axis", self.log_freq_axis)
        s.setValue("spectrum/peak_hold", self.show_peak_hold)
        s.setValue("display/theme", self.theme_name)
        s.setValue("display/axis_numbers", self.axis_number_mode)
        s.setValue("display/plot_columns", self.plot_columns)
        # Guarded: closeEvent runs this, and a window that failed partway
        # through _build_ui() must still be able to close rather than raising
        # on a widget that never got created.
        s.setValue("window/state", self.saveState())
        splitter = getattr(self, "_splitter", None)
        if splitter is not None:
            s.setValue("window/splitter", splitter.saveState())
        s.setValue("spectrum/drift_metric", self.drift_metric)
        s.setValue("spectrum/goertzel_targets", self.goertzel_targets_text)
        s.setValue("trigger/edge", self.trigger_edge)
        s.setValue("trigger/level", self.trigger_level)
        s.setValue("trigger/pretrigger_pct", self.trigger_pretrigger_pct)

    def _recompute_window(self):
        self.window_func = WINDOW_FUNCTIONS[self.window_name](self.window_size)
        self.mag_scale = 2.0 / np.sum(self.window_func)
        # A different window changes the spectrum's scale/shape, so blending
        # it into the old running average would produce a misleading
        # transient; just restart averaging from the next frame instead.
        self.power_avg = None

    # ------------------------------------------------------------------
    # Source channel
    # ------------------------------------------------------------------
    CHANNEL_NAMES = ("Ch1 — ADS8681", "Ch2 — STM32 ADC")

    def _channel_name(self, which):
        return self.CHANNEL_NAMES[1 if which else 0]

    def _refresh_trace_labels(self):
        """Legend text follows the selector, since which channel is 'primary'
        (and therefore which colour it takes) swaps with it.

        Only *visible* curves are listed. pyqtgraph draws the sample for a
        hidden item as a crossed-out box, so leaving the second channel in the
        legend put a permanent struck-through "Ch2 - STM32 ADC" on both plots
        -- in synthetic mode, for a channel that does not exist at all.
        """
        primary = self._channel_name(self.source_channel)
        secondary = self._channel_name(1 - self.source_channel)
        for legend, curves in ((getattr(self, "time_legend", None), (self.time_curve, self.time_curve_b)),
                               (getattr(self, "freq_legend", None), (self.freq_curve, self.freq_curve_b))):
            if legend is None:
                continue
            for curve, label in zip(curves, (primary, secondary)):
                try:
                    legend.removeItem(curve)
                    if curve.isVisible():
                        legend.addItem(curve, label)
                except Exception:
                    pass   # pyqtgraph version without removeItem: labels just stay

    @guard
    def _on_show_both_toggle(self, checked):
        self.show_both = bool(checked)
        self.time_curve_b.setVisible(self.show_both)
        self.freq_curve_b.setVisible(self.show_both)
        self._refresh_trace_labels()
        if not self.show_both:
            # Drop stale content so re-enabling doesn't flash an old trace.
            self.buffer_other[:] = 0.0
            self.power_avg_b = None

    @guard
    def _on_channel_change(self, index):
        self.source_channel = 1 if index == 1 else 0
        # Old buffer contents belong to the other channel and would otherwise
        # sit in the trace (and skew every metric) until they scrolled off.
        # Both buffers are cleared, not swapped: the analysis buffer is
        # filtered and the secondary one is not, so their contents are not
        # interchangeable.
        self.buffer[:] = 0.0
        self.buffer_other[:] = 0.0
        self.power_avg = None
        self.power_avg_b = None
        self.stream_filter.reset()
        self._refresh_trace_labels()
        self._refresh_cal_status()

    def _channel_queues(self):
        """(selected, other) sample queues, or (None, None) with no reader."""
        r = self.reader
        if r is None:
            return None, None
        ch1 = getattr(r, "sample_queue_ch1", None)
        if self.source_channel == 1 and ch1 is not None:
            return ch1, r.sample_queue
        return r.sample_queue, ch1

    # ------------------------------------------------------------------
    # STFT
    # ------------------------------------------------------------------
    @guard
    def _on_stft_change(self, *_):
        try:
            self.stft_nperseg = int(self.stft_seg_combo.currentText())
        except ValueError:
            self.stft_nperseg = 256
        ov = self.stft_overlap_combo.currentData()
        self.stft_overlap = float(ov) if ov is not None else 0.75

    def _update_stft(self, signal):
        """Recompute the STFT of the current buffer and redraw the image."""
        times, freqs, db = compute_stft(signal, self.fs, self.stft_nperseg,
                                        self.stft_overlap, self.window_name)
        if db is None:
            self.stft_status_label.setText(
                f"Buffer too short for a {self.stft_nperseg}-sample segment "
                f"(window is {self.window_size}). Pick a shorter segment."
            )
            return

        # ImageItem rows are the X axis, so time must be the first axis --
        # which is already how compute_stft returns it.
        self.stft_image.setImage(db, autoLevels=False, levels=(-100, 20))
        t_ms = times * 1000.0
        span_ms = float(t_ms[-1] - t_ms[0]) if len(t_ms) > 1 else 1.0
        self.stft_image.setRect(QtCore.QRectF(float(t_ms[0]), 0.0, span_ms, float(freqs[-1])))
        self.stft_plot.setXRange(float(t_ms[0]), float(t_ms[-1]), padding=0)
        self.stft_plot.setYRange(0, self.freq_display_max, padding=0)

        hop = max(1, int(round(self.stft_nperseg * (1.0 - self.stft_overlap))))
        self.stft_status_label.setText(
            f"{db.shape[0]} frames x {db.shape[1]} bins - "
            f"{self.fs / self.stft_nperseg:.1f} Hz/bin, {hop / self.fs * 1000:.2f} ms/frame"
        )

    # ------------------------------------------------------------------
    # Musical analysis
    # ------------------------------------------------------------------
    @guard
    def _on_music_change(self, *_):
        self.music_range = self.music_range_combo.currentText()
        self.a4_hz = float(self.a4_spin.value())

    def _update_music(self, mag, peak_freq):
        """Fold the spectrum into semitone bands and report the nearest note."""
        f_lo, f_hi = MUSIC_RANGES.get(self.music_range, MUSIC_RANGES["Full (A0–C8)"])
        res = analyze_music(mag, self.freqs, peak_freq, f_lo, f_hi, self.a4_hz)

        midis, bands = res["midis"], res["bands"]
        if len(midis):
            db = 20.0 * np.log10(bands + 1e-12)
            self.music_bars.setOpts(x=midis, height=db, width=0.85)
            self.music_plot.setXRange(midis[0] - 0.5, midis[-1] + 0.5, padding=0)
            self.music_plot.setYRange(-100, 20, padding=0)
            # Label octave boundaries only -- 88 tick labels would be unreadable.
            ticks = [(m, f"{NOTE_NAMES[m % 12]}{m // 12 - 1}")
                     for m in midis if m % 12 == 0]
            self.music_plot.getPlotItem().getAxis("bottom").setTicks([ticks])

        note = res["note"]
        if note is None:
            self.music_note_label.setText("No fundamental detected.")
            self.music_marker.setVisible(False)
            return

        self.music_marker.setPos(note["midi"])
        self.music_marker.setVisible(True)

        cents = note["cents"]
        # A quarter-tone is 50 cents; >25 is audibly out of tune to most ears.
        verdict = "in tune" if abs(cents) < 5 else ("sharp" if cents > 0 else "flat")
        warn = "" if res["in_range"] else "  (outside the selected range)"
        self.music_note_label.setText(
            f"{note['label']}  {cents:+.1f} cents ({verdict})" + chr(10) +
            f"{peak_freq:.2f} Hz vs {note['exact_hz']:.2f} Hz equal-tempered{warn}"
        )

    # ------------------------------------------------------------------
    # Digital filter
    # ------------------------------------------------------------------
    def _on_filter_change(self, *_):
        """Any of the filter widgets changed -- re-read them all and rebuild."""
        self.filter_mode = self.filter_mode_combo.currentText()
        self.filter_f_low = float(self.filter_low_spin.value())
        self.filter_f_high = float(self.filter_high_spin.value())
        try:
            self.filter_numtaps = int(self.filter_taps_combo.currentText())
        except ValueError:
            self.filter_numtaps = 127
        self._refresh_filter_controls()

    def _refresh_filter_controls(self):
        """Rebuild the filter and sync the widgets to it.

        Also re-clamps the cutoff spinboxes to Nyquist, which matters after a
        reconnect: a board reflashed to a different sample rate can leave a
        cutoff sitting above the new Nyquist, where no filter is realisable."""
        nyq = self.fs / 2.0
        band_mode = self.filter_mode in ("Band-pass", "Band-stop")
        off = self.filter_mode == "Off"

        for spin in (self.filter_low_spin, self.filter_high_spin):
            spin.blockSignals(True)
            spin.setRange(0.0, nyq)
            spin.blockSignals(False)

        self.filter_low_label.setText("Lower cutoff (Hz)" if band_mode else "Cutoff (Hz)")
        self.filter_low_label.setEnabled(not off)
        self.filter_low_spin.setEnabled(not off)
        self.filter_high_label.setEnabled(band_mode)
        self.filter_high_spin.setEnabled(band_mode)
        self.filter_taps_combo.setEnabled(not off)

        self.filter_f_low = float(self.filter_low_spin.value())
        self.filter_f_high = float(self.filter_high_spin.value())

        taps = design_fir(
            self.filter_mode, self.fs, self.filter_f_low, self.filter_f_high, self.filter_numtaps
        )
        self.stream_filter.configure(taps)

        if off:
            self.filter_status_label.setText("Filter off — samples pass through unchanged.")
        elif taps is None:
            # design_fir refuses degenerate requests rather than producing a
            # silently-wrong filter; say so instead of looking like it worked.
            self.filter_status_label.setText(
                f"Invalid for {self.filter_mode}: cutoffs must satisfy "
                f"0 < f < Nyquist ({nyq:,.0f} Hz), and lower < upper. Filter bypassed."
            )
        else:
            delay_samples = (len(taps) - 1) / 2.0
            delay_ms = delay_samples / self.fs * 1000.0
            band = (f"{self.filter_f_low:,.0f}–{self.filter_f_high:,.0f} Hz"
                    if band_mode else f"{self.filter_f_low:,.0f} Hz")
            self.filter_status_label.setText(
                f"{self.filter_mode} {band}, {len(taps)} taps "
                f"(−6 dB at cutoff; delay {delay_samples:.0f} samples / {delay_ms:.2f} ms)"
            )

    def _compute_freq_display_max(self, fs):
        """Upper limit of the frequency axes, in Hz.

        Nyquist unless --max-freq asks for less. Capping the *view* rather
        than the FFT itself keeps all the analysis (peak search, THD, SNR,
        harmonics) working over the full spectrum -- only the visible span
        narrows, which is what you want when the interesting signal occupies
        a small fraction of a high sample rate."""
        nyquist = fs / 2.0
        requested = getattr(self.args, "max_freq", 0.0) or 0.0
        if requested <= 0:
            return nyquist
        return min(nyquist, requested)

    def _apply_freq_axis_mode(self):
        """(Re)configure the frequency plot's X axis for linear or log
        display. Only PlotDataItem curves (self.freq_curve) get pyqtgraph's
        automatic log10 transform when setLogMode() is called on the
        PlotItem -- ScatterPlotItem markers and the crosshair's
        InfiniteLines/TextItem are plain GraphicsItems that don't
        participate in that, so their positions are converted manually via
        _freq_to_axis_x() wherever they're set. Applies to both the
        magnitude and phase plots, which share the same frequency axis."""
        low = max(self.freqs[1], 1e-6)  # log10(0) is undefined; nothing
        # below the FFT's own resolution is resolvable anyway.
        for plot_widget in (self.freq_plot, self.phase_plot):
            plot_item = plot_widget.getPlotItem()
            plot_item.setLogMode(x=self.log_freq_axis, y=False)
            if self.log_freq_axis:
                plot_item.setXRange(np.log10(low), np.log10(self.freq_display_max), padding=0)
            else:
                plot_item.setXRange(0, self.freq_display_max, padding=0)

    def _freq_to_axis_x(self, freq):
        return np.log10(freq) if self.log_freq_axis else freq

    def _axis_x_to_freq(self, axis_x):
        if not self.log_freq_axis:
            return axis_x
        # Guard against a pathological cursor/mouse position (e.g. dragged
        # or left in a stale coordinate space) overflowing float range.
        return 10 ** min(axis_x, 300)

    # -- UI construction -----------------------------------------------

    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        outer = QtWidgets.QVBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        # Non-fatal problems appear here rather than in a modal: a dialog
        # interrupts a live capture, and these are things the app has already
        # recovered from. Hidden until something goes wrong.
        self._error_is_render = False
        self._error_banner = QtWidgets.QLabel()
        self._error_banner.setObjectName("errorBanner")
        self._error_banner.setWordWrap(True)
        self._error_banner.setVisible(False)
        self._error_banner.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        outer.addWidget(self._error_banner)

        # A splitter, not a fixed 280px strip: several control labels were
        # simply clipped at that width, with no way for the user to widen them.
        self._splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setHandleWidth(6)
        outer.addWidget(self._splitter, 1)

        # Built before the sidebar (even though the sidebar appears on the
        # left) so the sidebar's per-graph show/hide checkboxes can wire up
        # directly to the already-existing plot widgets.
        plots_widget = self._build_plots()

        sidebar = self._build_sidebar()
        # Derived, not guessed: the tab bar's own sizeHint decides the floor,
        # so a renamed tab or a larger system font cannot clip "Capture" off
        # the end the way a hard-coded 280 did.
        self._sidebar_min = max(270, self.sidebar_tabs.tabBar().sizeHint().width() + 36)
        sidebar.setMinimumWidth(self._sidebar_min)
        sidebar.setMaximumWidth(560)
        self._splitter.addWidget(sidebar)

        # Each plot has a minimum readable height (set in _build_plots), so
        # once there are enough panels to not all fit at a comfortable size,
        # scroll the column instead of silently squeezing every plot thinner.
        plots_scroll = QtWidgets.QScrollArea()
        plots_scroll.setWidgetResizable(True)
        plots_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        plots_scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        plots_scroll.setWidget(plots_widget)
        self._splitter.addWidget(plots_scroll)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setSizes([self._sidebar_min, 1320 - self._sidebar_min])

        # The live numbers, dockable so they can sit beside the plots, be
        # dragged to the other side, floated onto a second monitor, or closed
        # outright when the graphs are what matter.
        self._measure_dock = QtWidgets.QDockWidget("Measurements", self)
        self._measure_dock.setObjectName("measureDock")
        self._measure_dock.setAllowedAreas(
            QtCore.Qt.DockWidgetArea.LeftDockWidgetArea
            | QtCore.Qt.DockWidgetArea.RightDockWidgetArea)
        self._measure_area.setMinimumWidth(230)
        self._measure_dock.setWidget(self._measure_area)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea,
                           self._measure_dock)
        self.resizeDocks([self._measure_dock], [280],
                         QtCore.Qt.Orientation.Horizontal)

        # One filter per scroll area: the guard forwards an unfocused wheel to
        # the area the control actually lives in.
        guarded = 0
        for area in sidebar.findChildren(QtWidgets.QScrollArea) + [self._measure_area]:
            guarded += guard_scroll_area(area)
        self._wheel_guarded = guarded

        self._build_menus()

        # Re-measure once Qt has polished the tab bar with the application
        # stylesheet: the sizeHint read during construction is taken before the
        # sheet's padding applies, and building the floor from that number left
        # the last tab a few pixels short.
        QtCore.QTimer.singleShot(0, self._fit_sidebar_to_tabs)

        # A single authoritative line for the things a user checks constantly:
        # what it is connected to, at what rate, and whether the display is
        # actually live. Previously these were scattered across sidebar labels
        # that scroll out of view.
        self._status = self.statusBar()
        self._status.setSizeGripEnabled(False)
        self._status_source = QtWidgets.QLabel()
        self._status_rate = QtWidgets.QLabel()
        self._status_state = QtWidgets.QLabel()
        self._status_state.setObjectName("statusState")
        for w in (self._status_source, self._status_rate):
            self._status.addWidget(w)
        self._status.addPermanentWidget(self._status_state)
        self._refresh_status_bar()

        self.resize(1320, 900)

    def _fit_sidebar_to_tabs(self):
        bar = self.sidebar_tabs.tabBar()
        overhead = self._splitter.widget(0).width() - bar.width()
        needed = bar.sizeHint().width() + max(overhead, 0)
        if needed <= self._sidebar_min:
            return
        self._sidebar_min = needed
        sidebar = self._splitter.widget(0)
        sidebar.setMinimumWidth(needed)
        if sidebar.width() < needed:
            rest = max(self._splitter.width() - needed, 200)
            self._splitter.setSizes([needed, rest])

    def _build_menus(self):
        """A real menu bar.

        Everything here is reachable in the sidebar too -- the point is
        discoverability and keyboard access. Shortcuts are declared on the
        actions so they appear next to the item rather than being folklore.
        """
        bar = self.menuBar()

        def act(menu, text, slot, shortcut=None, tip=None,
                checkable=False, checked=False):
            a = QtGui.QAction(text, self)
            if shortcut:
                a.setShortcut(QtGui.QKeySequence(shortcut))
            if tip:
                a.setStatusTip(tip)
            a.setCheckable(checkable)
            if checkable:
                a.setChecked(checked)
                a.toggled.connect(slot)
            else:
                a.triggered.connect(slot)
            menu.addAction(a)
            return a

        file_menu = bar.addMenu("&File")
        act(file_menu, "&Connect to serial port...", self._on_connect_click,
            "Ctrl+O", "Pick a board and start streaming")
        file_menu.addSeparator()
        act(file_menu, "&Save snapshot (CSV)", self._on_save_click, "Ctrl+S",
            "Write the current capture buffer to a CSV file")
        act(file_menu, "&Export plots...", self._on_export_click, "Ctrl+E",
            "Export the visible plots in the chosen image format")
        file_menu.addSeparator()
        act(file_menu, "Generate test &report", self._on_report_click, "Ctrl+G",
            "Characterize the converter and write an HTML report")
        act(file_menu, "Open reports &folder", self._on_open_reports_folder,
            None, "Show where reports and snapshots are written")
        file_menu.addSeparator()
        act(file_menu, "&Quit", self.close, "Ctrl+Q")

        view_menu = bar.addMenu("&View")
        self._theme_actions = {}
        theme_group = QtGui.QActionGroup(self)
        theme_group.setExclusive(True)
        for name in THEME_NAMES:
            a = QtGui.QAction(f"{name} theme", self)
            a.setCheckable(True)
            a.setChecked(name == self.theme_name)
            a.triggered.connect(
                lambda _checked, n=name: self.theme_combo.setCurrentText(n))
            theme_group.addAction(a)
            view_menu.addAction(a)
            self._theme_actions[name] = a
        view_menu.addSeparator()

        cols_menu = view_menu.addMenu("Plot &columns")
        self._column_actions = {}
        cols_group = QtGui.QActionGroup(self)
        cols_group.setExclusive(True)
        for label, value in PLOT_COLUMN_CHOICES:
            a = QtGui.QAction(label, self)
            a.setCheckable(True)
            a.setChecked(value == self.plot_columns)
            a.triggered.connect(lambda _checked, v=value: self._set_plot_columns(v))
            cols_group.addAction(a)
            cols_menu.addAction(a)
            self._column_actions[value] = a
        view_menu.addSeparator()

        self._measure_toggle = self._measure_dock.toggleViewAction()
        self._measure_toggle.setText("&Measurements panel")
        self._measure_toggle.setShortcut(QtGui.QKeySequence("Ctrl+M"))
        view_menu.addAction(self._measure_toggle)
        self._sidebar_action = act(
            view_menu, "&Sidebar", self._set_sidebar_visible, "Ctrl+B",
            "Hide the controls to give the plots the full window",
            checkable=True, checked=True)
        # Esc is bound here rather than as a QShortcut: two window-context
        # handlers for one key is an ambiguous overload, and Qt then fires
        # neither.
        self._restore_action = act(
            view_menu, "&Restore graph layout", self._on_restore_layout, "Esc",
            "Leave the full-window graph and put every panel back")
        self._restore_action.setEnabled(False)
        view_menu.addSeparator()
        act(view_menu, "&Pause / resume", self._on_pause_click, "Space",
            "Freeze the display; acquisition keeps running")
        act(view_menu, "Reset peak &hold", self._on_peak_hold_reset, "Ctrl+R")

        help_menu = bar.addMenu("&Help")
        act(help_menu, "&Keyboard shortcuts", self._show_shortcuts, "F1")
        act(help_menu, "&About", self._show_about)

    def _set_sidebar_visible(self, visible):
        self._splitter.widget(0).setVisible(visible)

    def _show_shortcuts(self):
        rows = "".join(
            f"<tr><td style='padding-right:18px'><b>{k}</b></td><td>{d}</td></tr>"
            for k, d in (
                ("Space", "Pause / resume the display"),
                ("Ctrl+O", "Connect to a serial port"),
                ("Ctrl+S", "Save a CSV snapshot"),
                ("Ctrl+E", "Export the visible plots"),
                ("Ctrl+G", "Generate a test report"),
                ("Ctrl+R", "Reset peak hold"),
                ("Ctrl+M", "Show / hide the measurements panel"),
                ("Ctrl+B", "Show / hide the sidebar"),
                ("Double-click a graph", "Fill the window with just that graph"),
                ("Esc", "Restore the layout after a full-window graph"),
                ("F5", "Reconnect the serial link"),
                ("Ctrl+Shift+C", "Calibrate the selected channel"),
                ("Ctrl+Q", "Quit"),
                ("F1", "This list"),
            ))
        QtWidgets.QMessageBox.information(
            self, "Keyboard shortcuts", f"<table>{rows}</table>")

    def _show_about(self):
        QtWidgets.QMessageBox.about(
            self, "About FFT Test Bench",
            "<h3>FFT Test Bench</h3>"
            "<p>Real-time spectrum analysis and ADC characterization for the "
            "NUCLEO-G474RE + ADS8681 acquisition board.</p>"
            f"<p>Source: {'live capture' if self.live else 'synthetic signal'}"
            f" &middot; sample rate {self.fs:,.0f} Sa/s"
            f" &middot; window {self.window_size} samples</p>")

    def _build_sidebar(self):
        panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setSpacing(10)

        header_row = QtWidgets.QHBoxLayout()
        header_row.setSpacing(10)
        logo_label = QtWidgets.QLabel()
        logo_label.setPixmap(self.windowIcon().pixmap(30, 30))  # already built in __init__, no need to redraw
        header_row.addWidget(logo_label)
        app_title_label = QtWidgets.QLabel("FFT Test Bench")
        app_title_label.setObjectName("appTitle")
        header_row.addWidget(app_title_label, 1)
        layout.addLayout(header_row)

        # -- Connection -- always visible (not inside a collapsible
        # section), since picking/changing the serial port is a primary
        # action, not a tweak -- reachable from a synthetic-mode session
        # (to connect to hardware for the first time) just as much as
        # from an already-live one (to switch boards/ports).
        if self.live:
            connection_text = f"Connected: {self.port_label} @ {self.fs:.0f} Hz"
            connect_button_text = "Change port..."
        else:
            connection_text = "Synthetic mode (no hardware)"
            connect_button_text = "Connect to serial port..."
        self.connection_label = QtWidgets.QLabel(connection_text)
        set_label_tone(self.connection_label, "hint")
        self.connection_label.setWordWrap(True)
        layout.addWidget(self.connection_label)
        self.connect_button = QtWidgets.QPushButton(connect_button_text)
        self.connect_button.setObjectName("primaryButton")
        self.connect_button.clicked.connect(self._on_connect_click)
        if serial is None:
            self.connect_button.setEnabled(False)
            self.connect_button.setToolTip("Requires pyserial: pip install pyserial")
        layout.addWidget(self.connect_button)

        if self.live:
            layout.addWidget(QtWidgets.QLabel("Source channel"))
            self.channel_combo = QtWidgets.QComboBox()
            self.channel_combo.addItem("Ch1 — ADS8681 (external, ±5.12 V)", 0)
            self.channel_combo.addItem("Ch2 — STM32 ADC (internal, 0–3.3 V)", 1)
            self.channel_combo.setCurrentIndex(self.source_channel)
            self.channel_combo.currentIndexChanged.connect(self._on_channel_change)
            self.channel_combo.setToolTip(
                "Both channels are sampled on the same TIM7 tick; this picks"
                " which one feeds the plots and the measurements. Ch2 carries"
                " data only when the board sends dual-channel (DAT2) packets."
            )
            layout.addWidget(self.channel_combo)

            self.show_both_checkbox = QtWidgets.QCheckBox("Plot both channels")
            self.show_both_checkbox.setChecked(self.show_both)
            self.show_both_checkbox.toggled.connect(self._on_show_both_toggle)
            self.show_both_checkbox.setToolTip(
                "Overlay the other channel on the time and spectrum plots."
                " Measurements always come from the selected channel above,"
                " so the numbers stay unambiguous."
            )
            layout.addWidget(self.show_both_checkbox)

            layout.addWidget(QtWidgets.QLabel("Sample rate"))
            self.rate_combo = QtWidgets.QComboBox()
            self._populate_rate_combo()
            self.rate_combo.currentIndexChanged.connect(self._on_rate_change)
            self.rate_combo.setToolTip(
                "Retunes the board's TIM7 sample clock at runtime -- no reflash.\n"
                "The board rounds to what its 16-bit timer can produce and\n"
                "reports back what it achieved, which is the rate used here.\n"
                "Rates above 125 kSPS run close to the USB limit and may drop\n"
                "samples; those are marked."
            )
            layout.addWidget(self.rate_combo)

            self.rate_status_label = QtWidgets.QLabel("")
            set_label_tone(self.rate_status_label, "hint")
            self.rate_status_label.setWordWrap(True)
            layout.addWidget(self.rate_status_label)
        else:
            self.channel_combo = None
            self.show_both_checkbox = None
            self.rate_combo = None
            self.rate_status_label = None

        # Everything below the connection block is tabbed. Grouped by what
        # the user is doing rather than by which subsystem owns the setting:
        # "what is on screen", "how it is analysed", "getting data out".
        self.sidebar_tabs = QtWidgets.QTabWidget()
        self.sidebar_tabs.setObjectName("sidebarTabs")
        self.sidebar_tabs.setDocumentMode(True)
        # Three tabs have to fit inside a 280px column without Qt falling back
        # to arrow buttons, which cost more width than they save.
        self.sidebar_tabs.setUsesScrollButtons(False)
        self.sidebar_tabs.tabBar().setExpanding(True)
        self.sidebar_tabs.tabBar().setDrawBase(False)
        self.sidebar_tabs.tabBar().setElideMode(QtCore.Qt.TextElideMode.ElideRight)
        layout.addWidget(self.sidebar_tabs, 1)

        display_layout = self._make_tab(
            self.sidebar_tabs, "Display",
            "Which graphs are shown, and the synthetic signal driving them")
        analysis_layout = self._make_tab(
            self.sidebar_tabs, "Analysis",
            "Spectrum, filtering, STFT, note detection and triggering")
        capture_layout = self._make_tab(
            self.sidebar_tabs, "Capture",
            "Snapshots, exports, calibration and characterization reports")

        # Live numbers go in their own dock on the right, not in this column:
        # they are read *while* adjusting the controls, so putting them behind
        # a tab would mean losing sight of the reading you are tuning for.
        self._measure_area, self._measure_layout = self._make_scroll_page()

        # -- Graphs ----------------------------------------------------
        graphs_layout = self._make_collapsible_section(display_layout, "Graphs", start_expanded=True)

        show_hide_row = QtWidgets.QHBoxLayout()
        show_all_btn = QtWidgets.QPushButton("Show All")
        show_all_btn.setObjectName("ghostButton")
        hide_all_btn = QtWidgets.QPushButton("Hide All")
        hide_all_btn.setObjectName("ghostButton")
        show_hide_row.addWidget(show_all_btn)
        show_hide_row.addWidget(hide_all_btn)
        graphs_layout.addLayout(show_hide_row)

        plot_widgets_by_label = {
            "Time domain": self.time_card,
            "Frequency domain": self.freq_card,
            "Phase spectrum": self.phase_card,
            "Bode plot": self.bode_card,
            "Spectrogram": self.spec_card,
            "Noise floor & SNR trend": self.noise_card,
            "Drift Analysis": self.drift_card,
            "Performance Benchmark": self.perf_card,
            "CPU / RAM Usage": self.sysres_card,
            "Cepstrum Analysis": self.cepstrum_card,
            "Goertzel Analyzer": self.goertzel_card,
            "3D FFT (waterfall)": self.fft3d_plot,
            "STFT": self.stft_card,
            "Musical note bands": self.music_card,
        }
        # Kept on the window: the pairing of a checkbox to the card it drives
        # is what says whether the Graphs panel is telling the truth, and the
        # maximise/restore path has to be checkable against it.
        self._graph_cards = plot_widgets_by_label
        self._graph_checkboxes = {}
        for group_caption, group_labels in GRAPH_GROUPS:
            group_title = QtWidgets.QLabel(group_caption)
            group_title.setObjectName("groupCaption")
            graphs_layout.addWidget(group_title)
            for label in group_labels:
                plot_widget = plot_widgets_by_label[label]
                checkbox = QtWidgets.QCheckBox(label)
                checkbox.setToolTip(GRAPH_TOOLTIPS[label])
                # All graphs start hidden -- explicitly set both the
                # widget's visibility and the checkbox's checked state to
                # False *before* connecting toggled, so they start in
                # agreement and the first click (which only fires toggled
                # on an actual change) behaves correctly in either
                # direction.
                plot_widget.setVisible(False)
                checkbox.setChecked(False)
                checkbox.toggled.connect(plot_widget.setVisible)
                graphs_layout.addWidget(checkbox)
                self._graph_checkboxes[label] = checkbox

        show_all_btn.clicked.connect(lambda: [cb.setChecked(True) for cb in self._graph_checkboxes.values()])
        hide_all_btn.clicked.connect(lambda: [cb.setChecked(False) for cb in self._graph_checkboxes.values()])

        drift_metric_row = QtWidgets.QHBoxLayout()
        drift_metric_row.addWidget(QtWidgets.QLabel("Drift metric:"))
        self.drift_metric_combo = QtWidgets.QComboBox()
        self.drift_metric_combo.addItems(DRIFT_METRICS)
        self.drift_metric_combo.setCurrentText(self.drift_metric)
        self.drift_metric_combo.currentTextChanged.connect(self._on_drift_metric_change)
        drift_metric_row.addWidget(self.drift_metric_combo)
        graphs_layout.addLayout(drift_metric_row)

        graphs_layout.addWidget(QtWidgets.QLabel("Theme"))
        self.theme_combo = QtWidgets.QComboBox()
        self.theme_combo.addItems(THEME_NAMES)
        self.theme_combo.setCurrentText(self.theme_name)
        self.theme_combo.currentTextChanged.connect(self._on_theme_change)
        self.theme_combo.setToolTip(
            "Dark suits a darkened lab; Light suits a bright bench or a\n"
            "projector. Trace colours are not merely inverted -- the light\n"
            "palette uses darker accents, because 16 of the 18 dark ones fall\n"
            "below the 3:1 contrast threshold on a white panel."
        )
        graphs_layout.addWidget(self.theme_combo)

        graphs_layout.addWidget(QtWidgets.QLabel("Axis numbers"))
        self.axis_numbers_combo = QtWidgets.QComboBox()
        self.axis_numbers_combo.addItems(AXIS_NUMBER_MODES)
        self.axis_numbers_combo.setCurrentText(self.axis_number_mode)
        self.axis_numbers_combo.currentTextChanged.connect(self._on_axis_numbers_change)
        self.axis_numbers_combo.setToolTip(
            "How tick numbers are printed on every plot.\n\n"
            "Raw values   0.005 0.010 0.015 - the actual value, no multiplier\n"
            "SI prefix    5 10 15 with the axis labelled (ms)\n"
            "Scale factor 5 10 15 with the axis labelled (x0.001)"
        )
        graphs_layout.addWidget(self.axis_numbers_combo)

        # -- Spectrum Controls -------------------------------------------
        spectrum_layout = self._make_collapsible_section(analysis_layout, "Spectrum Controls", start_expanded=True)

        window_title = QtWidgets.QLabel("FFT Window")
        window_title.setObjectName("sectionTitle")
        spectrum_layout.addWidget(window_title)
        self.window_combo = QtWidgets.QComboBox()
        self.window_combo.addItems(list(WINDOW_FUNCTIONS.keys()))
        self.window_combo.setCurrentText(self.window_name)
        self.window_combo.currentTextChanged.connect(self._on_window_change)
        self.window_combo.setToolTip(
            "Narrow lobe (Rectangular/Hann) resolves close tones; wide lobe\n"
            "(Flat-top) gives the most accurate amplitude/SFDR reading."
        )
        spectrum_layout.addWidget(self.window_combo)

        self.averaging_label = QtWidgets.QLabel(f"Averaging: {self.args.averaging:.0f}%")
        spectrum_layout.addWidget(self.averaging_label)
        self.averaging_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.averaging_slider.setRange(0, 99)
        self.averaging_slider.setValue(int(self.args.averaging))
        self.averaging_slider.valueChanged.connect(self._on_averaging_change)
        self.averaging_slider.setToolTip(
            "Smooths the spectrum trace and readings across frames -- raise\n"
            "this if the display looks jumpy (common at high sample rates)."
        )
        spectrum_layout.addWidget(self.averaging_slider)

        self.log_axis_checkbox = QtWidgets.QCheckBox("Log frequency axis")
        self.log_axis_checkbox.setChecked(self.log_freq_axis)
        self.log_axis_checkbox.toggled.connect(self._on_log_axis_toggle)
        self.log_axis_checkbox.setToolTip(
            "Spreads low frequencies out instead of squeezing them into a\n"
            "sliver of a wide linear range -- closer to how you'd read an\n"
            "octave/decade-spaced signal."
        )
        spectrum_layout.addWidget(self.log_axis_checkbox)

        peak_hold_row = QtWidgets.QHBoxLayout()
        self.peak_hold_checkbox = QtWidgets.QCheckBox("Peak hold")
        self.peak_hold_checkbox.setChecked(self.show_peak_hold)
        self.peak_hold_checkbox.toggled.connect(self._on_peak_hold_toggle)
        self.peak_hold_checkbox.setToolTip(
            "Dashed trace tracks the highest level ever seen per bin --\n"
            "catches intermittent spurs the live trace alone can miss."
        )
        peak_hold_row.addWidget(self.peak_hold_checkbox)
        self.peak_hold_reset_button = QtWidgets.QPushButton("Reset")
        self.peak_hold_reset_button.setObjectName("ghostButton")
        self.peak_hold_reset_button.clicked.connect(self._on_peak_hold_reset)
        peak_hold_row.addWidget(self.peak_hold_reset_button)
        spectrum_layout.addLayout(peak_hold_row)

        self.cursors_checkbox = QtWidgets.QCheckBox("Delta cursors")
        self.cursors_checkbox.setChecked(self.show_cursors)
        self.cursors_checkbox.toggled.connect(self._on_cursors_toggle)
        self.cursors_checkbox.setToolTip(
            "Drag the two lines on the time/frequency plots to measure\n"
            "the difference between any two points."
        )
        spectrum_layout.addWidget(self.cursors_checkbox)
        self.cursor_label = QtWidgets.QLabel("—")
        self.cursor_label.setObjectName("statsLabel")
        self.cursor_label.setWordWrap(True)
        spectrum_layout.addWidget(self.cursor_label)

        # -- Digital filter ----------------------------------------------
        filter_layout = self._make_collapsible_section(analysis_layout, "Digital Filter", start_expanded=False)

        self.filter_mode_combo = QtWidgets.QComboBox()
        self.filter_mode_combo.addItems(list(FILTER_MODES))
        self.filter_mode_combo.setCurrentText(self.filter_mode)
        self.filter_mode_combo.currentTextChanged.connect(self._on_filter_change)
        self.filter_mode_combo.setToolTip(
            "Windowed-sinc FIR applied to incoming samples before the FFT.\n"
            "Linear phase, so the waveform keeps its shape -- only delayed."
        )
        filter_layout.addWidget(self.filter_mode_combo)

        self.filter_low_label = QtWidgets.QLabel("Cutoff (Hz)")
        filter_layout.addWidget(self.filter_low_label)
        self.filter_low_spin = QtWidgets.QDoubleSpinBox()
        self.filter_low_spin.setDecimals(1)
        self.filter_low_spin.setSingleStep(100.0)
        # Range BEFORE value: QDoubleSpinBox defaults to a 99.99 maximum and
        # silently clamps setValue() to it, which would quietly turn a
        # --filter-low 5000 into a 100 Hz cutoff.
        self.filter_low_spin.setRange(0.0, self.fs / 2.0)
        self.filter_low_spin.setValue(self.filter_f_low)
        self.filter_low_spin.valueChanged.connect(self._on_filter_change)
        filter_layout.addWidget(self.filter_low_spin)

        self.filter_high_label = QtWidgets.QLabel("Upper cutoff (Hz)")
        filter_layout.addWidget(self.filter_high_label)
        self.filter_high_spin = QtWidgets.QDoubleSpinBox()
        self.filter_high_spin.setDecimals(1)
        self.filter_high_spin.setSingleStep(100.0)
        self.filter_high_spin.setRange(0.0, self.fs / 2.0)   # see filter_low_spin
        self.filter_high_spin.setValue(self.filter_f_high)
        self.filter_high_spin.valueChanged.connect(self._on_filter_change)
        filter_layout.addWidget(self.filter_high_spin)

        filter_layout.addWidget(QtWidgets.QLabel("Taps (sharpness)"))
        self.filter_taps_combo = QtWidgets.QComboBox()
        self.filter_taps_combo.addItems([str(t) for t in FILTER_TAP_CHOICES])
        self.filter_taps_combo.setCurrentText(str(self.filter_numtaps))
        self.filter_taps_combo.currentTextChanged.connect(self._on_filter_change)
        self.filter_taps_combo.setToolTip(
            "More taps = sharper transition band, but more group delay\n"
            "((taps-1)/2 samples) and slightly more CPU."
        )
        filter_layout.addWidget(self.filter_taps_combo)

        self.filter_status_label = QtWidgets.QLabel("—")
        self.filter_status_label.setObjectName("statsLabel")
        self.filter_status_label.setWordWrap(True)
        filter_layout.addWidget(self.filter_status_label)

        self._refresh_filter_controls()

        # -- STFT ----------------------------------------------------------
        # Its own section, independent of Music analysis below: the two answer
        # different questions (how the spectrum moves in time vs. what note is
        # sounding) and are enabled independently, so sharing one collapsible
        # meant opening controls for a graph you had not turned on.
        stft_layout = self._make_collapsible_section(analysis_layout, "STFT", start_expanded=False)

        stft_layout.addWidget(QtWidgets.QLabel("Segment (samples)"))
        self.stft_seg_combo = QtWidgets.QComboBox()
        self.stft_seg_combo.addItems([str(n) for n in STFT_SEGMENTS])
        self.stft_seg_combo.setCurrentText(str(self.stft_nperseg))
        self.stft_seg_combo.currentTextChanged.connect(self._on_stft_change)
        self.stft_seg_combo.setToolTip(
            "Longer segments resolve frequency better, shorter ones resolve time"
            " better. This is the time/frequency trade-off -- you cannot have both."
        )
        stft_layout.addWidget(self.stft_seg_combo)

        stft_layout.addWidget(QtWidgets.QLabel("Overlap"))
        self.stft_overlap_combo = QtWidgets.QComboBox()
        for ov in STFT_OVERLAPS:
            self.stft_overlap_combo.addItem(f"{ov * 100:.0f}%", ov)
        i = self.stft_overlap_combo.findData(self.stft_overlap)
        self.stft_overlap_combo.setCurrentIndex(i if i >= 0 else 0)
        self.stft_overlap_combo.currentIndexChanged.connect(self._on_stft_change)
        self.stft_overlap_combo.setToolTip(
            "More overlap gives a smoother time axis at proportionally more CPU."
        )
        stft_layout.addWidget(self.stft_overlap_combo)

        self.stft_status_label = QtWidgets.QLabel("—")
        self.stft_status_label.setObjectName("statsLabel")
        self.stft_status_label.setWordWrap(True)
        stft_layout.addWidget(self.stft_status_label)

        # -- Music analysis ------------------------------------------------
        music_layout = self._make_collapsible_section(analysis_layout, "Music analysis", start_expanded=False)

        music_layout.addWidget(QtWidgets.QLabel("Musical range"))
        self.music_range_combo = QtWidgets.QComboBox()
        self.music_range_combo.addItems(list(MUSIC_RANGES.keys()))
        self.music_range_combo.setCurrentText(self.music_range)
        self.music_range_combo.currentTextChanged.connect(self._on_music_change)
        self.music_range_combo.setToolTip(
            "Restricts the note-band plot to one instrument's FUNDAMENTAL range."
            " Harmonics extend well above the upper bound."
        )
        music_layout.addWidget(self.music_range_combo)

        music_layout.addWidget(QtWidgets.QLabel("A4 reference (Hz)"))
        self.a4_spin = QtWidgets.QDoubleSpinBox()
        self.a4_spin.setDecimals(1)
        self.a4_spin.setSingleStep(1.0)
        self.a4_spin.setRange(380.0, 500.0)     # range before value -- see filter_low_spin
        self.a4_spin.setValue(self.a4_hz)
        self.a4_spin.valueChanged.connect(self._on_music_change)
        self.a4_spin.setToolTip(
            "Concert-pitch reference. 440 Hz is standard; 442/443 are common in"
            " orchestras, 415 for baroque tuning."
        )
        music_layout.addWidget(self.a4_spin)

        self.music_note_label = QtWidgets.QLabel("—")
        self.music_note_label.setObjectName("statsLabel")
        self.music_note_label.setWordWrap(True)
        music_layout.addWidget(self.music_note_label)

        # -- Trigger -----------------------------------------------------
        trigger_layout = self._make_collapsible_section(analysis_layout, "Trigger", start_expanded=False)

        self.trigger_mode_combo = QtWidgets.QComboBox()
        self.trigger_mode_combo.addItems(["Free Run", "Normal", "Single"])
        self.trigger_mode_combo.setCurrentText(self.trigger_mode)
        self.trigger_mode_combo.currentTextChanged.connect(self._on_trigger_mode_change)
        self.trigger_mode_combo.setToolTip(
            "Free Run: live scrolling waveform, no trigger.\n"
            "Normal: re-triggers continuously, holding each captured\n"
            "waveform steady until the next qualifying edge completes.\n"
            "Single: captures once then freezes -- click Arm Single to rearm."
        )
        trigger_layout.addWidget(self.trigger_mode_combo)

        edge_row = QtWidgets.QHBoxLayout()
        edge_row.addWidget(QtWidgets.QLabel("Edge:"))
        self.trigger_edge_combo = QtWidgets.QComboBox()
        self.trigger_edge_combo.addItems(["Rising", "Falling"])
        self.trigger_edge_combo.setCurrentText(self.trigger_edge)
        self.trigger_edge_combo.currentTextChanged.connect(self._on_trigger_edge_change)
        edge_row.addWidget(self.trigger_edge_combo)
        trigger_layout.addLayout(edge_row)

        self.trigger_level_label = QtWidgets.QLabel(f"Level: {self.trigger_level:.2f}")
        trigger_layout.addWidget(self.trigger_level_label)
        self.trigger_level_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.trigger_level_slider.setRange(-300, 300)
        self.trigger_level_slider.setValue(int(round(self.trigger_level * 100)))
        self.trigger_level_slider.valueChanged.connect(self._on_trigger_level_change)
        self.trigger_level_slider.setToolTip(
            "Amplitude the signal must cross to fire the trigger -- drag the\n"
            "red horizontal line on the Time domain plot directly, or use this slider."
        )
        trigger_layout.addWidget(self.trigger_level_slider)

        self.trigger_pretrigger_label = QtWidgets.QLabel(f"Pre-trigger: {self.trigger_pretrigger_pct:.0f}%")
        trigger_layout.addWidget(self.trigger_pretrigger_label)
        self.trigger_pretrigger_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.trigger_pretrigger_slider.setRange(0, 100)
        self.trigger_pretrigger_slider.setValue(int(round(self.trigger_pretrigger_pct)))
        self.trigger_pretrigger_slider.valueChanged.connect(self._on_trigger_pretrigger_change)
        self.trigger_pretrigger_slider.setToolTip(
            "How much of the window is shown before vs. after the trigger point --\n"
            "drag the red vertical line on the Time domain plot directly, or use this slider."
        )
        trigger_layout.addWidget(self.trigger_pretrigger_slider)

        self.trigger_arm_button = QtWidgets.QPushButton("Arm Single")
        self.trigger_arm_button.setObjectName("ghostButton")
        self.trigger_arm_button.clicked.connect(self._on_trigger_arm_click)
        trigger_layout.addWidget(self.trigger_arm_button)

        self.trigger_status_label = QtWidgets.QLabel("")
        set_label_tone(self.trigger_status_label, "hint")
        self.trigger_status_label.setWordWrap(True)
        trigger_layout.addWidget(self.trigger_status_label)

        self._update_trigger_controls_enabled()

        # -- Waveform (synthetic mode only) -------------------------------
        # Collapsed on live hardware: these drive the synthetic generator only,
        # so on a real capture the section is ~200px of controls that do
        # nothing. Still present, because it says what the app can do.
        waveform_layout = self._make_collapsible_section(
            display_layout, "Waveform generator", start_expanded=not self.live)

        self.wave_combo = QtWidgets.QComboBox()
        self.wave_combo.addItems(WAVE_TYPES)
        self.wave_combo.setCurrentText(self.wave)
        self.wave_combo.currentTextChanged.connect(self._on_wave_change)
        waveform_layout.addWidget(self.wave_combo)

        self.freq_label = QtWidgets.QLabel(f"Frequency: {self.freq:.0f} Hz")
        waveform_layout.addWidget(self.freq_label)
        self.freq_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        freq_max = max(2, int(min(self.fs / 2, 500)))
        self.freq_slider.setRange(1, freq_max)
        self.freq_slider.setValue(int(min(max(self.freq, 1), freq_max)))
        self.freq_slider.valueChanged.connect(self._on_freq_change)
        waveform_layout.addWidget(self.freq_slider)

        self.noise_label = QtWidgets.QLabel(f"Noise: {self.noise:.2f}")
        waveform_layout.addWidget(self.noise_label)
        self.noise_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.noise_slider.setRange(0, 50)
        self.noise_slider.setValue(int(self.noise * 100))
        self.noise_slider.valueChanged.connect(self._on_noise_change)
        waveform_layout.addWidget(self.noise_slider)

        if self.live:
            # These controls only affect the synthetic generator; disable
            # rather than leave them present-but-inert on live ADC data.
            for w in (self.wave_combo, self.freq_slider, self.noise_slider):
                w.setEnabled(False)
            hint = QtWidgets.QLabel(
                "Inactive while streaming from hardware — the plots show "
                "the board's samples, not a generated signal.")
            hint.setWordWrap(True)
            set_label_tone(hint, "hint")
            waveform_layout.addWidget(hint)

        # -- Snapshot & Export ---------------------------------------------
        snapshot_layout = self._make_collapsible_section(capture_layout, "Snapshot & Export", start_expanded=True)

        self.pause_button = QtWidgets.QPushButton("Pause  (Space)")
        self.pause_button.clicked.connect(self._on_pause_click)
        snapshot_layout.addWidget(self.pause_button)
        self.save_button = QtWidgets.QPushButton("Save CSV  (Ctrl+S)")
        self.save_button.setObjectName("saveButton")
        self.save_button.clicked.connect(self._on_save_click)
        snapshot_layout.addWidget(self.save_button)
        self.save_status_label = QtWidgets.QLabel("")
        self.save_status_label.setStyleSheet(f"color: {ACCENT_OK};")
        snapshot_layout.addWidget(self.save_status_label)

        export_row = QtWidgets.QHBoxLayout()
        self.export_format_combo = QtWidgets.QComboBox()
        self.export_format_combo.addItems(["PNG", "SVG", "PDF report"])
        export_row.addWidget(self.export_format_combo)
        self.export_button = QtWidgets.QPushButton("Export  (Ctrl+E)")
        self.export_button.clicked.connect(self._on_export_click)
        export_row.addWidget(self.export_button)
        snapshot_layout.addLayout(export_row)
        self.export_status_label = QtWidgets.QLabel("")
        self.export_status_label.setStyleSheet(f"color: {ACCENT_OK};")
        self.export_status_label.setWordWrap(True)
        snapshot_layout.addWidget(self.export_status_label)

        self.fps_label = QtWidgets.QLabel("")
        set_label_tone(self.fps_label, "hint")
        snapshot_layout.addWidget(self.fps_label)

        if self.live:
            self.link_label = QtWidgets.QLabel("")
            set_label_tone(self.link_label, "hint")
            snapshot_layout.addWidget(self.link_label)
            # Hidden until the link actually drops, so it doesn't add clutter
            # while everything is working. _update_link_status() reveals it.
            self.reconnect_btn = QtWidgets.QPushButton("Reconnect")
            self.reconnect_btn.setToolTip(
                "Reopen the serial port. Tries the current port first, then lets "
                "you pick another if that fails."
            )
            self.reconnect_btn.clicked.connect(self._on_reconnect_clicked)
            self.reconnect_btn.setVisible(False)
            snapshot_layout.addWidget(self.reconnect_btn)
        else:
            self.link_label = None
            self.reconnect_btn = None

        # -- Calibration ---------------------------------------------------
        cal_layout = self._make_collapsible_section(capture_layout, "Calibration", start_expanded=False)

        self.cal_status_label = QtWidgets.QLabel("")
        self.cal_status_label.setObjectName("statsLabel")
        self.cal_status_label.setWordWrap(True)
        cal_layout.addWidget(self.cal_status_label)

        self.cal_enable_check = QtWidgets.QCheckBox("Apply calibration")
        self.cal_enable_check.setChecked(self.calibration.enabled)
        self.cal_enable_check.toggled.connect(self._on_cal_enable_toggle)
        self.cal_enable_check.setToolTip(
            "Uncheck to see raw, uncorrected readings without discarding the fit."
        )
        cal_layout.addWidget(self.cal_enable_check)

        self.cal_button = QtWidgets.QPushButton("Calibrate this channel...")
        self.cal_button.setObjectName("ghostButton")
        self.cal_button.clicked.connect(self._on_calibrate_click)
        self.cal_button.setEnabled(self.live)
        if not self.live:
            self.cal_button.setToolTip("Calibration needs live hardware.")
        cal_layout.addWidget(self.cal_button)

        self.cal_clear_button = QtWidgets.QPushButton("Clear calibration")
        self.cal_clear_button.setObjectName("ghostButton")
        self.cal_clear_button.clicked.connect(self._on_cal_clear_click)
        cal_layout.addWidget(self.cal_clear_button)

        # -- Test report ---------------------------------------------------
        report_layout = self._make_collapsible_section(capture_layout, "Test report", start_expanded=False)

        report_layout.addWidget(QtWidgets.QLabel("Input applied"))
        self.report_input_combo = QtWidgets.QComboBox()
        self.report_input_combo.addItem("Sine wave (dynamic + linearity)", "sine")
        self.report_input_combo.addItem("Quiet / shorted (noise)", "quiet")
        self.report_input_combo.setToolTip(
            "Which tests can run depends on what is connected. A noise measurement "
            "on a live signal would measure the signal, so tests that do not apply "
            "are reported as not run rather than guessed at."
        )
        report_layout.addWidget(self.report_input_combo)

        report_layout.addWidget(QtWidgets.QLabel("Notes (optional)"))
        self.report_notes_edit = QtWidgets.QLineEdit()
        self.report_notes_edit.setPlaceholderText("e.g. 1 kHz from generator, 25 C")
        report_layout.addWidget(self.report_notes_edit)

        self.report_button = QtWidgets.QPushButton("Generate test report")
        self.report_button.setObjectName("primaryButton")
        self.report_button.clicked.connect(self._on_report_click)
        self.report_button.setToolTip(
            "Runs the full characterization on the current capture and writes a "
            "self-contained HTML report plus a CSV, then opens the report."
        )
        report_layout.addWidget(self.report_button)

        # Indeterminate: the characterization has no meaningful percentage,
        # but the window has to show that something is happening rather than
        # looking hung.
        self.report_progress = QtWidgets.QProgressBar()
        self.report_progress.setRange(0, 0)
        self.report_progress.setTextVisible(False)
        self.report_progress.setFixedHeight(6)
        self.report_progress.setVisible(False)
        report_layout.addWidget(self.report_progress)

        self.report_status_label = QtWidgets.QLabel("")
        self.report_status_label.setObjectName("statsLabel")
        self.report_status_label.setWordWrap(True)
        # Hard cap: nothing this label ever shows may resize the sidebar.
        self.report_status_label.setMaximumHeight(72)
        self.report_status_label.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred,
            QtWidgets.QSizePolicy.Policy.Fixed)
        report_layout.addWidget(self.report_status_label)

        self.report_open_button = QtWidgets.QPushButton("Open reports folder")
        self.report_open_button.setObjectName("ghostButton")
        self.report_open_button.clicked.connect(self._on_open_reports_folder)
        self.report_open_button.setVisible(False)
        report_layout.addWidget(self.report_open_button)
        self._last_report_dir = None

        self._refresh_cal_status()

        # -- Readings --------------------------------------------------
        readings_layout = self._make_collapsible_section(self._measure_layout, "Readings", start_expanded=True)

        _, self.signal_label = self._add_stats_section(readings_layout, "Signal")
        _, self.harmonics_label = self._add_stats_section(readings_layout, "Harmonics")
        _, self.quality_label = self._add_stats_section(readings_layout, "Signal Quality")
        noise_container, self.noise_analysis_label = self._add_stats_section(readings_layout, "Noise Analysis")
        noise_container.setToolTip(
            "Most accurate for sinusoidal or noise-like signals. Square/\n"
            "sawtooth/PWM waves read an inflated noise level here -- their\n"
            "fast edges leak real broadband energy into every bin, which\n"
            "is physical, not a bug."
        )

        # -- Advanced Analysis (collapsed by default -- specialized tools,
        # not needed for every session) ------------------------------------
        advanced_layout = self._make_collapsible_section(self._measure_layout, "Advanced Analysis", start_expanded=False)

        self.cepstrum_section, self.cepstrum_label = self._add_stats_section(advanced_layout, "Cepstrum")
        self.cepstrum_section.setToolTip(GRAPH_TOOLTIPS["Cepstrum Analysis"])
        self.cepstrum_section.setVisible(False)

        goertzel_title = QtWidgets.QLabel("Goertzel Analyzer")
        goertzel_title.setObjectName("sectionTitle")
        advanced_layout.addWidget(goertzel_title)
        self.goertzel_freqs_edit = QtWidgets.QLineEdit(self.goertzel_targets_text)
        self.goertzel_freqs_edit.editingFinished.connect(self._on_goertzel_targets_change)
        self.goertzel_freqs_edit.setToolTip(
            "Comma-separated target frequencies (Hz) to measure exactly,\n"
            "not snapped to the FFT's bin grid -- press Enter to apply."
        )
        advanced_layout.addWidget(self.goertzel_freqs_edit)
        self.goertzel_section, self.goertzel_label = self._add_stats_section(advanced_layout, "Goertzel")
        self.goertzel_section.setVisible(False)

        self.perf_section, self.perf_label = self._add_stats_section(advanced_layout, "Performance Benchmark")
        self.perf_section.setToolTip(GRAPH_TOOLTIPS["Performance Benchmark"])
        self.perf_section.setVisible(False)

        self.system_section, self.system_label = self._add_stats_section(advanced_layout, "System (this process)")
        self.system_section.setToolTip(GRAPH_TOOLTIPS["CPU / RAM Usage"])
        self.system_section.setVisible(False)

        # These 4 stats sections show/hide together with the same Graphs
        # checkbox that already gates the matching (expensive) per-frame
        # computation in update_frame() -- one flag, two effects, so a
        # hidden section is never left showing frozen/stale numbers.
        for graph_label, section in (
            ("Cepstrum Analysis", self.cepstrum_section),
            ("Goertzel Analyzer", self.goertzel_section),
            ("Performance Benchmark", self.perf_section),
            ("CPU / RAM Usage", self.system_section),
        ):
            self._graph_checkboxes[graph_label].toggled.connect(section.setVisible)

        self.dsp_lab_checkbox = QtWidgets.QCheckBox("DSP Laboratory Mode")
        self.dsp_lab_checkbox.setChecked(self.dsp_lab_mode)
        self.dsp_lab_checkbox.toggled.connect(self._on_dsp_lab_toggle)
        self.dsp_lab_checkbox.setToolTip(
            "Shows every stage of the pipeline as its own plot/reading:\n"
            "Raw Signal -> DC removal -> Windowing -> FFT -> Power\n"
            "Spectrum -> Peak/Harmonic Detection -> SINAD/THD/ENOB."
        )
        advanced_layout.addWidget(self.dsp_lab_checkbox)

        self.pipeline_section, self.pipeline_label = self._add_stats_section(advanced_layout, "DSP Pipeline")
        self.pipeline_section.setVisible(self.dsp_lab_mode)

        self.duty_cycle_checkbox = QtWidgets.QCheckBox("Duty Cycle Analyzer Mode")
        self.duty_cycle_checkbox.setChecked(self.duty_cycle_mode)
        self.duty_cycle_checkbox.toggled.connect(self._on_duty_cycle_toggle)
        self.duty_cycle_checkbox.setToolTip(
            "Oscilloscope-style pulse measurements via threshold crossings --\n"
            "most meaningful for square/pulse/PWM signals, not a continuous tone."
        )
        advanced_layout.addWidget(self.duty_cycle_checkbox)

        self.duty_cycle_section, self.duty_cycle_label = self._add_stats_section(advanced_layout, "Duty Cycle Analyzer")
        self.duty_cycle_section.setVisible(self.duty_cycle_mode)

        for tab_layout in (display_layout, analysis_layout, capture_layout,
                           self._measure_layout):
            tab_layout.addStretch(1)
        return panel

    def _make_scroll_page(self):
        """A scroll area wrapping a fresh column, returned as (area, layout).

        Each sidebar tab and the measurements dock scrolls on its own. One
        shared column was 2542px tall against a 938px viewport in the default
        state -- nearly three screens of controls in a single strip, which is
        what made it so easy to scroll past the control you wanted.
        """
        area = QtWidgets.QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 4, 6, 4)   # right margin leaves room for the scroll bar
        layout.setSpacing(10)
        area.setWidget(page)
        return area, layout

    def _make_tab(self, tabs, title, tooltip):
        area, layout = self._make_scroll_page()
        tabs.addTab(area, title)
        tabs.setTabToolTip(tabs.count() - 1, tooltip)
        return layout

    def _add_stats_section(self, layout, title):
        """A titled readout box, wrapped in its own container so callers
        that need to show/hide the whole section (title + value together,
        e.g. tied to a feature's enable checkbox) can toggle one widget
        instead of two. Callers that don't need that just ignore the
        returned container -- it has no margins of its own, so it's
        visually identical to adding the title/label directly."""
        container = QtWidgets.QWidget()
        inner = QtWidgets.QVBoxLayout(container)
        inner.setContentsMargins(0, 0, 0, 0)
        section_title = QtWidgets.QLabel(title)
        section_title.setObjectName("sectionTitle")
        inner.addWidget(section_title)
        label = QtWidgets.QLabel("—")
        label.setObjectName("statsLabel")
        label.setWordWrap(True)
        inner.addWidget(label)
        layout.addWidget(container)
        return container, label

    def _make_collapsible_section(self, parent_layout, title, start_expanded=True):
        """A clickable header (arrow + title) that shows/hides a content
        area below it. With ~20 total controls, one flat column reads as a
        wall of undifferentiated widgets; collapsing sections the user
        isn't actively using turns them into a single line instead of a
        full column, without losing anything (nothing is destroyed, just
        hidden).

        Returns the QVBoxLayout to populate with this section's content.
        """
        card = QtWidgets.QFrame()
        card.setObjectName("sectionCard")
        card_layout = QtWidgets.QVBoxLayout(card)
        card_layout.setContentsMargins(10, 8, 10, 10)
        card_layout.setSpacing(8)

        header = QtWidgets.QToolButton()
        header.setText(title)
        header.setCheckable(True)
        header.setChecked(start_expanded)
        header.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        header.setArrowType(QtCore.Qt.ArrowType.DownArrow if start_expanded else QtCore.Qt.ArrowType.RightArrow)
        header.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        header.setStyleSheet(
            "QToolButton { border: none; background: transparent; font-weight: 600; font-size: 14px; padding: 2px 0; }"
            f"QToolButton:hover {{ color: {ACCENT_TIME}; }}"
        )
        card_layout.addWidget(header)

        content = QtWidgets.QWidget()
        content_layout = QtWidgets.QVBoxLayout(content)
        content_layout.setContentsMargins(4, 2, 0, 0)
        content_layout.setSpacing(10)
        content.setVisible(start_expanded)
        card_layout.addWidget(content)

        def on_toggled(checked):
            content.setVisible(checked)
            header.setArrowType(QtCore.Qt.ArrowType.DownArrow if checked else QtCore.Qt.ArrowType.RightArrow)

        header.toggled.connect(on_toggled)

        parent_layout.addWidget(card)
        return content_layout

    def _wrap_plot_card(self, widget):
        """Frames a plot widget in a bordered card, matching the sidebar's
        stat boxes/sections, so the plot column reads as a set of distinct
        panels rather than plots butted directly against each other.
        Visibility toggled on the card (not the plot widget) hides the
        whole card, since Qt's isVisible() already reports False for a
        widget whose ancestor is hidden -- callers gating on e.g.
        self.spec_plot.isVisible() keep working unchanged."""
        card = QtWidgets.QFrame()
        card.setObjectName("plotCard")
        # Below this the Y-axis tick labels start eating the plot itself. The
        # column already refuses to squeeze plots vertically (each has a
        # minimum height); this is the same rule on the other axis, and it is
        # what makes "3 columns" scroll sideways in a narrow window instead of
        # producing three unreadable slivers.
        card.setMinimumWidth(340)
        card_layout = QtWidgets.QVBoxLayout(card)
        card_layout.setContentsMargins(6, 6, 6, 6)
        card_layout.addWidget(widget)
        return card

    def _add_plot_card(self, vbox, plot, visible=True):
        """Wraps plot in a card and registers it for the grid layout.

        Cards are placed by _relayout_plots() rather than here, because their
        position depends on how many of the *others* are currently shown --
        hiding the third of six graphs has to close the gap it leaves.
        """
        card = self._wrap_plot_card(plot)
        card.setVisible(visible)
        return self._register_plot_card(card)

    def _register_plot_card(self, card):
        card.installEventFilter(self._card_watcher)
        self._maximise_watcher.watch(card)
        card.setToolTip("Double-click to fill the window; Esc or double-click "
                        "again to restore.")
        self._plot_cards.append(card)
        return card

    def _effective_plot_columns(self):
        if self.plot_columns:
            return self.plot_columns
        width = self.plots_container.width() or self.width()
        return max(1, min(3, width // PLOT_COLUMN_MIN_WIDTH))

    def _schedule_plot_relayout(self):
        """Coalesce the relayout.

        Toggling a graph group emits a Show/Hide per card, and a window resize
        emits a stream of them; re-packing the grid on each one would do the
        same work several times for a single user action.
        """
        if self._relayout_pending:
            return
        self._relayout_pending = True
        QtCore.QTimer.singleShot(0, self._relayout_plots)

    def _relayout_plots(self):
        self._relayout_pending = False
        grid = self._plots_grid
        cols = self._effective_plot_columns()
        # isHidden(), not isVisible(): a card whose window is not shown yet
        # reports isVisible() False even though the user has it switched on.
        shown = [c for c in self._plot_cards if not c.isHidden()]
        if (cols, len(shown)) == getattr(self, "_grid_state", None) and \
                shown == getattr(self, "_grid_cards", None):
            return
        self._grid_state = (cols, len(shown))
        self._grid_cards = list(shown)

        while grid.count():
            grid.takeAt(0)
        for r in range(grid.rowCount()):
            grid.setRowStretch(r, 0)
        for c in range(grid.columnCount()):
            grid.setColumnStretch(c, 0)

        for i, card in enumerate(shown):
            grid.addWidget(card, i // cols, i % cols)
        for r in range((len(shown) + cols - 1) // cols):
            grid.setRowStretch(r, 1)
        for c in range(cols):
            grid.setColumnStretch(c, 1)
        self._update_columns_menu()

    def _update_columns_menu(self):
        for value, action in getattr(self, "_column_actions", {}).items():
            action.setChecked(value == self.plot_columns)
            if value == 0:
                action.setText(f"Automatic ({self._effective_plot_columns()})")

    def _toggle_maximised(self, card):
        if self._maximised_card is card:
            self._exit_maximised()
        else:
            if self._maximised_card is not None:
                # Double-clicked a different graph while one is already full:
                # swap directly rather than making the user press Esc first.
                self._exit_maximised()
            self._enter_maximised(card)

    def _enter_maximised(self, card):
        """One graph, the whole window. Everything else is remembered so that
        leaving restores the exact layout, including which graphs were on."""
        sidebar = self._splitter.widget(0)
        self._maximised_state = {
            "hidden": {c: c.isHidden() for c in self._plot_cards},
            "sidebar": sidebar.isVisible(),
            "dock": self._measure_dock.isVisible(),
            "columns": self.plot_columns,
        }
        self._maximised_card = card
        for c in self._plot_cards:
            c.setVisible(c is card)
        sidebar.setVisible(False)
        self._measure_dock.setVisible(False)
        self._set_plot_columns(1)
        self._restore_action.setEnabled(True)
        # Ctrl+B / Ctrl+M would otherwise still claim the panels are shown.
        self._sidebar_action.setChecked(False)
        self._status.showMessage(
            "Esc or double-click to restore the layout", 5000)
        log_info("maximised a graph panel")

    def _exit_maximised(self, also_show=None):
        """also_show is the card the user just switched on while one graph was
        maximised. The remembered set still goes back -- their checkboxes never
        stopped being ticked, so leaving those graphs hidden would make the
        Graphs panel lie -- and the new one is added to it."""
        if self._maximised_card is None:
            return
        # Cleared before the cards are touched: making them visible fires Show
        # events straight back into _CardWatcher, which must not re-enter here.
        state, self._maximised_state = self._maximised_state, None
        self._maximised_card = None
        if state is None:
            return
        for card, was_hidden in state["hidden"].items():
            card.setVisible(not was_hidden or card is also_show)
        sidebar = self._splitter.widget(0)
        sidebar.setVisible(state["sidebar"])
        self._sidebar_action.setChecked(state["sidebar"])
        self._measure_dock.setVisible(state["dock"])
        self._set_plot_columns(state["columns"])
        self._restore_action.setEnabled(False)
        self._status.clearMessage()

    def _on_restore_layout(self):
        self._exit_maximised()

    def _set_plot_columns(self, columns):
        self.plot_columns = columns
        self._grid_state = None           # force the repack
        self._relayout_plots()

    def _build_plots(self):
        pg.setConfigOptions(antialias=True)
        container = _PlotsContainer(self)
        self.plots_container = container  # kept for screenshot/report export
        self._plot_cards = []
        self._card_watcher = _CardWatcher(self)
        self._maximise_watcher = _MaximiseWatcher(self)
        vbox = QtWidgets.QGridLayout(container)
        vbox.setSpacing(10)
        vbox.setContentsMargins(0, 0, 0, 0)
        self._plots_grid = vbox

        # DSP Laboratory Mode, stage 1: the untouched input, before DC
        # removal or windowing -- only shown when that mode is on.
        self.raw_signal_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.raw_signal_plot.getPlotItem(), "1. Raw Signal (before DC removal)", "Time in window", "Voltage (V)" if self.live else "Amplitude", xunits="s")
        self.raw_signal_curve = self.raw_signal_plot.plot(self.t_axis, self.buffer, pen=pg.mkPen(ACCENT_TIME, width=CURVE_WIDTH))
        self.raw_signal_plot.setXRange(0, self.window_size / self.fs, padding=0)
        self.raw_signal_plot.setYRange(*((-0.2, 3.5) if self.live else (-2.2, 2.2)))
        self.raw_signal_plot.setMinimumHeight(180)
        self.raw_signal_card = self._add_plot_card(vbox, self.raw_signal_plot, visible=self.dsp_lab_mode)

        # Time domain (this is, in pipeline terms, stage 2: after DC
        # removal -- the DSP Lab plots on either side of it show stage 1,
        # the untouched raw input, and stage 3/4, after windowing)
        self.time_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.time_plot.getPlotItem(), "2. Time domain (DC removed)" if self.dsp_lab_mode else "Time domain", "Time in window", "AC amplitude (V, bias removed)" if self.live else "Amplitude", xunits="s")
        self.time_legend = self.time_plot.addLegend(offset=(10, 10))
        self.time_curve = self.time_plot.plot(self.t_axis, self.buffer, pen=pg.mkPen(ACCENT_TIME, width=CURVE_WIDTH),
                                              name=self._channel_name(self.source_channel))
        self.time_curve_b = self.time_plot.plot(self.t_axis, self.buffer_other,
                                                pen=pg.mkPen(ACCENT_CH_B, width=CURVE_WIDTH),
                                                name=self._channel_name(1 - self.source_channel))
        self.time_curve_b.setVisible(self.show_both)
        self.time_plot.setXRange(0, self.window_size / self.fs, padding=0)
        self.time_plot.setYRange(*((-1.8, 1.8) if self.live else (-2.2, 2.2)))
        self.time_plot.setMinimumHeight(180)
        self.time_cursor_a, self.time_cursor_b = self._add_delta_cursor_pair(
            self.time_plot, 0, self.window_size / self.fs
        )

        # Oscilloscope trigger markers: a draggable horizontal line at the
        # trigger level, and a draggable vertical line at the pre-trigger
        # position within the window -- both hidden until trigger mode is
        # something other than Free Run (see _update_trigger_controls_enabled).
        self.trigger_level_line = pg.InfiniteLine(
            pos=self.trigger_level, angle=0, movable=True,
            pen=pg.mkPen(ACCENT_TRIGGER, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
        )
        self.trigger_level_line.setVisible(False)
        self.time_plot.addItem(self.trigger_level_line)
        self.trigger_level_line.sigPositionChanged.connect(self._on_trigger_level_line_moved)

        self.trigger_position_marker = pg.InfiniteLine(
            pos=(self.trigger_pretrigger_pct / 100.0) * (self.window_size / self.fs), angle=90, movable=True,
            pen=pg.mkPen(ACCENT_TRIGGER, width=1.5, style=QtCore.Qt.PenStyle.DashLine),
        )
        self.trigger_position_marker.setVisible(False)
        self.time_plot.addItem(self.trigger_position_marker)
        self.trigger_position_marker.sigPositionChanged.connect(self._on_trigger_position_marker_moved)

        self.time_card = self._add_plot_card(vbox, self.time_plot)

        # DSP Laboratory Mode, stages 3-4: the signal after the window
        # function is applied -- what actually goes into the FFT. Shows
        # the characteristic taper-to-zero-at-the-edges shape.
        self.windowed_signal_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.windowed_signal_plot.getPlotItem(), "3-4. Windowed Signal (fed to the FFT)", "Time in window", "AC amplitude (V, bias removed)" if self.live else "Amplitude", xunits="s")
        self.windowed_signal_curve = self.windowed_signal_plot.plot(
            self.t_axis, self.buffer, pen=pg.mkPen(ACCENT_TIME, width=CURVE_WIDTH)
        )
        self.windowed_signal_plot.setXRange(0, self.window_size / self.fs, padding=0)
        self.windowed_signal_plot.setYRange(*((-1.8, 1.8) if self.live else (-2.2, 2.2)))
        self.windowed_signal_plot.setMinimumHeight(180)
        self.windowed_signal_card = self._add_plot_card(vbox, self.windowed_signal_plot, visible=self.dsp_lab_mode)

        # Frequency domain, with a hover crosshair for reading values off
        # the curve (a plain static line is hard to read precisely).
        self.freq_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.freq_plot.getPlotItem(), "Frequency domain", "Frequency", "Magnitude (dB)", xunits="Hz")
        self.freq_legend = self.freq_plot.addLegend(offset=(10, 10))
        self.freq_curve = self.freq_plot.plot(self.freqs, np.full_like(self.freqs, -100.0),
                                              pen=pg.mkPen(ACCENT_FREQ, width=CURVE_WIDTH),
                                              name=self._channel_name(self.source_channel))
        self.freq_curve_b = self.freq_plot.plot(self.freqs, np.full_like(self.freqs, -100.0),
                                                pen=pg.mkPen(ACCENT_CH_B, width=CURVE_WIDTH),
                                                name=self._channel_name(1 - self.source_channel))
        self.freq_curve_b.setVisible(self.show_both)
        self.peak_hold_curve = self.freq_plot.plot(
            self.freqs, self.peak_hold, pen=pg.mkPen(ACCENT_PEAK_HOLD, width=1, style=QtCore.Qt.PenStyle.DashLine)
        )
        self.peak_hold_curve.setVisible(self.show_peak_hold)
        self.freq_plot.setYRange(-100, 20, padding=0)
        self.freq_plot.setMinimumHeight(180)
        self.peak_marker = pg.ScatterPlotItem(size=9, brush=pg.mkBrush(ACCENT_FREQ), pen=pg.mkPen(TEXT_FG, width=1))
        self.freq_plot.addItem(self.peak_marker)
        self.second_peak_marker = pg.ScatterPlotItem(
            size=9, symbol="t", brush=pg.mkBrush(ACCENT_SNR), pen=pg.mkPen(TEXT_FG, width=1)
        )
        self.freq_plot.addItem(self.second_peak_marker)
        self._add_crosshair(self.freq_plot, "Hz", "dB")
        self.freq_cursor_a, self.freq_cursor_b = self._add_delta_cursor_pair(self.freq_plot, 0, self.freq_display_max)
        self.freq_card = self._add_plot_card(vbox, self.freq_plot)

        # Phase spectrum, from the raw (unaveraged) FFT bins -- unlike the
        # magnitude trace above, phase can't be power-averaged frame to
        # frame without special handling (see the comment on self.power_avg
        # for why vector-averaging isn't used), so this always shows the
        # instantaneous phase. Bins that aren't meaningfully above the
        # noise floor are blanked out (NaN) rather than plotted, since raw
        # phase there is essentially random and would just be visual noise.
        self.phase_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.phase_plot.getPlotItem(), "Phase spectrum", "Frequency", "Phase (deg)", xunits="Hz")
        self.phase_curve = self.phase_plot.plot(self.freqs, np.zeros_like(self.freqs), pen=pg.mkPen(ACCENT_PHASE, width=CURVE_WIDTH))
        self.phase_plot.setYRange(-180, 180, padding=0)
        self.phase_plot.setMinimumHeight(180)
        self._add_crosshair(self.phase_plot, "Hz", "deg")
        self.phase_card = self._add_plot_card(vbox, self.phase_plot)

        # Bode plot: magnitude and phase together on one shared frequency
        # axis, classic dual-Y-axis style. This is just a different layout
        # of the same magnitude/phase data already shown above -- not a
        # true DUT transfer-function Bode plot (that needs a known
        # stimulus and a 2nd channel/reference, which this single-ADC-
        # channel hardware doesn't have). Linear frequency axis only (not
        # linked to the log-axis toggle) to keep the dual-viewbox scope
        # contained.
        self.bode_plot = pg.PlotWidget(background=PANEL_BG)
        bode_item = self.bode_plot.getPlotItem()
        apply_plot_theme(bode_item, "Bode Plot (Magnitude + Phase)", "Frequency", "Magnitude (dB)", xunits="Hz")
        bode_item.getAxis("left").setPen(pg.mkPen(ACCENT_FREQ))
        bode_item.getAxis("left").setTextPen(ACCENT_FREQ)
        self.bode_mag_curve = bode_item.plot(self.freqs, np.full_like(self.freqs, -100.0), pen=pg.mkPen(ACCENT_FREQ, width=CURVE_WIDTH))
        bode_item.setYRange(-100, 20, padding=0)
        bode_item.setXRange(0, self.freq_display_max, padding=0)
        self.bode_plot.setMinimumHeight(180)

        self.bode_phase_vb = pg.ViewBox()
        bode_item.showAxis("right")
        bode_item.scene().addItem(self.bode_phase_vb)
        bode_item.getAxis("right").linkToView(self.bode_phase_vb)
        self.bode_phase_vb.setXLink(bode_item)
        bode_item.getAxis("right").setLabel("Phase (deg)", color=ACCENT_PHASE)
        bode_item.getAxis("right").setPen(pg.mkPen(ACCENT_PHASE))
        bode_item.getAxis("right").setTextPen(ACCENT_PHASE)
        self.bode_phase_vb.setYRange(-180, 180, padding=0)
        self.bode_phase_curve = pg.PlotDataItem(self.freqs, np.zeros_like(self.freqs), pen=pg.mkPen(ACCENT_PHASE, width=CURVE_WIDTH))
        self.bode_phase_vb.addItem(self.bode_phase_curve)

        def sync_bode_views():
            self.bode_phase_vb.setGeometry(bode_item.vb.sceneBoundingRect())
            self.bode_phase_vb.linkedViewChanged(bode_item.vb, self.bode_phase_vb.XAxis)

        self._sync_bode_views = sync_bode_views  # keep a strong ref alongside the Qt signal connection
        bode_item.vb.sigResized.connect(sync_bode_views)
        sync_bode_views()
        self.bode_card = self._add_plot_card(vbox, self.bode_plot)

        self._apply_freq_axis_mode()  # needs both freq_plot and phase_plot to exist

        # Spectrogram
        self.spec_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.spec_plot.getPlotItem(), "Spectrogram", "Time (s ago)", "Frequency", yunits="Hz")
        self.spec_image = pg.ImageItem()
        # setRect() computes its transform from the image's current
        # width/height, so an image must be assigned before calling it —
        # otherwise it silently scales against a 1x1 placeholder and the
        # image ends up rendered far outside the plot's view range.
        self.spec_image.setImage(self.spec_history, autoLevels=False, levels=(-100, 20))
        self.spec_image.setColorMap(pg.colormap.get("magma"))
        x0 = -SPECTROGRAM_HISTORY / self.args.fps
        self.spec_image.setRect(QtCore.QRectF(x0, 0, -x0, self.fs / 2))  # image spans full Nyquist
        self.spec_plot.addItem(self.spec_image)
        self.spec_plot.setXRange(x0, 0, padding=0)
        self.spec_plot.setYRange(0, self.freq_display_max, padding=0)   # ...but only show up to the cap
        cbar = pg.ColorBarItem(values=(-100, 20), colorMap=pg.colormap.get("magma"), label="dB")
        cbar.setImageItem(self.spec_image, insert_in=self.spec_plot.getPlotItem())
        self.spec_plot.setMinimumHeight(180)
        self.spec_card = self._add_plot_card(vbox, self.spec_plot)

        # --- STFT ------------------------------------------------------
        # Unlike the spectrogram above (one FFT per render frame, so its time
        # axis is tied to the GUI's frame rate), this recomputes a real STFT
        # over the captured buffer each frame: segment length and overlap set
        # the time/frequency trade-off explicitly.
        self.stft_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.stft_plot.getPlotItem(), "STFT", "Time (ms)", "Frequency", yunits="Hz")
        self.stft_image = pg.ImageItem()
        self.stft_image.setImage(np.full((2, 2), -100.0), autoLevels=False, levels=(-100, 20))
        self.stft_image.setColorMap(pg.colormap.get("viridis"))
        self.stft_plot.addItem(self.stft_image)
        stft_cbar = pg.ColorBarItem(values=(-100, 20), colorMap=pg.colormap.get("viridis"), label="dB")
        stft_cbar.setImageItem(self.stft_image, insert_in=self.stft_plot.getPlotItem())
        self.stft_plot.setMinimumHeight(180)
        self.stft_card = self._add_plot_card(vbox, self.stft_plot)

        # --- Musical note bands ----------------------------------------
        # Semitone-wide bands rather than linear FFT bins: a linear axis is
        # far too coarse at low notes (a whole octave near A0 spans ~27 Hz)
        # and needlessly fine at high ones.
        self.music_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.music_plot.getPlotItem(), "Musical note bands", "Note", "dB")
        # An explicit pen: without one pyqtgraph outlines bars in a default
        # grey that no palette owns, so it stayed put through a theme change.
        self.music_bars = pg.BarGraphItem(x=[0], height=[-100], width=0.8,
                                          brush=pg.mkBrush(ACCENT_MUSIC),
                                          pen=pg.mkPen(ACCENT_MUSIC))
        self.music_plot.addItem(self.music_bars)
        # Marks the detected fundamental's band.
        self.music_marker = pg.InfiniteLine(angle=90, movable=False,
                                            pen=pg.mkPen(ACCENT_TRIGGER, width=2, style=QtCore.Qt.PenStyle.DashLine))
        self.music_plot.addItem(self.music_marker)
        self.music_marker.setVisible(False)
        self.music_plot.setMinimumHeight(180)
        self.music_card = self._add_plot_card(vbox, self.music_plot)

        # Noise floor / SNR trend
        self.noise_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.noise_plot.getPlotItem(), "Noise floor & SNR trend", "Time (s ago)", "dB")
        self.noise_floor_curve = self.noise_plot.plot(
            self.noise_time_axis, self.noise_floor_history, pen=pg.mkPen(ACCENT_NOISE_FLOOR, width=CURVE_WIDTH), name="Noise floor (dB)"
        )
        self.snr_curve = self.noise_plot.plot(
            self.noise_time_axis, self.snr_history, pen=pg.mkPen(ACCENT_SNR, width=CURVE_WIDTH), name="SNR (dB)"
        )
        self.noise_plot.addLegend(offset=(10, 10))
        self.noise_plot.setXRange(self.noise_time_axis[0], self.noise_time_axis[-1], padding=0)
        self.noise_plot.setYRange(-100, 60, padding=0)
        self.noise_plot.setMinimumHeight(180)
        self.noise_card = self._add_plot_card(vbox, self.noise_plot)

        # Drift Analysis: rolling history of one selectable metric at a
        # time (frequency/DC bias/noise floor/THD/SINAD/die temperature).
        # Different units per metric, so auto-range the Y axis rather than
        # a fixed one -- it's recomputed on every setData call.
        self.drift_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.drift_plot.getPlotItem(), f"Drift Analysis: {self.drift_metric}", "Time (s ago)", DRIFT_UNITS[self.drift_metric])
        self.drift_curve = self.drift_plot.plot(
            self.noise_time_axis, self.drift_histories[self.drift_metric], pen=pg.mkPen(ACCENT_DRIFT, width=CURVE_WIDTH)
        )
        self.drift_plot.getPlotItem().enableAutoRange(axis=pg.ViewBox.YAxis)
        self.drift_plot.setXRange(self.noise_time_axis[0], self.noise_time_axis[-1], padding=0)
        self.drift_plot.setMinimumHeight(180)
        self.drift_card = self._add_plot_card(vbox, self.drift_plot)

        # Cepstrum Analysis: IFFT(log|FFT|) of the windowed signal, for
        # spotting periodic structure in the spectrum itself (pitch/
        # fundamental-period and echo-delay detection) that a plain
        # magnitude spectrum conflates with the spectral envelope shape.
        self.cepstrum_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.cepstrum_plot.getPlotItem(), "Cepstrum Analysis", "Quefrency", "Amplitude", xunits="s")
        self.cepstrum_curve = self.cepstrum_plot.plot(
            self.quefrency_axis, np.zeros_like(self.quefrency_axis), pen=pg.mkPen(ACCENT_CEPSTRUM, width=CURVE_WIDTH)
        )
        self.cepstrum_peak_marker = pg.ScatterPlotItem(size=9, brush=pg.mkBrush(ACCENT_CEPSTRUM), pen=pg.mkPen(TEXT_FG, width=1))
        self.cepstrum_plot.addItem(self.cepstrum_peak_marker)
        self.cepstrum_plot.getPlotItem().enableAutoRange(axis=pg.ViewBox.YAxis)
        self.cepstrum_plot.setXRange(self.quefrency_axis[0], self.quefrency_axis[-1], padding=0)
        self.cepstrum_plot.setMinimumHeight(180)
        self.cepstrum_card = self._add_plot_card(vbox, self.cepstrum_plot)

        # Goertzel Analyzer: exact magnitude at a handful of user-chosen
        # target frequencies, as a small bar chart (a full spectrum trace
        # would be pointless here -- the whole point is looking at just
        # the few frequencies that matter, not the ones between them).
        self.goertzel_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.goertzel_plot.getPlotItem(), "Goertzel Analyzer (target frequencies)", "Frequency", "Magnitude (dB)", xunits="Hz")
        self.goertzel_plot.setYRange(-100, 20, padding=0)
        self.goertzel_plot.setMinimumHeight(180)
        self.goertzel_bar_item = None
        self._rebuild_goertzel_bars()
        self.goertzel_card = self._add_plot_card(vbox, self.goertzel_plot)

        # 3D FFT waterfall: a rotatable OpenGL perspective on the same
        # rolling time x frequency x magnitude history as the 2D
        # spectrogram above -- a different view of the same data, not a
        # separate pipeline. Optional (requires PyOpenGL); degrades to an
        # explanatory placeholder rather than crashing if it's missing or
        # GL context creation fails on this machine.
        self.fft3d_plot = self._build_3d_fft_panel()
        self.fft3d_plot.setMinimumHeight(260)
        # Already a card (or a placeholder in one), so it registers itself
        # rather than going through _add_plot_card.
        self._register_plot_card(self.fft3d_plot)

        # Performance Benchmark: rolling per-stage wall-clock time (ms) for
        # update_frame() itself -- diagnostic for the app's own cost, not
        # the signal. Log Y axis since "Total" and a cheap stage like
        # Goertzel can differ by 1-2 orders of magnitude; a shared linear
        # axis would flatten the cheaper stages to invisible.
        self.perf_plot = pg.PlotWidget(background=PANEL_BG)
        apply_plot_theme(self.perf_plot.getPlotItem(), "Performance Benchmark", "Time (s ago)", "Frame time (ms)")
        self.perf_plot.getPlotItem().setLogMode(x=False, y=True)
        self.perf_curves = {}
        for name in PERF_STAGE_NAMES:
            width = CURVE_WIDTH if name == "Total" else 1.5
            self.perf_curves[name] = self.perf_plot.plot(
                self.noise_time_axis, self.perf_histories[name], pen=pg.mkPen(PERF_STAGE_COLORS[name], width=width), name=name
            )
        self.perf_plot.addLegend(offset=(10, 10))
        self.perf_plot.getPlotItem().enableAutoRange(axis=pg.ViewBox.YAxis)
        self.perf_plot.setXRange(self.noise_time_axis[0], self.noise_time_axis[-1], padding=0)
        self.perf_plot.setMinimumHeight(180)
        self.perf_card = self._add_plot_card(vbox, self.perf_plot)

        # CPU / RAM usage (this process): dual-axis like the Bode plot
        # above, since the two share no common scale (0-100% vs however
        # many MB this process happens to be using).
        self.sysres_plot = pg.PlotWidget(background=PANEL_BG)
        sysres_item = self.sysres_plot.getPlotItem()
        apply_plot_theme(sysres_item, "CPU / RAM Usage (this process)", "Time (s ago)", "CPU (%)")
        sysres_item.getAxis("left").setPen(pg.mkPen(ACCENT_CPU))
        sysres_item.getAxis("left").setTextPen(ACCENT_CPU)
        self.cpu_curve = sysres_item.plot(self.noise_time_axis, self.cpu_history, pen=pg.mkPen(ACCENT_CPU, width=CURVE_WIDTH))
        sysres_item.setYRange(0, 100, padding=0)
        sysres_item.setXRange(self.noise_time_axis[0], self.noise_time_axis[-1], padding=0)
        self.sysres_plot.setMinimumHeight(180)

        self.ram_vb = pg.ViewBox()
        sysres_item.showAxis("right")
        sysres_item.scene().addItem(self.ram_vb)
        sysres_item.getAxis("right").linkToView(self.ram_vb)
        self.ram_vb.setXLink(sysres_item)
        sysres_item.getAxis("right").setLabel("RAM (MB)", color=ACCENT_RAM)
        sysres_item.getAxis("right").setPen(pg.mkPen(ACCENT_RAM))
        sysres_item.getAxis("right").setTextPen(ACCENT_RAM)
        self.ram_vb.enableAutoRange(axis=pg.ViewBox.YAxis)
        self.ram_curve = pg.PlotDataItem(self.noise_time_axis, self.ram_history, pen=pg.mkPen(ACCENT_RAM, width=CURVE_WIDTH))
        self.ram_vb.addItem(self.ram_curve)

        def sync_sysres_views():
            self.ram_vb.setGeometry(sysres_item.vb.sceneBoundingRect())
            self.ram_vb.linkedViewChanged(sysres_item.vb, self.ram_vb.XAxis)

        self._sync_sysres_views = sync_sysres_views  # keep a strong ref alongside the Qt signal connection
        sysres_item.vb.sigResized.connect(sync_sysres_views)
        sync_sysres_views()
        self.sysres_card = self._add_plot_card(vbox, self.sysres_plot)

        # plot(name=...) put both channels in the legend as they were created;
        # this drops the one that is not being drawn.
        self._refresh_trace_labels()
        self._relayout_plots()

        return container

    def _build_3d_fft_panel(self):
        self.fft3d_view = None
        self.fft3d_surface = None
        self.fft3d_colormap = pg.colormap.get("magma")
        if gl is not None:
            try:
                view = gl.GLViewWidget()
                view.setBackgroundColor(PANEL_BG)
                view.setCameraPosition(distance=22, elevation=25, azimuth=-60)

                floor = gl.GLGridItem()
                floor.setSize(10, 10)
                floor.setSpacing(1, 1)
                view.addItem(floor)

                surface = gl.GLSurfacePlotItem(shader="shaded", smooth=True, computeNormals=True)
                view.addItem(surface)

                self.fft3d_view = view
                self.fft3d_surface = surface

                inner = QtWidgets.QWidget()
                inner_layout = QtWidgets.QVBoxLayout(inner)
                inner_layout.setContentsMargins(0, 0, 0, 0)
                inner_layout.setSpacing(2)
                title = QtWidgets.QLabel("3D FFT (waterfall)")
                title.setStyleSheet(f"color: {TEXT_FG}; font-size: 12pt; font-weight: 600; padding: 4px 2px;")
                inner_layout.addWidget(title)
                inner_layout.addWidget(view, 1)
                return self._wrap_plot_card(inner)
            except Exception as exc:
                print(f"3D FFT view unavailable ({exc}); showing fallback message instead.")

        placeholder_label = QtWidgets.QLabel(
            "3D FFT (waterfall) view requires PyOpenGL, which isn't installed\n"
            "(or a usable OpenGL context isn't available on this machine).\n\n"
            "pip install PyOpenGL"
        )
        placeholder_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        set_label_tone(placeholder_label, "hint")
        return self._wrap_plot_card(placeholder_label)

    def _rebuild_goertzel_bars(self):
        """(Re)creates the bar graph item to match self.goertzel_targets --
        called at startup and whenever the target-frequency list itself
        changes (add/remove/edit), not every frame (per-frame updates just
        change bar heights via setOpts)."""
        if self.goertzel_bar_item is not None:
            self.goertzel_plot.removeItem(self.goertzel_bar_item)
            self.goertzel_bar_item = None
        if not self.goertzel_targets:
            return
        targets = np.array(self.goertzel_targets)
        # Bar width: a fraction of the smallest gap between adjacent
        # targets (or, with only one target, a fraction of Nyquist) so
        # closely-spaced targets don't visually merge into one block.
        if len(targets) > 1:
            min_gap = float(np.min(np.diff(targets)))
        else:
            min_gap = self.freq_display_max * 0.1
        width = max(min_gap * 0.5, self.freq_display_max * 0.005)
        self.goertzel_bar_item = pg.BarGraphItem(
            x=targets, height=np.full(len(targets), -100.0), width=width,
            brush=pg.mkBrush(ACCENT_GOERTZEL), pen=pg.mkPen(TEXT_FG, width=1),
        )
        self.goertzel_plot.addItem(self.goertzel_bar_item)

    def _add_delta_cursor_pair(self, plot_widget, x_lo, x_hi):
        """Two draggable vertical lines (pyqtgraph's built-in movable
        InfiniteLine, so dragging needs no custom mouse-event code) at 25%
        and 75% across the given range. Hidden until "Delta cursors" is
        checked. Readout is recomputed on every drag (sigPositionChanged)
        as well as every animation frame, so it tracks both cursor moves
        and incoming live data."""
        span = x_hi - x_lo
        line_a = pg.InfiniteLine(pos=x_lo + span * 0.25, angle=90, movable=True, pen=pg.mkPen(ACCENT_CURSOR_A, width=1.5))
        line_b = pg.InfiniteLine(pos=x_lo + span * 0.75, angle=90, movable=True, pen=pg.mkPen(ACCENT_CURSOR_B, width=1.5))
        for line in (line_a, line_b):
            plot_widget.addItem(line)
            line.setVisible(self.show_cursors)
            line.sigPositionChanged.connect(self._update_cursor_readouts)
        return line_a, line_b

    def _add_crosshair(self, plot_widget, x_unit, y_unit):
        vline = pg.InfiniteLine(angle=90, pen=pg.mkPen("#4b5563", width=1))
        hline = pg.InfiniteLine(angle=0, pen=pg.mkPen("#4b5563", width=1))
        label = pg.TextItem(color=TEXT_FG, anchor=(0, 1))
        plot_widget.addItem(vline, ignoreBounds=True)
        plot_widget.addItem(hline, ignoreBounds=True)
        plot_widget.addItem(label)
        vline.hide()
        hline.hide()
        label.hide()

        def on_move(pos):
            plot_item = plot_widget.getPlotItem()
            if not plot_item.sceneBoundingRect().contains(pos):
                vline.hide()
                hline.hide()
                label.hide()
                return
            mouse_pt = plot_item.vb.mapSceneToView(pos)
            x, y = mouse_pt.x(), mouse_pt.y()
            vline.setPos(x)
            hline.setPos(y)
            label.setPos(x, y)
            # x is in the ViewBox's own coordinate system, which is log10(Hz)
            # when the log axis is on -- convert back to Hz for the readout.
            display_x = (10 ** x) if getattr(self, "log_freq_axis", False) else x
            label.setText(f"{display_x:.1f} {x_unit}, {y:.1f} {y_unit}")
            vline.show()
            hline.show()
            label.show()

        plot_widget.scene().sigMouseMoved.connect(on_move)

    # -- Control callbacks ------------------------------------------------

    def _on_window_change(self, text):
        self.window_name = text
        self._recompute_window()

    def _on_averaging_change(self, value):
        self.spectrum_alpha = 1.0 - value / 100.0
        self.averaging_label.setText(f"Averaging: {value}%")

    @guard
    def _on_log_axis_toggle(self, checked):
        # A cursor's raw .value() lives in the ViewBox's own coordinate
        # system, which flips between Hz and log10(Hz) here -- read the
        # physical frequencies under the OLD mode first, then reposition
        # the lines in the new mode so they keep pointing at the same spot.
        #
        # Signals are blocked while repositioning: setValue() on cursor A
        # fires sigPositionChanged immediately, which would otherwise run
        # _update_cursor_readouts() while cursor B still holds its OLD
        # (now-wrong-interpretation) coordinate -- e.g. reading a leftover
        # linear value like 1500 as if it were log10(Hz) tries 10**1500.
        fa = self._axis_x_to_freq(self.freq_cursor_a.value())
        fb = self._axis_x_to_freq(self.freq_cursor_b.value())
        self.log_freq_axis = checked
        self._apply_freq_axis_mode()
        self.freq_cursor_a.blockSignals(True)
        self.freq_cursor_b.blockSignals(True)
        self.freq_cursor_a.setValue(self._freq_to_axis_x(fa))
        self.freq_cursor_b.setValue(self._freq_to_axis_x(fb))
        self.freq_cursor_a.blockSignals(False)
        self.freq_cursor_b.blockSignals(False)
        self._update_cursor_readouts()

    def _on_peak_hold_toggle(self, checked):
        self.show_peak_hold = checked
        self.peak_hold_curve.setVisible(checked)

    def _on_peak_hold_reset(self):
        self.peak_hold[:] = -100.0

    def _on_dsp_lab_toggle(self, checked):
        self.dsp_lab_mode = checked
        self.raw_signal_card.setVisible(checked)
        self.windowed_signal_card.setVisible(checked)
        self.pipeline_section.setVisible(checked)
        self.time_plot.getPlotItem().setTitle(
            "2. Time domain (DC removed)" if checked else "Time domain", color=TEXT_FG, size="12pt"
        )

    def _on_duty_cycle_toggle(self, checked):
        self.duty_cycle_mode = checked
        self.duty_cycle_section.setVisible(checked)

    def _on_drift_metric_change(self, metric):
        self.drift_metric = metric
        self.drift_plot.getPlotItem().setTitle(f"Drift Analysis: {metric}", color=TEXT_FG, size="12pt")
        self.drift_plot.getPlotItem().setLabel("left", DRIFT_UNITS[metric], color=GRID_FG)
        self.drift_curve.setData(self.noise_time_axis, self.drift_histories[metric])

    def _on_goertzel_targets_change(self):
        self.goertzel_targets_text = self.goertzel_freqs_edit.text()
        new_targets = parse_goertzel_targets(self.goertzel_targets_text, self.fs)
        if new_targets != self.goertzel_targets:
            self.goertzel_targets = new_targets
            self._rebuild_goertzel_bars()

    def _on_trigger_mode_change(self, text):
        self.trigger_mode = text
        self.trigger_armed = True
        self._trigger_still_needed = None
        self.scope_capture = None
        self._update_trigger_controls_enabled()
        self._update_trigger_status_label()

    def _on_trigger_edge_change(self, text):
        self.trigger_edge = text
        self._trigger_still_needed = None
        self._update_trigger_status_label()

    def _on_trigger_level_change(self, value):
        self.trigger_level = value / 100.0
        self.trigger_level_label.setText(f"Level: {self.trigger_level:.2f}")
        self._trigger_still_needed = None
        self.trigger_level_line.blockSignals(True)
        self.trigger_level_line.setValue(self.trigger_level)
        self.trigger_level_line.blockSignals(False)
        self._update_trigger_status_label()

    def _on_trigger_level_line_moved(self):
        value = float(self.trigger_level_line.value())
        self.trigger_level = value
        self.trigger_level_label.setText(f"Level: {value:.2f}")
        self._trigger_still_needed = None
        self.trigger_level_slider.blockSignals(True)
        self.trigger_level_slider.setValue(int(round(value * 100)))
        self.trigger_level_slider.blockSignals(False)
        self._update_trigger_status_label()

    def _on_trigger_pretrigger_change(self, value):
        self.trigger_pretrigger_pct = float(value)
        self.trigger_pretrigger_label.setText(f"Pre-trigger: {value:.0f}%")
        self._trigger_still_needed = None
        self.trigger_position_marker.blockSignals(True)
        self.trigger_position_marker.setValue((value / 100.0) * (self.window_size / self.fs))
        self.trigger_position_marker.blockSignals(False)
        self._update_trigger_status_label()

    def _on_trigger_position_marker_moved(self):
        window_duration = self.window_size / self.fs
        frac = min(max(float(self.trigger_position_marker.value()) / window_duration, 0.0), 1.0)
        pct = frac * 100.0
        self.trigger_pretrigger_pct = pct
        self.trigger_pretrigger_label.setText(f"Pre-trigger: {pct:.0f}%")
        self._trigger_still_needed = None
        self.trigger_pretrigger_slider.blockSignals(True)
        self.trigger_pretrigger_slider.setValue(int(round(pct)))
        self.trigger_pretrigger_slider.blockSignals(False)
        self._update_trigger_status_label()

    def _on_trigger_arm_click(self):
        self.trigger_armed = True
        self._trigger_still_needed = None
        self._update_trigger_status_label()

    def _update_trigger_controls_enabled(self):
        enabled = self.trigger_mode != "Free Run"
        for w in (self.trigger_edge_combo, self.trigger_level_slider, self.trigger_pretrigger_slider):
            w.setEnabled(enabled)
        self.trigger_arm_button.setEnabled(self.trigger_mode == "Single")
        self.trigger_level_line.setVisible(enabled)
        self.trigger_position_marker.setVisible(enabled)
        if not enabled:
            self.trigger_status_label.setText("")

    def _finalize_trigger_capture(self, display_buffer):
        self.scope_capture = display_buffer.copy()
        self._trigger_still_needed = None
        if self.trigger_mode == "Single":
            self.trigger_armed = False
        self._update_trigger_status_label()

    def _update_trigger_status_label(self):
        """Called only on actual state transitions (mode/edge/level/arm
        changes, and from _update_trigger when armed/filling/captured
        changes) rather than every frame -- the text is otherwise unchanged
        30x/sec while a trigger sits idle in one state."""
        if self.trigger_mode == "Free Run":
            return
        if not self.trigger_armed:
            self.trigger_status_label.setText("Captured (frozen) -- click Arm Single to continue")
        elif self._trigger_still_needed is not None:
            self.trigger_status_label.setText("Triggered -- filling post-trigger buffer...")
        else:
            self.trigger_status_label.setText(
                f"Armed -- waiting for {self.trigger_edge.lower()} edge at {self.trigger_level:.2f}"
            )

    def _update_trigger(self, display_buffer, n_new):
        """Oscilloscope-style trigger for the Time domain plot only (see the
        comment on self.trigger_mode in __init__ for why FFT/analysis don't
        freeze too).

        Free Run: passes the live buffer straight through.
        Normal/Single: waits for a level-crossing edge in the newly arrived
        samples, then lets the buffer's natural scroll carry that sample to
        the desired horizontal (pre-trigger%) position before snapshotting
        -- since self.buffer already always holds exactly the last
        window_size samples, waiting for exactly
        `window_size * (1 - pretrigger%)` more samples to arrive after the
        edge is detected does this with no extra history buffer needed.
        Normal re-arms immediately after each capture (continuous
        retriggering, holding the previous capture steady in the meantime,
        like a real scope); Single freezes until re-armed via the button.
        """
        if self.trigger_mode == "Free Run":
            return display_buffer

        if n_new == 0:
            return self.scope_capture if self.scope_capture is not None else display_buffer

        if self.trigger_armed:
            if self._trigger_still_needed is None:
                tail = display_buffer[-n_new:]
                level = self.trigger_level
                # Boundary transition (previous frame's last sample -> this
                # frame's first new sample) is checked as a scalar rather
                # than folded into one array via np.concatenate -- tail[:-1]/
                # tail[1:] below are zero-copy views, so this avoids any
                # per-frame allocation in the common (no trigger yet) case.
                if self.trigger_edge == "Rising":
                    boundary_cross = self._trigger_prev_sample < level <= tail[0]
                    interior = np.flatnonzero((tail[:-1] < level) & (tail[1:] >= level))
                else:
                    boundary_cross = self._trigger_prev_sample > level >= tail[0]
                    interior = np.flatnonzero((tail[:-1] > level) & (tail[1:] <= level))
                if boundary_cross:
                    local_idx = 0
                elif len(interior):
                    local_idx = int(interior[0]) + 1  # +1: interior[j] flags the transition landing on tail[j+1]
                else:
                    local_idx = None
                if local_idx is not None:
                    crossing_buffer_idx = self.window_size - n_new + local_idx
                    samples_after_in_buffer = (self.window_size - 1) - crossing_buffer_idx
                    target_post = int(round(self.window_size * (1 - self.trigger_pretrigger_pct / 100.0)))
                    still_needed = target_post - samples_after_in_buffer
                    if still_needed <= 0:
                        self._finalize_trigger_capture(display_buffer)
                    else:
                        self._trigger_still_needed = still_needed
                        self._update_trigger_status_label()
            else:
                self._trigger_still_needed -= n_new
                if self._trigger_still_needed <= 0:
                    self._finalize_trigger_capture(display_buffer)

        self._trigger_prev_sample = float(display_buffer[-1])
        return self.scope_capture if self.scope_capture is not None else display_buffer

    def _on_cursors_toggle(self, checked):
        self.show_cursors = checked
        for line in (self.time_cursor_a, self.time_cursor_b, self.freq_cursor_a, self.freq_cursor_b):
            line.setVisible(checked)
        if checked:
            self._update_cursor_readouts()
        else:
            self.cursor_label.setText("—")

    @guard
    def _update_cursor_readouts(self):
        if not self.show_cursors:
            return

        ta = float(self.time_cursor_a.value())
        tb = float(self.time_cursor_b.value())
        va = float(np.interp(ta, self.time_curve.xData, self.time_curve.yData))
        vb = float(np.interp(tb, self.time_curve.xData, self.time_curve.yData))
        dt = tb - ta
        dv = vb - va
        dt_freq = (1.0 / abs(dt)) if dt != 0 else float("inf")
        unit = "V" if self.live else ""

        # freq_curve.xData is always plain Hz (pyqtgraph's log transform is
        # applied lazily at render time, not stored back into the curve),
        # so interpolation needs the converted-back linear frequency here
        # even though the cursor's own .value() may be in log10(Hz).
        fa = self._axis_x_to_freq(self.freq_cursor_a.value())
        fb = self._axis_x_to_freq(self.freq_cursor_b.value())
        dba = float(np.interp(fa, self.freq_curve.xData, self.freq_curve.yData))
        dbb = float(np.interp(fb, self.freq_curve.xData, self.freq_curve.yData))

        self.cursor_label.setText(
            "\n".join([
                "Time domain",
                f"A:  {ta * 1000:9.3f} ms  {va:7.3f} {unit}",
                f"B:  {tb * 1000:9.3f} ms  {vb:7.3f} {unit}",
                f"dT: {dt * 1000:9.3f} ms  (~{dt_freq:.1f} Hz)",
                f"dV: {dv:7.3f} {unit}",
                "",
                "Frequency domain",
                f"A:  {fa:9.2f} Hz  {dba:6.1f} dB",
                f"B:  {fb:9.2f} Hz  {dbb:6.1f} dB",
                f"df: {fb - fa:9.2f} Hz",
                f"dDB: {dbb - dba:6.1f} dB",
            ])
        )

    def _on_wave_change(self, text):
        self.wave = text

    def _on_freq_change(self, value):
        self.freq = float(value)
        self.freq2 = self.freq * 3
        self.freq_label.setText(f"Frequency: {value} Hz")

    def _on_noise_change(self, value):
        self.noise = value / 100.0
        self.noise_label.setText(f"Noise: {self.noise:.2f}")

    def _on_save_click(self):
        if self.last_snapshot is None:
            return
        fname = save_snapshot_csv(**self.last_snapshot)
        self.save_status_label.setText(f"Saved {fname}")

    def _on_export_click(self):
        fmt = self.export_format_combo.currentText()
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            if fmt == "PNG":
                fname = f"fft_export_{timestamp}.png"
                self.plots_container.grab().save(fname, "PNG")
            elif fmt == "SVG":
                fname = f"fft_export_{timestamp}.svg"
                size = self.plots_container.size()
                generator = QtSvg.QSvgGenerator()
                generator.setFileName(fname)
                generator.setSize(size)
                generator.setViewBox(QtCore.QRect(0, 0, size.width(), size.height()))
                generator.setTitle("FFT Test Bench Export")
                painter = QtGui.QPainter(generator)
                self.plots_container.render(painter)
                painter.end()
            else:  # "PDF report"
                fname = f"fft_report_{timestamp}.pdf"
                self._export_pdf_report(fname)
        except Exception as exc:
            set_label_tone(self.export_status_label, "error")
            self.export_status_label.setText(f"Export failed: {exc}")
            return
        self.export_status_label.setStyleSheet(f"color: {ACCENT_OK};")
        self.export_status_label.setText(f"Saved {fname}")

    def _export_pdf_report(self, fname):
        """Page 1: a text summary of every readings section (a genuine
        report, not just a picture of the numbers). Page 2: the plots,
        scaled to fill the page width."""
        writer = QtGui.QPdfWriter(fname)
        writer.setPageSize(QtGui.QPageSize(QtGui.QPageSize.PageSizeId.A4))
        writer.setResolution(150)
        painter = QtGui.QPainter(writer)
        page_rect = writer.pageLayout().paintRectPixels(writer.resolution())
        margin = 40
        x = page_rect.left() + margin
        y = page_rect.top() + margin

        painter.setFont(QtGui.QFont("Sans Serif", 16, QtGui.QFont.Weight.Bold))
        painter.drawText(x, y, "FFT Test Bench Report")
        y += 24
        painter.setFont(QtGui.QFont("Sans Serif", 9))
        mode = f"Live ADC ({self.reader is not None and 'connected' or 'n/a'})" if self.live else "Synthetic signal"
        painter.drawText(x, y, f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  --  {mode}  --  fs={self.fs:.0f} Hz")
        y += 30

        body_font = QtGui.QFont("Consolas", 10)
        header_font = QtGui.QFont("Sans Serif", 12, QtGui.QFont.Weight.Bold)
        for title, label in (
            ("Signal", self.signal_label),
            ("Harmonics", self.harmonics_label),
            ("Signal Quality", self.quality_label),
            ("Noise Analysis", self.noise_analysis_label),
        ):
            painter.setFont(header_font)
            painter.drawText(x, y, title)
            y += 20
            painter.setFont(body_font)
            for line in label.text().splitlines():
                painter.drawText(x, y, line)
                y += 16
            y += 14

        writer.newPage()
        pixmap = self.plots_container.grab()
        scaled = pixmap.scaledToWidth(page_rect.width(), QtCore.Qt.TransformationMode.SmoothTransformation)
        painter.drawPixmap(page_rect.left(), page_rect.top(), scaled)
        painter.end()

    @guard
    def _on_connect_click(self):
        """Opens the same GUI port picker `--serial` (with no port given)
        shows at startup, but reachable from an already-running window --
        so a synthetic-mode session can connect to hardware, or a live
        one can switch boards/ports, without restarting the app.

        On success, builds a brand-new FFTBenchWindow in live mode (the
        exact same construction path main() uses) rather than mutating
        this one in place: window_size/fs-derived state (self.freqs,
        spectrogram history sizing, the quefrency axis, ...) is only ever
        computed once, in __init__, and re-deriving all of it correctly
        here would just be duplicating that logic with more risk of
        drifting out of sync. This window's closeEvent() stops its own
        reader (if it had one) and unregisters itself from _window_refs.
        """
        dialog = SerialPortDialog(self.args.baud, parent=self)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        reader, port_label = dialog.reader, dialog.port
        fs = float(reader.sample_rate)
        new_window = FFTBenchWindow(self.args, True, reader, port_label, fs)
        _window_refs.append(new_window)
        new_window.show()
        self.close()

    def _on_pause_click(self):
        self.paused = not self.paused
        if self.paused:
            self.pause_button.setText("Resume  (Space)")
            self.pause_button.setStyleSheet(f"background: {ACCENT_FREQ}; border-color: {ACCENT_FREQ}; color: #111; font-weight: 600;")
            self.fps_label.setText("PAUSED")
        else:
            self.pause_button.setText("Pause  (Space)")
            self.pause_button.setStyleSheet("")
            self.last_frame_time = None  # don't count the paused interval as a slow frame

    # -- Frame update -------------------------------------------------------

    def update_frame(self):
        """Guarded entry point for the render timer.

        Everything the frame actually does is in _update_frame_inner(); this
        exists so a fault there cannot abort the process, and so a fault that
        repeats every frame reports once rather than thirty times a second.
        """
        frame_started = time.perf_counter()
        try:
            self._update_frame_inner()
        except Exception as exc:
            log_exception("update_frame failed")
            msg = self._render_errors.record(exc)
            if msg:
                self.report_ui_error(f"Display update failed — {msg}")
            if self._render_errors.should_stop() and not self._render_stopped:
                # A fault this persistent will not fix itself, and re-running
                # the broken path 30x a second buries the log and pins a core.
                # Freeze the display instead: the window, its controls and the
                # already-captured data stay usable.
                #
                # Latched, because should_stop() stays true once tripped and an
                # unlatched report would replace the rate limiting it exists to
                # provide with one message per frame.
                self._render_stopped = True
                self.timer.stop()
                self.report_ui_error(
                    "Display updates stopped after repeated errors. The captured "
                    "data and controls still work; see the log for details."
                    + (f" ({log_path()})" if log_path() else ""))
        else:
            self._render_errors.ok()
            self._render_stopped = False
            if self._error_banner.isVisible() and self._error_is_render:
                self._clear_ui_error()
        self._adapt_frame_interval((time.perf_counter() - frame_started) * 1000.0)
        self._refresh_status_bar()

    def _refresh_status_bar(self):
        """Keep the status line truthful. Called after anything that changes
        the source, the rate, or whether frames are being drawn."""
        # Called from _build_ui() as well as from the render loop, so it runs
        # before the timer and some state exist. Everything it touches has to
        # be optional rather than assumed.
        if not hasattr(self, "_status_source"):
            return
        if self.live:
            ch = "Ch1 ADS8681" if self.source_channel == 0 else "Ch2 STM32 ADC"
            src = f"{self.port_label}  ·  {ch}"
            if self.calibration.enabled and not self.calibration.get(
                    self.source_channel).is_identity:
                src += "  ·  calibrated"
        else:
            src = "Synthetic signal (no hardware)"
        self._status_source.setText(src)
        rate_text = (f"·  {self.fs:,.0f} Sa/s  ·  "
                     f"{self.window_size:,}-pt {self.window_name}")
        if self._current_interval_ms > self._requested_interval_ms * 1.5:
            rate_text += f"  ·  display {1000.0 / self._current_interval_ms:.0f} fps"
        self._status_rate.setText(rate_text)

        timer = getattr(self, "timer", None)
        if getattr(self, "_report_worker", None) is not None:
            state, tone = "REPORT…", "busy"
        elif timer is not None and not timer.isActive():
            state, tone = "STOPPED", "stopped"
        elif self.paused:
            state, tone = "PAUSED", "paused"
        elif self.live and self.reader is not None and not self.reader.is_healthy():
            state, tone = "NO DATA", "nodata"
        else:
            state, tone = "LIVE", "live"
        self._status_state.setText(state)
        if self._status_state.property("state") != tone:
            # Qt resolves property selectors once and caches the result, so a
            # changed property needs an explicit re-polish to take effect.
            self._status_state.setProperty("state", tone)
            self._status_state.style().unpolish(self._status_state)
            self._status_state.style().polish(self._status_state)

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------
    def _apply_theme(self, name):
        """Swap the palette live, including every already-drawn plot item.

        Rather than have each of the ~50 plot construction sites register which
        accent it used, this maps OLD colour -> NEW colour and walks the items,
        recolouring anything drawn in a colour the old theme defined. Items in
        colours no theme owns are left alone.
        """
        if name not in THEMES or name == self.theme_name:
            return
        mapping = theme_color_map(self.theme_name, name)
        self.theme_name = name
        set_theme(name)

        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.setStyleSheet(build_stylesheet())

        for item in self._iter_plot_items():
            try:
                item.getViewBox().setBackgroundColor(PANEL_BG)
            except Exception:
                pass
            title = item.titleLabel.text if hasattr(item, "titleLabel") else None
            if title:
                item.setTitle(title, color=TEXT_FG, size="12pt")
            for side in ("bottom", "left", "right", "top"):
                ax = item.getAxis(side)
                if ax is None:
                    continue
                ax.setTextPen(GRID_FG)
                ax.setPen(GRID_FG)
                style_axis_numbers(ax, self.axis_number_mode)
            self._recolour_items(item, mapping)

        # Plot widgets paint their own background behind the ViewBox.
        for name_ in dir(self):
            if not name_.endswith("_plot"):
                continue
            widget = getattr(self, name_, None)
            if isinstance(widget, pg.PlotWidget):
                try:
                    widget.setBackground(PANEL_BG)
                except Exception:
                    pass

        # The theme is reachable from both the sidebar combo and the View
        # menu; whichever was used, both have to end up showing the same thing.
        for theme_name, action in getattr(self, "_theme_actions", {}).items():
            action.setChecked(theme_name == name)

        self._refresh_status_bar()
        self._refresh_trace_labels()
        log_info("theme changed to %s", name)

    @staticmethod
    def _recolour_items(plot_item, mapping):
        """Re-pen every child drawn in a colour the previous theme defined."""
        def remap(colour):
            if colour is None:
                return None
            try:
                key = pg.mkColor(colour).name().lower()
            except Exception:
                return None
            return mapping.get(key)

        for child in plot_item.listDataItems() + list(plot_item.items):
            pen = getattr(child, "opts", {}).get("pen") if hasattr(child, "opts") else None
            if pen is not None:
                try:
                    new = remap(pg.mkPen(pen).color())
                except Exception:
                    new = None
                if new:
                    width = pg.mkPen(pen).widthF() or CURVE_WIDTH
                    child.setPen(pg.mkPen(new, width=width))
            if isinstance(child, pg.BarGraphItem):
                opts = child.opts
                changed = {}
                for key in ("brush", "pen"):
                    try:
                        cur = pg.mkColor(opts.get(key)).name().lower()
                    except Exception:
                        continue
                    if cur in mapping:
                        changed[key] = mapping[cur]
                if changed:
                    child.setOpts(**changed)
                continue

            brush = getattr(child, "opts", {}).get("brush") if hasattr(child, "opts") else None
            if brush is not None:
                try:
                    new = remap(pg.mkBrush(brush).color())
                except Exception:
                    new = None
                if new and hasattr(child, "setBrush"):
                    child.setBrush(pg.mkBrush(new))

    @guard
    def _on_theme_change(self, *_):
        self._apply_theme(self.theme_combo.currentText())

    def _adapt_frame_interval(self, cost_ms):
        """Pace the render timer to what a frame actually costs.

        Targets spending at most ~60% of each interval inside update_frame, so
        the remaining time is available for scrolling, clicks and repaints. A
        heavily-loaded display then runs at a lower frame rate instead of
        making the whole window unresponsive -- which is the trade a user
        wants, since an unresponsive window cannot be reconfigured to be
        lighter.

        Smoothed, because reacting to one slow frame would make the rate
        oscillate visibly.
        """
        self._frame_cost_ms = 0.8 * self._frame_cost_ms + 0.2 * cost_ms
        wanted = max(self._requested_interval_ms, int(self._frame_cost_ms / 0.6))
        wanted = min(wanted, 500)      # never slower than 2 fps; that reads as frozen
        # Only re-arm on a real change: setInterval() restarts the timer.
        if abs(wanted - self._current_interval_ms) >= max(
                5, self._current_interval_ms * 0.25):
            self._current_interval_ms = wanted
            self.timer.setInterval(wanted)

    def report_ui_error(self, message, render=True):
        """Show a non-fatal problem in the window instead of a modal.

        A dialog interrupts; a banner informs and lets the user keep working,
        which is the right trade for something the app has already recovered
        from.
        """
        self._error_is_render = render
        self._error_banner.setText(message)
        self._error_banner.setVisible(True)

    def _clear_ui_error(self):
        self._error_banner.clear()
        self._error_banner.setVisible(False)

    def _update_frame_inner(self):
        if self.paused:
            if self.live and self.reader is not None:
                # Keep draining BOTH channels so they don't grow unbounded
                # while frozen -- the samples are discarded, not displayed.
                for q in self._channel_queues():
                    if q is not None:
                        clear_queue(q)
            return

        now = time.perf_counter()
        if self.last_frame_time is not None:
            dt = now - self.last_frame_time
            if dt > 0:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
        self.last_frame_time = now

        perf_t0 = time.perf_counter()

        if self.live:
            new_samples = []
            selected_q, other_q = self._channel_queues()
            if selected_q is not None:    # None while disconnected/reconnecting
                # Bounded drain. Draining without a limit means one frame pays
                # for however deep the queue happens to be -- measured at
                # 1,756 ms for a 900k backlog, which locks the window solid and
                # lets the backlog grow further. Only the newest window_size
                # samples can be displayed, so this is the most that can
                # possibly matter.
                budget = max(self.window_size, self.samples_per_frame * 4)
                try:
                    for _ in range(budget):
                        new_samples.append(selected_q.get_nowait())
                except queue.Empty:
                    pass
                else:
                    # Still more waiting: we are behind. Drop the remainder in
                    # one operation rather than carrying it into the next frame
                    # -- and via clear_queue(), because draining it one item at
                    # a time costs as much as not capping the drain at all.
                    self._backlog_dropped += clear_queue(selected_q)
                # The other channel must be drained regardless -- the reader
                # thread fills both, so leaving one unread grows it without
                # bound. When "Plot both" is on we keep the samples for the
                # overlay trace; otherwise they are simply discarded.
                if other_q is not None:
                    other_samples = []
                    try:
                        for _ in range(budget):
                            other_samples.append(other_q.get_nowait())
                    except queue.Empty:
                        pass
                    else:
                        clear_queue(other_q)
                    if self.show_both and other_samples:
                        k = min(len(other_samples), self.window_size)
                        other_ch = 1 - self.source_channel
                        self.buffer_other[:-k] = self.buffer_other[k:]
                        self.buffer_other[-k:] = self.calibration.apply(
                            other_ch, other_samples[-k:])
            n_new = min(len(new_samples), self.window_size)
            # Correct here, at the single point samples enter the pipeline, so
            # the trace, the FFT, every metric and the report all agree. Doing
            # it per-consumer would guarantee they eventually disagree.
            new = (self.calibration.apply(self.source_channel, new_samples[-n_new:])
                   if n_new else None)
        else:
            # Clamped like the live branch above: with a small --window and a
            # high --samplerate, samples_per_frame (fs/fps) can exceed the
            # buffer, and the shift below would then raise a broadcast error
            # on the very first frame.
            n_new = min(self.samples_per_frame, self.window_size)
            new = generate_chunk(
                self.wave, self.n, n_new, self.fs,
                self.freq, self.freq2, self.args.sweep_period, self.noise,
            )

        # Filter before the buffer, so the FFT, the time trace and every
        # derived metric all see the same filtered signal. StreamFilter keeps
        # its own overlap state, so chunk boundaries introduce no discontinuity.
        if new is not None and n_new > 0 and self.stream_filter.active:
            new = self.stream_filter.process(new)

        if new is not None and n_new > 0:
            self.buffer[:-n_new] = self.buffer[n_new:]
            self.buffer[-n_new:] = new
            self.n += n_new

        # Live signals ride on a DC bias (e.g. a 1.65 V mid-supply front
        # end), which would otherwise dominate the display and leak into
        # nearby FFT bins through the Hann window's sidelobes. Removing the
        # window's mean AC-couples it in software.
        dc_bias = self.buffer.mean()
        display_buffer = self.buffer - dc_bias if self.live else self.buffer
        scope_trace = self._update_trigger(display_buffer, n_new)
        self.time_curve.setData(self.t_axis, scope_trace)

        if self.show_both:
            # Same AC-coupling as the primary trace so the two are directly
            # comparable rather than sitting at different DC offsets (ch2 is
            # unipolar 0-3.3 V and would otherwise float far above ch1).
            other = self.buffer_other
            self.time_curve_b.setData(self.t_axis, other - other.mean() if self.live else other)

        windowed_signal = display_buffer * self.window_func
        if self.dsp_lab_mode:
            self.raw_signal_curve.setData(self.t_axis, self.buffer)
            self.windowed_signal_curve.setData(self.t_axis, windowed_signal)

        spectrum = np.fft.rfft(windowed_signal)
        mag_instant = np.abs(spectrum) * self.mag_scale
        power_instant = mag_instant ** 2
        if self.power_avg is None:
            self.power_avg = power_instant
        else:
            self.power_avg += self.spectrum_alpha * (power_instant - self.power_avg)
        mag = np.sqrt(self.power_avg)
        db = 20 * np.log10(mag + 1e-12)
        if self.log_freq_axis:
            # log10(0) is undefined -- the DC bin can't be plotted on a log
            # axis, so drop it here (it was never meaningful to look at
            # anyway once the DC bias is already removed above).
            self.freq_curve.setData(self.freqs[1:], db[1:])
        else:
            self.freq_curve.setData(self.freqs, db)

        if self.show_both:
            # Independent averaging state, so both traces smooth identically
            # instead of one lagging the other.
            other = self.buffer_other
            other_windowed = (other - other.mean() if self.live else other) * self.window_func
            power_b = (np.abs(np.fft.rfft(other_windowed)) * self.mag_scale) ** 2
            if self.power_avg_b is None or self.power_avg_b.shape != power_b.shape:
                self.power_avg_b = power_b
            else:
                self.power_avg_b += self.spectrum_alpha * (power_b - self.power_avg_b)
            db_b = 20 * np.log10(np.sqrt(self.power_avg_b) + 1e-12)
            if self.log_freq_axis:
                self.freq_curve_b.setData(self.freqs[1:], db_b[1:])
            else:
                self.freq_curve_b.setData(self.freqs, db_b)

        np.maximum(self.peak_hold, db, out=self.peak_hold)
        if self.show_peak_hold:
            if self.log_freq_axis:
                self.peak_hold_curve.setData(self.freqs[1:], self.peak_hold[1:])
            else:
                self.peak_hold_curve.setData(self.freqs, self.peak_hold)

        self._update_cursor_readouts()

        perf_t_fft = time.perf_counter()

        peak_freq, peak_db, peak_idx = find_peak(db, self.window_size, self.fs)
        # Located once, up to Nyquist: the on-screen Harmonics panel only
        # ever shows the 2nd-5th (`harmonics` below), but THD and the
        # noise-floor exclusion mask further down both need the complete
        # set to be accurate -- reusing this one search avoids paying for
        # find_harmonics twice per frame just to get two different slices
        # of the same underlying search.
        all_harmonics = find_harmonics(db, peak_idx, self.window_size, self.fs, max_harmonic=60)
        harmonics = {h: all_harmonics[h] for h in range(2, 6) if h in all_harmonics}
        harmonic_indices = [h[2] for h in all_harmonics.values()]
        snr_db, noise_floor_db = compute_snr(mag, peak_idx, harmonic_indices)

        # Raw phase is essentially random noise for bins that aren't
        # meaningfully above the noise floor; blank those out (NaN, which
        # pyqtgraph renders as a gap) rather than plotting a scribble.
        phase_deg = np.degrees(np.angle(spectrum))
        phase_deg = np.where(db >= noise_floor_db + 10.0, phase_deg, np.nan)
        if self.log_freq_axis:
            self.phase_curve.setData(self.freqs[1:], phase_deg[1:])
        else:
            self.phase_curve.setData(self.freqs, phase_deg)

        self.bode_mag_curve.setData(self.freqs, db)
        self.bode_phase_curve.setData(self.freqs, phase_deg)

        thd_percent, _thd_db = compute_thd(mag, peak_idx, all_harmonics)
        second_peak = find_second_peak(db, peak_idx, self.window_size, self.fs)
        sfdr_db = compute_sfdr(db, peak_idx, self.window_size, self.fs)
        amplitude_pp, rms, crest_factor = compute_time_domain_stats(display_buffer)
        sinad_db = compute_sinad(mag, peak_idx)
        enob = compute_enob(sinad_db)
        duty_cycle = compute_duty_cycle(display_buffer)
        waveform_shape = classify_waveform(mag, peak_idx, harmonics, noise_floor_db, crest_factor)

        # "Pure noise" mask for the Noise Analysis panel: DC, the
        # fundamental, and every harmonic up to Nyquist excluded (not just
        # the 5 shown in the Harmonics panel -- verified this matters: a
        # square wave's real harmonics extend well past the 5th and were
        # otherwise counted as "noise"). Even so, a harmonic-rich signal
        # (square/sawtooth/PWM) will still read a genuinely elevated noise
        # level here: its fast edges leak real broadband energy into every
        # bin, not just at the harmonics -- verified this is real signal
        # leakage, not a bug (a pure sine + known noise recovers the
        # correct value; window-function choice doesn't reduce it, ruling
        # out ordinary sidelobe leakage as the cause). These readings are
        # most trustworthy for sinusoidal or genuinely noise-like signals.
        noise_mask = np.ones(len(mag), dtype=bool)
        noise_mask[0] = False
        lo, hi = max(0, peak_idx - 2), min(len(mag), peak_idx + 2 + 1)
        noise_mask[lo:hi] = False
        for _h, (_h_freq, _h_db, h_idx) in all_harmonics.items():
            lo, hi = max(0, h_idx - 2), min(len(mag), h_idx + 2 + 1)
            noise_mask[lo:hi] = False
        rms_noise, noise_density, integrated_noise = compute_noise_metrics(
            self.power_avg, self.mag_scale, self.window_func, self.window_size, self.fs, noise_mask
        )
        self.peak_marker.setData([self._freq_to_axis_x(peak_freq)], [peak_db])
        if second_peak is not None:
            self.second_peak_marker.setData([self._freq_to_axis_x(second_peak[0])], [second_peak[1]])
        else:
            self.second_peak_marker.setData([], [])

        unit = "V" if self.live else ""
        self.fps_label.setText(f"{self.fps:.1f} FPS")
        self._update_link_status()

        if second_peak is not None:
            second_freq, second_db, _idx = second_peak
            second_line = f"2nd peak:  {second_freq:8.2f} Hz ({second_db:6.1f} dB)"
        else:
            second_line = "2nd peak:  n/a"

        self.signal_label.setText(
            "\n".join([
                f"Shape:     {waveform_shape}",
                f"Peak:      {peak_freq:8.2f} Hz ({peak_db:6.1f} dB)",
                second_line,
                f"DC bias:   {dc_bias:7.3f} {unit}",
                f"Amplitude: {amplitude_pp:7.3f} {unit}pp",
                f"RMS:       {rms:7.3f} {unit}",
                f"Crest fac: {crest_factor:7.2f}",
                f"Duty cyc:  {duty_cycle:6.2f} %",
            ])
        )

        harmonic_lines = []
        for h in range(2, 6):
            result = harmonics.get(h)
            ordinal = {2: "2nd", 3: "3rd", 4: "4th", 5: "5th"}[h]
            if result is not None:
                h_freq, h_db, _idx = result
                harmonic_lines.append(f"{ordinal}: {h_freq:8.2f} Hz ({h_db:6.1f} dB)")
            else:
                harmonic_lines.append(f"{ordinal}: n/a")
        self.harmonics_label.setText("\n".join(harmonic_lines))

        thd_line = f"THD:   {thd_percent:6.2f} %" if thd_percent is not None else "THD:   n/a (fundamental too high -- harmonics exceed Nyquist)"
        self.quality_label.setText(
            "\n".join([
                f"SNR:   {snr_db:6.1f} dB",
                f"SINAD: {sinad_db:6.1f} dB",
                f"ENOB:  {enob:6.2f} bits",
                thd_line,
                f"SFDR:  {sfdr_db:6.1f} dB",
            ])
        )

        self.noise_analysis_label.setText(
            "\n".join([
                f"RMS noise:  {rms_noise:9.5f} {unit}",
                f"Density:    {format_density(noise_density)}",
                f"Integrated: {integrated_noise:9.5f} {unit}",
            ])
        )

        if self.dsp_lab_mode:
            raw_vpp = float(self.buffer.max() - self.buffer.min())
            windowed_vpp = float(windowed_signal.max() - windowed_signal.min())
            coherent_gain = float(np.sum(self.window_func) / self.window_size)
            pipeline_thd = f"{thd_percent:.2f} %" if thd_percent is not None else "n/a (see Signal Quality)"
            self.pipeline_label.setText(
                "\n".join([
                    f" 1. Raw Signal:      {raw_vpp:7.3f} {unit}pp",
                    f" 2. Remove DC offset: -{dc_bias:7.4f} {unit}",
                    f" 3. Window Function:  {self.window_name} (gain={coherent_gain:.3f})",
                    f" 4. Windowed Signal:  {windowed_vpp:7.3f} {unit}pp",
                    f" 5. FFT:              {self.window_size} samples -> {len(self.freqs)} bins",
                    f" 6. Power Spectrum:   peak {peak_db:6.1f} dB @ {peak_freq:8.2f} Hz",
                    f" 7. Peak Detection:   {peak_freq:8.2f} Hz ({peak_db:6.1f} dB)",
                    f" 8. Harmonic Detect:  {len(harmonics)} found (2nd-5th searched)",
                    f" 9. SINAD:            {sinad_db:6.1f} dB",
                    f"10. THD:              {pipeline_thd}",
                    f"11. ENOB:             {enob:6.2f} bits",
                ])
            )

        perf_t_detect = time.perf_counter()

        # Cepstrum/Goertzel/3D-FFT/2D-spectrogram below are each skipped
        # entirely while their panel is hidden -- all four defaulted off
        # (see the Graphs section), so paying their per-frame cost for a
        # panel nobody is looking at would be pure waste. Each one's own
        # Performance Benchmark stage correctly reads ~0 while hidden as a
        # direct, visible consequence of this.
        if self.cepstrum_plot.isVisible():
            cepstrum = compute_real_cepstrum(spectrum, self.window_size)
            half = self.window_size // 2
            self.cepstrum_curve.setData(self.quefrency_axis, cepstrum[:half])
            cepstrum_peak = find_cepstrum_peak(cepstrum, self.fs)
            if cepstrum_peak is not None:
                quefrency_s, equiv_freq_hz, quef_amp, _quef_idx = cepstrum_peak
                self.cepstrum_peak_marker.setData([quefrency_s], [quef_amp])
                self.cepstrum_label.setText(
                    "\n".join([
                        f"Peak quefrency: {quefrency_s * 1000:8.3f} ms",
                        f"-> periodicity: {equiv_freq_hz:8.2f} Hz",
                        f"Amplitude:      {quef_amp:8.3f}",
                    ])
                )
            else:
                self.cepstrum_peak_marker.setData([], [])
                self.cepstrum_label.setText("n/a (window too small)")

        perf_t_cepstrum = time.perf_counter()

        if self.goertzel_plot.isVisible():
            if self.goertzel_targets:
                goertzel_lines = []
                goertzel_db = np.empty(len(self.goertzel_targets))
                for i, target_freq in enumerate(self.goertzel_targets):
                    mag_g = compute_goertzel(windowed_signal, target_freq, self.fs, self.mag_scale)
                    db_g = 20 * np.log10(mag_g + 1e-12)
                    goertzel_db[i] = db_g
                    goertzel_lines.append(f"{target_freq:8.2f} Hz: {db_g:6.1f} dB")
                if self.goertzel_bar_item is not None:
                    self.goertzel_bar_item.setOpts(height=goertzel_db)
                self.goertzel_label.setText("\n".join(goertzel_lines))
            else:
                self.goertzel_label.setText("n/a (no valid target frequencies)")

        perf_t_goertzel = time.perf_counter()

        if self.duty_cycle_mode:
            pulse = compute_pulse_metrics(display_buffer, self.fs)
            if pulse is not None:
                self.duty_cycle_label.setText(
                    "\n".join([
                        f"Duty cycle:  {pulse['duty_percent']:7.2f} %",
                        f"HIGH time:   {pulse['high_time'] * 1000:9.4f} ms",
                        f"LOW time:    {pulse['low_time'] * 1000:9.4f} ms",
                        f"Rise time:   {pulse['rise_time'] * 1e6:9.2f} us",
                        f"Fall time:   {pulse['fall_time'] * 1e6:9.2f} us",
                        f"Pulse width: {pulse['pulse_width'] * 1000:9.4f} ms",
                        f"Period:      {pulse['period'] * 1000:9.4f} ms",
                        f"Frequency:   {pulse['frequency']:9.2f} Hz",
                    ])
                )
            else:
                self.duty_cycle_label.setText("n/a (signal is flat, or window has too few edges)")

        perf_t_duty_cycle = time.perf_counter()

        # spec_history feeds both the 2D spectrogram image and the 3D
        # waterfall, so it's only worth rolling forward if at least one of
        # them is actually visible; each consumer is then further gated
        # individually below.
        # STFT and note bands are recomputed per frame, so they only run when
        # their plot is actually on screen -- an STFT at 75% overlap is many
        # FFTs per frame and would otherwise cost that even while hidden.
        if self.stft_plot.isVisible():
            # display_buffer, NOT windowed_signal: compute_stft() applies its
            # own window to each segment, so feeding it the already-windowed
            # signal would window twice and taper the segments at the buffer
            # edges toward zero.
            self._update_stft(display_buffer)
        if self.music_plot.isVisible():
            self._update_music(mag, peak_freq)

        spec_plot_visible = self.spec_plot.isVisible()
        fft3d_visible = self.fft3d_surface is not None and self.fft3d_plot.isVisible()
        if spec_plot_visible or fft3d_visible:
            self.spec_history[:-1] = self.spec_history[1:]
            self.spec_history[-1] = db

            if spec_plot_visible:
                self.spec_image.setImage(self.spec_history, autoLevels=False)

            if fft3d_visible:
                # Frequency axis decimated (see GL3D_MAX_FREQ_BINS); time
                # axis (SPECTROGRAM_HISTORY=120) is already small, kept as-is.
                z = self.spec_history[:, :: self.gl3d_freq_stride].T  # (n_freq_ds, SPECTROGRAM_HISTORY)
                z_norm = np.clip((z + 100.0) / 120.0, 0.0, 1.0)  # -100..20 dB -> 0..1
                colors = self.fft3d_colormap.map(z_norm, mode="float")
                # Axes rescaled to a common ~-5..5 visual range purely so the
                # surface reads as a legible 3D shape -- GLViewWidget has no
                # tick labels, so this view is a qualitative companion to the
                # calibrated 2D spectrogram above, not a substitute for it.
                # Centered on the origin (rather than 0..10) to line up with
                # GLGridItem's floor, which is also centered on the origin --
                # otherwise the surface sat almost entirely outside the grid
                # and off to one side of the camera's look-at point, so it
                # only ever appeared edge-on instead of as a legible 3D shape.
                x_display = self.freqs[:: self.gl3d_freq_stride] / max(self.fs / 2, 1e-9) * 10.0 - 5.0
                y_display = (self.noise_time_axis - self.noise_time_axis[0]) / max(-self.noise_time_axis[0], 1e-9) * 10.0 - 5.0
                z_display = z_norm * 4.0
                self.fft3d_surface.setData(x=x_display, y=y_display, z=z_display, colors=colors)

        perf_t_spectrogram = time.perf_counter()

        self.noise_floor_history[:-1] = self.noise_floor_history[1:]
        self.noise_floor_history[-1] = noise_floor_db
        self.snr_history[:-1] = self.snr_history[1:]
        self.snr_history[-1] = snr_db
        self.noise_floor_curve.setData(self.noise_time_axis, self.noise_floor_history)
        self.snr_curve.setData(self.noise_time_axis, self.snr_history)

        temp_c = self.reader.temp_c if (self.live and self.reader is not None and self.reader.temp_c is not None) else float("nan")
        drift_values = {
            "Frequency": peak_freq,
            "DC Bias": dc_bias,
            "Noise Floor": noise_floor_db,
            "THD": thd_percent if thd_percent is not None else np.nan,
            "SINAD": sinad_db,
            "Die Temperature": temp_c,
        }
        for name, value in drift_values.items():
            hist = self.drift_histories[name]
            hist[:-1] = hist[1:]
            hist[-1] = value
        self.drift_curve.setData(self.noise_time_axis, self.drift_histories[self.drift_metric])

        self.last_snapshot = dict(
            t_axis=self.t_axis,
            buffer=display_buffer.copy(),
            freqs=self.freqs,
            mag=mag,
            db=db,
            peak_freq=peak_freq,
            peak_db=peak_db,
            harmonics=harmonics,
            second_peak=second_peak,
            snr_db=snr_db,
            noise_floor_db=noise_floor_db,
            thd_percent=thd_percent,
            sfdr_db=sfdr_db,
            amplitude_pp=amplitude_pp,
            rms=rms,
            crest_factor=crest_factor,
            dc_bias=dc_bias,
            sinad_db=sinad_db,
            enob=enob,
            duty_cycle=duty_cycle,
            waveform_shape=waveform_shape,
            rms_noise=rms_noise,
            noise_density=noise_density,
            integrated_noise=integrated_noise,
        )

        perf_t_end = time.perf_counter()
        self.perf_stage_ms = {
            "Total": (perf_t_end - perf_t0) * 1000.0,
            "Acquire+FFT": (perf_t_fft - perf_t0) * 1000.0,
            "Detection": (perf_t_detect - perf_t_fft) * 1000.0,
            "Cepstrum": (perf_t_cepstrum - perf_t_detect) * 1000.0,
            "Goertzel": (perf_t_goertzel - perf_t_cepstrum) * 1000.0,
            "Duty Cycle": (perf_t_duty_cycle - perf_t_goertzel) * 1000.0,
            "Spectrogram/3D": (perf_t_spectrogram - perf_t_duty_cycle) * 1000.0,
            "Other": (perf_t_end - perf_t_spectrogram) * 1000.0,
        }
        # Both blocks below are skipped while their own panel is hidden --
        # updating a chart/readout nobody can see is wasted work, and (for
        # CPU/RAM) skips a real psutil syscall every frame too.
        if self.perf_plot.isVisible():
            for name, ms in self.perf_stage_ms.items():
                hist = self.perf_histories[name]
                hist[:-1] = hist[1:]
                hist[-1] = ms
                self.perf_curves[name].setData(self.noise_time_axis, hist)

            budget_ms = 1000.0 / self.args.fps
            total_ms = self.perf_stage_ms["Total"]
            perf_lines = [f"Total:          {total_ms:7.2f} ms ({total_ms / budget_ms * 100:5.1f}% of {budget_ms:.1f} ms budget)"]
            for name in PERF_STAGE_NAMES[1:]:
                perf_lines.append(f"{name:<15} {self.perf_stage_ms[name]:7.2f} ms")
            perf_lines.append(f"Effective FPS:  {self.fps:5.1f}")
            self.perf_label.setText("\n".join(perf_lines))

        if self.sysres_plot.isVisible():
            if self.psutil_process is not None:
                try:
                    cpu_percent = self.psutil_process.cpu_percent(None)
                    ram_mb = self.psutil_process.memory_info().rss / (1024.0 * 1024.0)
                except Exception:
                    cpu_percent, ram_mb = float("nan"), float("nan")
                self.system_label.setText(f"CPU usage: {cpu_percent:6.1f} %\nRAM usage: {ram_mb:8.1f} MB")
            else:
                cpu_percent, ram_mb = float("nan"), float("nan")
                self.system_label.setText("n/a (psutil not installed)")

            self.cpu_history[:-1] = self.cpu_history[1:]
            self.cpu_history[-1] = cpu_percent
            self.ram_history[:-1] = self.ram_history[1:]
            self.ram_history[-1] = ram_mb
            self.cpu_curve.setData(self.noise_time_axis, self.cpu_history)
            self.ram_curve.setData(self.noise_time_axis, self.ram_history)

    # ------------------------------------------------------------------
    # Link health / reconnect
    # ------------------------------------------------------------------
    def _update_link_status(self):
        """Refresh the link readout and show the Reconnect button if the link
        has dropped. Called every frame from the update loop."""
        if self.link_label is None:
            return

        reader = self.reader
        if reader is None:
            set_label_tone(self.link_label, "error")
            self.link_label.setText("Link: disconnected")
            self.reconnect_btn.setVisible(True)
            return

        if not reader.connected:
            # The read loop hit an exception -- board unplugged, port removed.
            set_label_tone(self.link_label, "error")
            detail = f" ({reader.error})" if reader.error else ""
            self.link_label.setText(f"Link: LOST{detail}")
            self.reconnect_btn.setVisible(True)
            return

        if reader.is_stalled():
            # Port still open but the board went quiet (reset, firmware hung,
            # cable half-out). Distinct from LOST: no exception was raised.
            set_label_tone(self.link_label, "warn")
            self.link_label.setText("Link: no data — board stopped sending?")
            self.reconnect_btn.setVisible(True)
            return

        self.reconnect_btn.setVisible(False)

        # Selecting Ch2 against firmware that only sends single-channel DATA
        # would otherwise just show a flat, empty trace with no explanation.
        if self.source_channel == 1 and getattr(reader, "channels", 1) < 2:
            set_label_tone(self.link_label, "warn")
            self.link_label.setText(
                "Link: ok, but this board sends ONE channel — Ch2 has no data "
                "(needs DAT2 firmware). Switch to Ch1."
            )
            return

        bad = reader.packets_bad
        if bad > 0:
            set_label_tone(self.link_label, "error")
            self.link_label.setText(f"Link: {reader.packets_ok} ok / {bad} CRC errors")
        else:
            set_label_tone(self.link_label, "hint")
            self.link_label.setText(f"Link: {reader.packets_ok} packets ok")

    @guard
    def _on_reconnect_clicked(self):
        """Try the same port first (covers the common unplug/replug and board
        reset cases); fall back to the port picker so a different port -- or a
        port that changed number on re-enumeration -- can be selected."""
        old = self.reader
        port = getattr(old, "port", None) or self.port_label
        baud = getattr(old, "baud", None) or getattr(self.args, "baud", 115200)

        self.reconnect_btn.setEnabled(False)
        set_label_tone(self.link_label, "warn")
        self.link_label.setText(f"Link: reconnecting to {port}...")
        QtWidgets.QApplication.processEvents()

        if old is not None:
            try:
                old.stop()
            except Exception:
                pass
            self.reader = None

        reader = self._try_open(port, baud)
        if reader is None:
            # Same port didn't come back; let the user pick another.
            dlg = SerialPortDialog(baud, parent=self)
            if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
                reader = dlg.reader
                port = dlg.port

        self.reconnect_btn.setEnabled(True)
        if reader is None:
            self._update_link_status()
            return

        self.reader = reader
        self.port_label = port
        # A reconnected board may be running a different sample rate (e.g. you
        # reflashed it), so adopt whatever META reports rather than assuming
        # the old value still holds.
        if reader.sample_rate:
            self._apply_sample_rate(float(reader.sample_rate))
        self._update_link_status()

    def _try_open(self, port, baud, timeout_s=None):
        """Open `port` and wait for the first META. Returns a live SerialReader
        or None. Mirrors SerialPortDialog's connect logic, minus the dialog."""
        if timeout_s is None:
            timeout_s = CONNECT_TIMEOUT_S
        try:
            reader = SerialReader(port, baud)
            reader.start()
        except Exception:
            return None

        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if reader.sample_rate is not None:
                return reader
            if not reader.connected:
                break
            QtWidgets.QApplication.processEvents()
            time.sleep(0.05)

        try:
            reader.stop()
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Axis tick formatting
    # ------------------------------------------------------------------
    def _iter_plot_items(self):
        """Every PlotItem in the window, including the ones on dual-axis plots
        that are not stored as a plain attribute."""
        seen = set()
        for name in dir(self):
            if not name.endswith(("_plot", "_item")):
                continue
            try:
                obj = getattr(self, name)
            except Exception:
                continue    # a property that raises when its plot is absent
            get = getattr(obj, "getPlotItem", None)
            if get is None:
                continue
            try:
                item = get()
            except RuntimeError:
                continue    # underlying C++ object already deleted
            if id(item) not in seen:
                seen.add(id(item))
                yield item

    def _apply_axis_number_mode(self, mode=None):
        if mode is not None:
            self.axis_number_mode = mode
        _active_axis_number_mode[0] = self.axis_number_mode
        for item in self._iter_plot_items():
            for side in ("bottom", "left", "right", "top"):
                try:
                    ax = item.getAxis(side)
                except Exception:
                    continue
                if ax is not None and ax.isVisible():
                    style_axis_numbers(ax, self.axis_number_mode)

    @guard
    def _on_axis_numbers_change(self, *_):
        self._apply_axis_number_mode(self.axis_numbers_combo.currentText())

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------
    def _refresh_cal_status(self):
        cal = self.calibration.get(self.source_channel)
        name = CAL_CHANNEL_NAMES.get(self.source_channel, f"Ch{self.source_channel + 1}")
        if cal.is_identity:
            text = f"{name}: uncalibrated — readings use the ideal transfer function."
        else:
            text = f"{name}: {cal.describe()}"
            if not self.calibration.enabled:
                text += "  (not being applied)"
        if self._cal_load_error:
            text += f"\n{self._cal_load_error}"
        self.cal_status_label.setText(text)
        self.cal_status_label.setToolTip(text)
        self.cal_clear_button.setEnabled(not cal.is_identity)

    @guard
    def _on_cal_enable_toggle(self, checked):
        self.calibration.enabled = bool(checked)
        self._refresh_cal_status()

    @guard
    def _on_calibrate_click(self):
        dlg = CalibrationDialog(self, self.source_channel, self)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted or dlg.result_cal is None:
            return
        self.calibration.set_channel(self.source_channel, dlg.result_cal)
        self.calibration.board = self.port_label
        try:
            path = self.calibration.save()
            self._cal_load_error = None
            self.cal_enable_check.setChecked(True)
            self._refresh_cal_status()
            QtWidgets.QMessageBox.information(
                self, "Calibration saved",
                f"{dlg.result_cal.describe()}\n\nSaved to {path}")
        except OSError as exc:
            # The fit is still in memory and being applied -- say so, rather
            # than letting the user think the calibration was lost.
            QtWidgets.QMessageBox.warning(
                self, "Could not save calibration",
                f"The calibration is applied for this session but was not written "
                f"to disk:\n{exc}")

    @guard
    def _on_cal_clear_click(self):
        name = CAL_CHANNEL_NAMES.get(self.source_channel, f"Ch{self.source_channel + 1}")
        if QtWidgets.QMessageBox.question(
                self, "Clear calibration",
                f"Discard the calibration for {name}? The measurements it was fitted "
                f"from will be lost.") != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self.calibration.channels.pop(self.source_channel, None)
        try:
            self.calibration.save()
        except OSError:
            pass    # in-memory state is what matters; the file is a cache of it
        self._refresh_cal_status()

    # ------------------------------------------------------------------
    # Test report
    # ------------------------------------------------------------------
    @guard
    def _on_report_click(self):
        """Kick off report generation on a worker thread and return at once."""
        if getattr(self, "_report_worker", None) is not None:
            self.report_status_label.setText("A report is already being generated.")
            return

        buf = np.asarray(self.buffer, dtype=float)
        if not len(buf) or not np.any(np.isfinite(buf)):
            self.report_status_label.setText("Nothing captured yet.")
            return

        # Snapshot under the GUI thread before handing off: the render loop
        # keeps writing self.buffer, and the worker must analyse one capture,
        # not a moving one.
        signal = np.array(self.calibration.apply(self.source_channel, buf), copy=True)
        cal_channel = self.calibration.get(self.source_channel)
        dropped = getattr(self.reader, "packets_bad", None) if self.reader else None

        self._report_worker = ReportWorker(
            signal, self.fs, self.source_channel,
            cal_channel if not cal_channel.is_identity else None,
            self.report_input_combo.currentData() == "quiet",
            dropped, self.report_notes_edit.text().strip(),
            self.port_label if self.live else "synthetic", self)
        self._report_worker.done.connect(self._on_report_done)
        self._report_worker.failed.connect(self._on_report_failed)
        self._report_worker.finished.connect(self._on_report_finished)

        self.report_button.setEnabled(False)
        self.report_button.setText("Generating...")
        self.report_progress.setVisible(True)
        self.report_status_label.setText(
            f"Analysing {len(signal):,} samples...")
        self._report_worker.start()
        self._refresh_status_bar()

    def _on_report_done(self, rep, html_path, csv_path):
        n_meas = sum(len(sec.results) for sec in rep["sections"])
        n_skip = sum(1 for sec in rep["sections"] if sec.skipped)
        # Two short lines only. The full path goes in the tooltip and behind the
        # "Open folder" button -- printing it here wrapped to five or six lines
        # in a 280 px column and made the sidebar grow on every run.
        self.report_status_label.setText(
            f"{n_meas} measurements"
            + (f", {n_skip} not run" if n_skip else "")
            + f"\n{os.path.basename(html_path)}")
        folder = os.path.dirname(os.path.abspath(html_path))
        self.report_status_label.setToolTip(f"{html_path}\n{csv_path}")
        self._last_report_dir = folder
        self.report_open_button.setVisible(True)
        self.report_open_button.setToolTip(folder)
        log_info("report written: %s", html_path)
        if not open_in_browser(html_path):
            # The files exist either way; say so rather than looking like a
            # failure because a browser could not be launched.
            self.report_status_label.setText(
                self.report_status_label.text() + "\n(browser did not open)")

    @guard
    def _on_open_reports_folder(self):
        target = self._last_report_dir or report_mod.REPORTS_DIR
        if os.path.isdir(target):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(target))

    def _on_report_failed(self, message):
        self.report_status_label.setText(f"Report failed: {message}")
        self.report_ui_error(f"Report generation failed — {message}", render=False)

    def _on_report_finished(self):
        """Runs whether the worker succeeded or failed."""
        self.report_button.setEnabled(True)
        self.report_button.setText("Generate test report")
        self.report_progress.setVisible(False)
        worker, self._report_worker = self._report_worker, None
        if worker is not None:
            worker.deleteLater()
        self._refresh_status_bar()

    # ------------------------------------------------------------------
    # Sample rate (host-commanded)
    # ------------------------------------------------------------------
    def _populate_rate_combo(self):
        """Fill the rate list, including the board's current rate even if it
        is not one of the presets -- a board flashed with a hand-edited TIM7
        would otherwise show a rate it is not actually running."""
        self.rate_combo.blockSignals(True)
        self.rate_combo.clear()
        rates = sorted(set(SAMPLE_RATES_HZ) | {int(round(self.fs))})
        for hz in rates:
            label = f"{hz / 1000:g} kSPS"
            if hz > SAFE_RATE_MAX_HZ:
                label += "  (near USB limit)"
            self.rate_combo.addItem(label, hz)
        idx = self.rate_combo.findData(int(round(self.fs)))
        if idx >= 0:
            self.rate_combo.setCurrentIndex(idx)
        self.rate_combo.blockSignals(False)

    @guard
    def _on_rate_change(self, *_):
        """Ask the board to retune, then adopt the rate it reports back.

        The requested rate is deliberately NOT assumed: the firmware clamps to
        its legal span and rounds to the nearest its 16-bit timer can produce,
        and announces the result in a fresh META. Adopting the request instead
        would skew the whole frequency axis whenever the two differ.
        """
        if self.rate_combo is None or self.reader is None:
            return
        requested = self.rate_combo.currentData()
        if requested is None or int(round(self.fs)) == int(requested):
            return

        previous = self.reader.sample_rate
        if not self.reader.set_sample_rate(requested):
            self.rate_status_label.setText(
                f"Could not send the rate command: {self.reader.error or 'link down'}"
            )
            self._populate_rate_combo()      # snap back to the rate still in use
            return

        achieved = self.reader.wait_for_rate_change(previous, timeout=2.0)
        if achieved is None:
            self.rate_status_label.setText(
                "No META after the rate command — the board may be running "
                "firmware without the command channel. Rate unchanged."
            )
            self._populate_rate_combo()
            return

        self._apply_sample_rate(float(achieved))
        # Samples captured at the old rate are still in the queues and in the
        # display buffer; mixing them with new-rate samples would put two time
        # bases in one FFT. The board already discarded its side (see
        # FFT_Stream_SetSampleRate); this discards ours.
        self._flush_sample_queues()
        self.buffer[:] = 0.0
        self.buffer_other[:] = 0.0
        self.power_avg = None
        self.power_avg_b = None
        self.stream_filter.reset()

        if int(achieved) != int(requested):
            self.rate_status_label.setText(
                f"Requested {requested / 1000:g} kSPS, board achieved "
                f"{achieved / 1000:g} kSPS (nearest its timer can produce)."
            )
        elif achieved > SAFE_RATE_MAX_HZ:
            self.rate_status_label.setText(
                f"Running at {achieved / 1000:g} kSPS — near the USB limit; "
                f"watch for dropped samples."
            )
        else:
            self.rate_status_label.setText(f"Running at {achieved / 1000:g} kSPS.")
        self._populate_rate_combo()
        self.connection_label.setText(f"Connected: {self.port_label} @ {self.fs:.0f} Hz")

    def _flush_sample_queues(self):
        """Drop everything queued from before a rate change."""
        for q in (self.reader.sample_queue, self.reader.sample_queue_ch1):
            try:
                while True:
                    q.get_nowait()
            except queue.Empty:
                pass

    def _apply_sample_rate(self, fs):
        """Re-derive everything that depends on the sample rate. Used when a
        reconnected board reports a different rate than the one we started
        with (the firmware derives it from its live timer registers)."""
        if fs <= 0 or fs == self.fs:
            return
        self.fs = fs
        self.samples_per_frame = max(1, int(fs / self.args.fps))
        self.t_axis = np.linspace(0, self.window_size / fs, self.window_size, endpoint=False)
        self.freqs = np.fft.rfftfreq(self.window_size, d=1 / fs)
        self.freq_display_max = self._compute_freq_display_max(fs)
        self._recompute_window()
        self._apply_freq_axis_mode()
        # Cutoffs are in Hz, so a new sample rate changes which are realisable
        # -- and the taps themselves depend on fs. Redesign against the new rate.
        self._refresh_filter_controls()

    def closeEvent(self, event):
        self._save_settings()
        if self.live and self.reader is not None:
            self.reader.stop()
        if self in _window_refs:
            _window_refs.remove(self)
        super().closeEvent(event)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wave", choices=WAVE_TYPES, default="demo")
    p.add_argument("--freq", type=float, default=10.0, help="base frequency (Hz)")
    p.add_argument("--freq2", type=float, default=60.0, help="chirp target frequency (Hz)")
    p.add_argument("--sweep-period", type=float, default=8.0, help="chirp sweep period (s)")
    p.add_argument("--samplerate", type=float, default=2000.0, help="sample rate (Hz)")
    p.add_argument(
        "--max-freq",
        dest="max_freq",
        type=float,
        default=0.0,
        help="highest frequency shown on the spectrum/phase/spectrogram axes (Hz). "
             "Default 0 = the full Nyquist span (samplerate/2); any value above "
             "Nyquist is clamped to it. Analysis itself always covers full "
             "Nyquist -- this only narrows the view.",
    )
    p.add_argument(
        "--channel",
        type=int,
        choices=(1, 2),
        default=1,
        help="which acquisition channel to display: 1 = ADS8681 (external), "
             "2 = STM32 internal ADC. Both are sampled on the same timer tick; "
             "also switchable live in the Source channel selector.",
    )
    p.add_argument(
        "--show-both",
        dest="show_both",
        action="store_true",
        help="overlay both acquisition channels on the time and spectrum plots "
             "(measurements still come from the --channel selection)",
    )
    p.add_argument(
        "--stft-nperseg", dest="stft_nperseg", type=int, default=256,
        choices=list(STFT_SEGMENTS),
        help="STFT segment length in samples: longer resolves frequency, shorter resolves time",
    )
    p.add_argument(
        "--stft-overlap", dest="stft_overlap", type=float, default=0.75,
        choices=list(STFT_OVERLAPS),
        help="STFT segment overlap (0-0.875); more overlap = smoother time axis, more CPU",
    )
    p.add_argument(
        "--music-range", dest="music_range", default="Full (A0–C8)",
        choices=list(MUSIC_RANGES.keys()),
        help="restrict the note-band plot to one instrument's fundamental range",
    )
    p.add_argument(
        "--a4", type=float, default=440.0,
        help="concert-pitch reference for note/cents readout (default 440 Hz)",
    )
    p.add_argument(
        "--filter",
        dest="filter_mode",
        choices=list(FILTER_MODES),
        default="Off",
        help="digital filter applied to incoming samples before the FFT "
             "(also changeable live in the Digital Filter panel)",
    )
    p.add_argument(
        "--filter-low",
        dest="filter_low",
        type=float,
        default=1000.0,
        help="filter cutoff for Low-/High-pass, or the lower edge for Band-pass/-stop (Hz)",
    )
    p.add_argument(
        "--filter-high",
        dest="filter_high",
        type=float,
        default=10000.0,
        help="upper band edge for Band-pass/Band-stop (Hz)",
    )
    p.add_argument(
        "--filter-taps",
        dest="filter_taps",
        type=int,
        default=127,
        choices=list(FILTER_TAP_CHOICES),
        help="FIR length: more taps = sharper transition, more delay",
    )
    p.add_argument("--window", type=int, default=2048, help="FFT / display window size (samples)")
    p.add_argument(
        "--fft-window",
        dest="fft_window",
        choices=list(WINDOW_FUNCTIONS.keys()),
        default="Hann",
        help="FFT window function (also switchable live from the sidebar)",
    )
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--noise", type=float, default=0.03, help="initial noise std dev")
    p.add_argument(
        "--averaging",
        type=float,
        default=70.0,
        help="spectrum trace averaging, 0 (raw/instant) to ~99 (heavy smoothing); "
        "also live-adjustable from the sidebar",
    )
    p.add_argument(
        "--serial",
        nargs="?",
        const="__PICK__",
        default=None,
        metavar="PORT",
        help="read live ADC samples from main.c instead of generating a synthetic signal. "
        "Give a port directly (e.g. COM5, /dev/ttyUSB0), or pass --serial with no value "
        "to pick one from a GUI list.",
    )
    p.add_argument(
        "--theme",
        choices=list(THEME_NAMES),
        default=None,      # None = "not given", so the saved choice can apply
        help="colour theme, overriding the saved choice. 'Dark' (default) or "
             "'Light'; the light palette uses darker trace colours so they stay "
             "legible on a white panel.",
    )
    p.add_argument(
        "--axis-numbers",
        dest="axis_numbers",
        choices=list(AXIS_NUMBER_MODES),
        default=None,      # None = "not given", so the saved setting can apply
        help="how plot tick numbers are printed, overriding the saved setting. "
             "'Raw values' shows the actual "
             "value (0.005, 0.010) with no multiplier; 'SI prefix' shows 5, 10 "
             "with the axis labelled (ms); 'Scale factor' shows 5, 10 with the "
             "axis labelled (x0.001), which is pyqtgraph's own default.",
    )
    p.add_argument(
        "--plot-columns",
        dest="plot_columns",
        type=int,
        choices=[v for _, v in PLOT_COLUMN_CHOICES],
        default=None,      # None = "not given", so the saved setting can apply
        help="how many graphs to place side by side, overriding the saved "
             "setting. 0 (default) picks from the window width; 1-3 forces that "
             "many columns, scrolling sideways if they do not fit.",
    )
    p.add_argument(
        "--rate",
        type=float,
        default=0.0,
        metavar="HZ",
        help="ask the board to retune its sample clock to this rate on startup "
             "(live mode only). The board rounds to the nearest its 16-bit timer "
             "can produce and reports the achieved rate back, which is what gets "
             "used. Default 0 = leave the board at whatever it is already running.",
    )
    p.add_argument(
        "--no-calibration",
        dest="no_calibration",
        action="store_true",
        help="ignore Tools/calibration.json and show raw, uncorrected readings. "
             "The calibration file is left untouched.",
    )
    p.add_argument(
        "--report",
        dest="report_on_start",
        action="store_true",
        help="generate a characterization report once the capture buffer has "
             "filled, then exit. Intended for scripted/bench-automation use.",
    )
    p.add_argument(
        "--report-input",
        dest="report_input",
        choices=("sine", "quiet"),
        default="sine",
        help="what is connected to the input, for --report: 'sine' enables the "
             "dynamic and linearity tests, 'quiet' enables the noise test. "
             "Tests that do not apply are reported as not run.",
    )
    p.add_argument("--baud", type=int, default=3000000, help="serial baud rate for --serial (must match CONFIG_ESP_CONSOLE_UART_BAUDRATE in main.c's sdkconfig)")
    args = p.parse_args()

    # Before anything can fail: a Qt slot that raises would otherwise abort the
    # process outright (PyQt routes an escaped exception to qFatal), with no
    # traceback and nothing written anywhere.
    setup_logging()
    log_info("argv: %s", " ".join(sys.argv[1:]) or "(none)")

    app = QtWidgets.QApplication(sys.argv)
    app.setStyleSheet(build_stylesheet())
    app.setWindowIcon(build_app_icon())
    install_excepthook(lambda: _window_refs[-1] if _window_refs else None,
                       show_dialogs=not getattr(args, "report_on_start", False))

    live = args.serial is not None
    reader = None
    port_label = args.serial
    fs = args.samplerate

    if live:
        if args.serial == "__PICK__":
            dialog = SerialPortDialog(args.baud)
            if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                sys.exit(0)
            reader, port_label = dialog.reader, dialog.port
            fs = float(reader.sample_rate)
        else:
            try:
                reader = SerialReader(args.serial, args.baud)
                reader.start()
                wait_start = time.time()
                while reader.sample_rate is None and time.time() - wait_start < CONNECT_TIMEOUT_S:
                    if not reader.connected:
                        break
                    time.sleep(0.05)
            except Exception as exc:
                print(f"Could not open {args.serial}: {exc}", file=sys.stderr)
                reader = None

            if reader is not None and reader.sample_rate is None:
                why = reader.error or f"no META packet within {CONNECT_TIMEOUT_S:.0f}s"
                print(f"Could not stream from {args.serial}: {why}", file=sys.stderr)
                reader.stop()
                reader = None

            if reader is None:
                # Fall back to the picker rather than exiting: the port may
                # simply have re-enumerated under a different number, or the
                # board may have been on the other one of the two ports it
                # presents. Exiting here just forces the user to guess and
                # relaunch.
                print("Opening the port picker instead...", file=sys.stderr)
                dialog = SerialPortDialog(args.baud)
                if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
                    sys.exit(1)
                reader, port_label = dialog.reader, dialog.port

            fs = float(reader.sample_rate)

        # --rate: retune the board BEFORE the window is built, so every
        # rate-derived axis and filter is constructed against the real rate
        # rather than being rebuilt a moment later.
        if getattr(args, "rate", 0):
            previous = reader.sample_rate
            if reader.set_sample_rate(args.rate):
                achieved = reader.wait_for_rate_change(previous, timeout=2.0)
                if achieved is None:
                    print(f"Board did not confirm the rate change; staying at "
                          f"{fs:,.0f} Sa/s.", file=sys.stderr)
                else:
                    if int(achieved) != int(args.rate):
                        print(f"Requested {args.rate:,.0f} Sa/s; board achieved "
                              f"{achieved:,.0f} Sa/s.", file=sys.stderr)
                    fs = float(achieved)
            else:
                print(f"Could not send the rate command: {reader.error}", file=sys.stderr)

    window = FFTBenchWindow(args, live, reader, port_label, fs)
    _window_refs.append(window)
    window.show()

    if getattr(args, "report_on_start", False):
        _schedule_startup_report(window, args)

    sys.exit(app.exec())


def _schedule_startup_report(window, args):
    """--report: wait for the capture buffer to fill, then write a report and quit.

    Waiting matters -- characterizing a part-empty buffer would measure the
    zeros it was initialised with as much as the signal. The wait is bounded so
    a board that stops streaming fails the run instead of hanging a script.
    """
    window.report_input_combo.setCurrentIndex(
        0 if getattr(args, "report_input", "sine") == "sine" else 1)

    needed = window.window_size
    deadline = time.monotonic() + max(30.0, needed / max(window.fs, 1.0) * 4 + 10.0)
    timer = QtCore.QTimer(window)

    def check():
        filled = int(np.count_nonzero(window.buffer))
        if filled >= needed * 0.99:
            timer.stop()
            # Wait for the worker rather than quitting under it: the report is
            # written on another thread now, and exiting first would kill it
            # mid-write and leave a truncated file.
            window._on_report_click()
            worker = getattr(window, "_report_worker", None)
            if worker is not None:
                worker.wait(120_000)
            print(window.report_status_label.text())
            QtWidgets.QApplication.instance().quit()
        elif time.monotonic() > deadline:
            timer.stop()
            print(f"--report timed out: buffer only {filled}/{needed} samples full. "
                  f"Is the board streaming?", file=sys.stderr)
            QtWidgets.QApplication.instance().exit(1)

    timer.timeout.connect(check)
    timer.start(200)
    window._startup_report_timer = timer     # keep a reference; Qt won't


if __name__ == "__main__":
    main()
