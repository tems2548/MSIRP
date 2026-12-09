"""Backward-compatible launcher/shim.

FFT.py used to contain the whole application; it has since been split into:
  - dsp.py      -- pure signal-processing math (no Qt/serial dependencies)
  - protocol.py -- the ESP32 serial wire format (CRC framing, SerialReader)
  - ui.py       -- the PyQt6/pyqtgraph application (FFTBenchWindow, main())

This module re-exports everything from all three so `import FFT` and
`python FFT.py` keep working exactly as before the split -- existing
tooling, tests, and the `python FFT.py [--wave ...|--serial ...]` command
line need no changes.

The three modules live together in the FFT_Visualize/ folder next to this
file (kept out of it so this launcher is the one plain, run-anywhere
script); that folder is added to sys.path below so their own plain
`from dsp import ...`-style sibling imports keep resolving unchanged.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "FFT_Visualize"))

from dsp import (
    FILTER_MODES,
    FILTER_TAP_CHOICES,
    StreamFilter,
    WAVE_TYPES,
    WINDOW_FUNCTIONS,
    _cosine_sum_window,
    _threshold_crossings,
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
    find_harmonic,
    find_harmonics,
    find_peak,
    find_second_peak,
    format_density,
    generate_chunk,
    parabolic_interpolation,
    parse_goertzel_targets,
    sweep_phase,
)
from protocol import (
    CONNECT_TIMEOUT_S,
    MAGIC_DATA,
    MAGIC_META,
    SerialReader,
    crc16_ccitt,
    serial,
)
from ui import (
    CURVE_WIDTH,
    DRIFT_METRICS,
    DRIFT_UNITS,
    GL3D_MAX_FREQ_BINS,
    GRAPH_GROUPS,
    GRAPH_TOOLTIPS,
    PERF_STAGE_NAMES,
    SPECTROGRAM_HISTORY,
    FFTBenchWindow,
    QtCore,
    QtGui,
    QtSvg,
    QtWidgets,
    SerialPortDialog,
    apply_plot_theme,
    build_app_icon,
    gl,
    main,
    psutil,
    pg,
    save_snapshot_csv,
)
from ui import _window_refs  # noqa: F401 -- mutated in place by ui.py's own code; re-exported by name, not copied


def __getattr__(name):
    """Serve anything not bound above from the module that defines it.

    Two jobs. It keeps this shim from breaking when those modules gain or
    rename a symbol -- `STYLESHEET` became `build_stylesheet()` when themes
    arrived, and an explicit import of it made `python FFT.py` fail outright
    with an ImportError.

    More importantly, the colour names are LIVE here rather than copies.
    `from ui import BG` binds whatever BG was at import time, so after a theme
    change `FFT.BG` would still be the old palette's value. Looking them up on
    demand means they always reflect the active theme.
    """
    for module in (ui_module, dsp_module, protocol_module):
        try:
            return getattr(module, name)
        except AttributeError:
            continue
    # STYLESHEET was a module constant before themes made it depend on the
    # active palette; keep the old spelling working.
    if name == "STYLESHEET":
        return ui_module.build_stylesheet()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


import dsp as dsp_module          # noqa: E402 -- after the star-style imports
import protocol as protocol_module  # noqa: E402
import ui as ui_module            # noqa: E402

if __name__ == "__main__":
    main()
