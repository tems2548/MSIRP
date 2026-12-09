"""Two-point (or multi-point) ADC calibration and its persistence.

Both acquisition paths report volts derived from an IDEAL transfer function:
the ADS8681 side uses the vendor formula in ADS8681_CodeToVoltage(), and the
STM32 side assumes exactly 3.3 V across 4095 codes. Neither accounts for the
real converter's gain error, its offset, or -- on the internal ADC -- the fact
that VDDA on a NUCLEO is a regulator output that is not exactly 3.300 V.

The correction is deliberately the simplest one that fixes the dominant terms:

    corrected = (measured - offset) * gain

Fitted by least squares over reference points the user supplies. A straight
line captures gain and offset error, which is what actually moves absolute
accuracy; the residual from that line is reported as an integral-nonlinearity
figure rather than being corrected, because correcting curvature from a
handful of points fits noise as readily as it fits the converter.

Calibration lives in a JSON file rather than device flash so it can be
inspected, version-controlled, and revised without reflashing, and so one host
can hold calibrations for several boards.
"""
from __future__ import annotations

import datetime
import json
import os

import numpy as np

# Default location: next to the Tools directory, not inside the package, so it
# survives edits to the code and is easy to find.
DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "calibration.json")

CHANNEL_NAMES = {0: "Ch1 — ADS8681 (external)", 1: "Ch2 — STM32 ADC1 (internal)"}

# A fit worse than this is almost certainly a mistake (a reference value typed
# wrong, a probe on the wrong pin) rather than a badly-behaved converter, so
# the UI warns instead of quietly storing it.
SUSPECT_RESIDUAL_V = 0.05


class ChannelCal:
    """Correction for one channel, plus how well the fit described the data."""

    def __init__(self, offset=0.0, gain=1.0, points=None, residual_v=0.0,
                 max_residual_v=0.0, fitted_at=None):
        self.offset = float(offset)
        self.gain = float(gain)
        # [(reference_volts, measured_volts), ...] kept so a calibration can be
        # re-fitted or audited later without repeating the measurements.
        self.points = list(points or [])
        self.residual_v = float(residual_v)          # RMS residual
        self.max_residual_v = float(max_residual_v)  # worst single point (INL)
        self.fitted_at = fitted_at

    # -- application -------------------------------------------------------
    def apply(self, volts):
        """Correct a sample or array. Identity when uncalibrated, so this is
        always safe to call."""
        return (np.asarray(volts, dtype=float) - self.offset) * self.gain

    @property
    def is_identity(self):
        return self.offset == 0.0 and self.gain == 1.0

    @property
    def gain_error_pct(self):
        """Gain error the correction is removing, in percent. A perfect
        converter needs gain == 1."""
        return (1.0 / self.gain - 1.0) * 100.0 if self.gain else float("nan")

    # -- fitting -----------------------------------------------------------
    @classmethod
    def fit(cls, points):
        """Least-squares fit over [(reference_v, measured_v), ...].

        Returns (cal, error_message). Needs at least two points at DISTINCT
        reference levels -- one point can only ever determine an offset, and
        two identical levels leave the slope undefined.
        """
        pts = [(float(r), float(m)) for r, m in points]
        if len(pts) < 2:
            return None, "Need at least two calibration points."

        ref = np.array([p[0] for p in pts])
        meas = np.array([p[1] for p in pts])
        if np.ptp(ref) < 1e-9:
            return None, "All reference values are the same — vary the input level."

        # measured = slope * reference + intercept, so the inverse mapping
        # applied to future samples is (measured - intercept) / slope.
        slope, intercept = np.polyfit(ref, meas, 1)
        if abs(slope) < 1e-9:
            return None, "Measured values do not change with the reference — check the wiring."

        residuals = meas - (slope * ref + intercept)
        return cls(
            offset=float(intercept),
            gain=float(1.0 / slope),
            points=pts,
            residual_v=float(np.sqrt(np.mean(residuals ** 2))),
            max_residual_v=float(np.max(np.abs(residuals))),
            fitted_at=datetime.datetime.now().isoformat(timespec="seconds"),
        ), None

    # -- serialization -----------------------------------------------------
    def to_dict(self):
        return {
            "offset": self.offset,
            "gain": self.gain,
            "points": self.points,
            "residual_v": self.residual_v,
            "max_residual_v": self.max_residual_v,
            "fitted_at": self.fitted_at,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            offset=d.get("offset", 0.0),
            gain=d.get("gain", 1.0),
            # JSON has no tuples: normalise back so a loaded calibration
            # compares equal to the one that was saved.
            points=[tuple(p) for p in d.get("points", [])],
            residual_v=d.get("residual_v", 0.0),
            max_residual_v=d.get("max_residual_v", 0.0),
            fitted_at=d.get("fitted_at"),
        )

    def describe(self):
        if self.is_identity:
            return "uncalibrated"
        return (f"offset {self.offset * 1000:+.2f} mV, gain {self.gain:.6f} "
                f"({self.gain_error_pct:+.3f}% error), "
                f"{len(self.points)} points, RMS residual {self.residual_v * 1000:.2f} mV")


class Calibration:
    """Per-channel calibrations plus the metadata needed to know whether they
    still apply to the board currently connected."""

    def __init__(self, channels=None, board=None, saved_at=None, notes=""):
        self.channels = channels or {}      # int -> ChannelCal
        self.board = board                  # port string the fit was taken on
        self.saved_at = saved_at
        self.notes = notes
        # Whether corrections are actually applied. Kept separate from whether
        # a calibration EXISTS so raw and corrected readings can be compared
        # without discarding the fit.
        self.enabled = True

    def get(self, channel):
        """Never returns None -- an unknown channel yields the identity, so
        callers never need to branch on 'is there a calibration'."""
        return self.channels.get(channel) or ChannelCal()

    def apply(self, channel, volts):
        if not self.enabled:
            return np.asarray(volts, dtype=float)
        return self.get(channel).apply(volts)

    @property
    def is_empty(self):
        return not any(not c.is_identity for c in self.channels.values())

    def set_channel(self, channel, cal):
        self.channels[int(channel)] = cal

    # -- persistence -------------------------------------------------------
    def save(self, path=DEFAULT_PATH):
        payload = {
            "version": 1,
            "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "board": self.board,
            "notes": self.notes,
            "channels": {str(k): v.to_dict() for k, v in self.channels.items()},
        }
        # Write via a temporary file and replace: a crash partway through a
        # direct write would leave a truncated JSON that fails to load, losing
        # a calibration that can only be recreated with the bench set up again.
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, path)
        self.saved_at = payload["saved_at"]
        return path

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        """Returns (calibration, error). A missing file is not an error -- it
        yields an empty calibration, which behaves as identity."""
        if not os.path.exists(path):
            return cls(), None
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError) as exc:
            return cls(), f"Could not read {os.path.basename(path)}: {exc}"

        chans = {}
        for k, v in (d.get("channels") or {}).items():
            try:
                chans[int(k)] = ChannelCal.from_dict(v)
            except (TypeError, ValueError):
                continue    # skip a malformed entry rather than losing the rest
        return cls(channels=chans, board=d.get("board"),
                   saved_at=d.get("saved_at"), notes=d.get("notes", "")), None
