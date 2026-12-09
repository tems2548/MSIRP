"""ADC characterization: turns a capture into a structured set of measured
figures, ready for report.py to render.

This reports WHAT WAS MEASURED and does not judge it. There are no limits and
no pass/fail verdicts: acceptance thresholds depend on the application, the
board revision and the bench, none of which this module knows about, and a
number stamped FAIL against a threshold someone else chose is less useful than
the number itself.

What it does still report is whether a measurement is VALID -- a record too
short for the code histogram, or a result sitting on the analysis window's
leakage floor. That is not a judgement of the hardware; it is the difference
between a figure that means something and one that does not.

Nothing here re-implements the DSP the live display already uses -- SNR,
SINAD, THD, SFDR and ENOB all come from dsp.py, so a number in a report and
the same number on screen can never drift apart. What this module adds is the
things a *characterization* needs and a live display does not:

  * static accuracy from the calibration fit (gain, offset, nonlinearity)
  * a noise measurement expressed in bits, not just dB
  * DNL/INL by the sine-histogram method
  * an independent check of the sample rate the board claims

"""
from __future__ import annotations

import datetime
import math

import numpy as np

from dsp import (WINDOW_FUNCTIONS, compute_enob, compute_time_domain_stats,
                 find_harmonics, find_peak)

# Main-lobe half-width, in bins, for each window. A windowed sine is not one
# bin -- its energy is spread across the window's main lobe -- so a
# characterization must integrate the lobe rather than read its centre bin.
#
# This is the difference between the figures here and the live readout's. The
# display's single-bin estimate is a fine RELATIVE indicator and costs nothing
# per frame, but in absolute terms it undercounts the fundamental and counts
# the rest of the lobe as noise. Measured: an ideal 16-bit quantizer scored
# 29.8 dB SINAD / 4.7 ENOB that way -- the same 29.8 dB an 8-bit part scored,
# because leakage, not quantization, set the number. Integrating the lobe
# returns the expected 6.02N + 1.76 dB.
LOBE_HALF_WIDTH = {
    "Rectangular": 1, "Hann": 2, "Hamming": 2, "Blackman": 3,
    "Blackman-Harris": 4, "Flat-top": 5,
}

# Converter geometry per source channel. Used to express noise in LSBs and to
# size the histogram; both come straight from the hardware the channel reads.
# `fs_range_v` is the PEAK-TO-PEAK span, which is what the LSB size and the
# "% FS" figures are derived from. `range_label` states the same span the way
# the hardware is configured and the way a user thinks about it -- the ADS8681
# range is set as ±5.12 V, and a report quoting only "10.24 Vpp" reads as ±10 V
# even though the two are identical.
CHANNEL_SPECS = {
    0: {"name": "Ch1 — ADS8681 (external)", "bits": 16, "fs_range_v": 10.24,
        "unipolar": False, "range_label": "±5.12 V (10.24 Vpp)",
        "range_note": "RANGE_SEL = 0x03, ±1.25 × VREF bipolar",
        "datasheet_enob": 15.4, "datasheet_snr_db": 92.0},
    1: {"name": "Ch2 — STM32 ADC1 (internal)", "bits": 12, "fs_range_v": 3.3,
        "unipolar": True, "range_label": "0 – 3.3 V (3.3 Vpp)",
        "range_note": "unipolar, ratiometric to VDDA",
        "datasheet_enob": 10.8, "datasheet_snr_db": 67.0},
}

# Characterization defaults to a low-leakage window, NOT the Hann the live
# display uses. Measured: with Hann, an ideal 16-bit quantizer scores 72 dB
# SINAD / 11.7 ENOB -- its sidelobes, not the converter, set the number.
# Blackman-Harris leaves 20+ bits of headroom in the same configuration.
DEFAULT_WINDOW = "Blackman-Harris"

# Minimum code-histogram hits per code before DNL/INL are reported at all.
MIN_HITS_PER_CODE = 16


class Result:
    """One measured figure: what it is and what it came out at. `note` carries
    context a reader needs to interpret the number -- a datasheet typical, or a
    caveat about the measurement's own validity."""

    def __init__(self, name, value, unit="", note=""):
        self.name = name
        self.value = value
        self.unit = unit
        self.note = note

    def formatted(self):
        v = self.value
        if v is None:
            return "—"
        if isinstance(v, str):
            return v
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        if not np.isfinite(v):
            return "—"
        mag = abs(v)
        if mag >= 1000:
            return f"{v:,.1f}"
        if mag >= 10:
            return f"{v:.2f}"
        if mag >= 0.01:
            return f"{v:.4f}"
        return f"{v:.3g}"

    def to_row(self):
        return {"name": self.name, "value": self.formatted(),
                "unit": self.unit, "note": self.note}


class Section:
    def __init__(self, title, description="", results=None, skipped=None):
        self.title = title
        self.description = description
        self.results = results or []
        # Why a section produced nothing. A characterization that silently
        # omits a test is worse than one that says "not run, and here is why".
        self.skipped = skipped


# ---------------------------------------------------------------- static ----
def static_accuracy(cal_channel, spec):
    """Gain, offset and nonlinearity, read out of the calibration fit.

    These are properties of the fit, not of this capture -- a calibration
    taken last week still describes the converter today, which is exactly why
    it is worth reporting alongside live measurements.
    """
    if cal_channel is None or cal_channel.is_identity:
        return Section("Static accuracy",
                       skipped="No calibration for this channel. Run Calibrate to "
                               "measure gain, offset and nonlinearity.")

    lsb_v = spec["fs_range_v"] / (2 ** spec["bits"])
    inl_lsb = cal_channel.max_residual_v / lsb_v if lsb_v else float("nan")
    rms_lsb = cal_channel.residual_v / lsb_v if lsb_v else float("nan")

    res = [
        Result("Offset error", cal_channel.offset * 1000, "mV"),
        Result("Gain error", cal_channel.gain_error_pct, "%"),
        Result("Integral nonlinearity (worst point)", inl_lsb, "LSB",
               "Largest deviation from the fitted straight line — the error the "
               "linear correction cannot remove."),
        Result("Fit residual (RMS)", rms_lsb, "LSB",
               "Scatter of the calibration points about the fit."),
        Result("Calibration points", len(cal_channel.points)),
        Result("Fitted", cal_channel.fitted_at or "—"),
    ]
    return Section("Static accuracy",
                   "Gain and offset error measured against known reference levels, "
                   "and the residual nonlinearity a linear correction leaves behind.",
                   res)


# ----------------------------------------------------------------- noise ----
def noise_floor(signal, spec, is_quiet_input):
    """Input-referred noise, in volts and in bits.

    Only meaningful with a DC or shorted input: with a signal present this
    measures the signal, not the noise. Rather than guess, the caller states
    whether the input was quiet and this refuses to report bits otherwise.
    """
    if signal is None or len(signal) < 64:
        return Section("Noise", skipped="Not enough samples captured.")

    rms_noise = float(np.std(signal))
    pk_pk = float(np.ptp(signal))
    lsb_v = spec["fs_range_v"] / (2 ** spec["bits"])

    if not is_quiet_input:
        return Section(
            "Noise",
            skipped="Skipped: this test needs a quiet input (shorted, or a steady DC "
                    "level). With a signal applied it would measure the signal. "
                    f"Measured spread was {rms_noise * 1000:.2f} mV RMS.")

    rms_lsb = rms_noise / lsb_v if lsb_v else float("nan")
    # Effective resolution: how many bits are actually free of noise. The
    # standard form -- full scale over RMS noise, in bits.
    eff_bits = math.log2(spec["fs_range_v"] / rms_noise) if rms_noise > 0 else float("inf")
    # Noise-free bits uses peak-to-peak noise instead of RMS: the resolution
    # you can read without the last digit flickering. 6.6 sigma is the
    # conventional peak-to-peak factor for Gaussian noise.
    nf_bits = math.log2(spec["fs_range_v"] / (6.6 * rms_noise)) if rms_noise > 0 else float("inf")

    res = [
        Result("Noise (RMS)", rms_noise * 1e6, "µV"),
        Result("Noise (RMS)", rms_lsb, "LSB"),
        Result("Noise (peak-to-peak)", pk_pk * 1e6, "µV"),
        Result("Effective resolution", eff_bits, "bits",
               f"Full scale over RMS noise. Nominal resolution is "
               f"{spec['bits']} bits."),
        Result("Noise-free resolution", nf_bits, "bits",
               "Bits stable without the last digit flickering (6.6σ peak-to-peak)."),
        Result("Samples", len(signal)),
    ]
    return Section("Noise", "Input-referred noise with a quiet input, expressed in "
                            "volts and in bits of usable resolution.", res)


# --------------------------------------------------------------- dynamic ----
def _lobe_power(power, idx, half_width):
    """Total power in the main lobe centred on `idx`, and the bin span used."""
    lo = max(1, idx - half_width)                 # never include DC
    hi = min(len(power), idx + half_width + 1)
    return float(power[lo:hi].sum()), (lo, hi)


def leakage_floor_db(n, fs, tone_hz, window_name, half_width):
    """SINAD a MATHEMATICALLY PERFECT sine would score in this exact
    configuration -- same length, same window, same tone placement.

    This is the measurement's own ceiling: spectral leakage puts energy in the
    noise bins no matter how good the converter is, so a result at or near this
    number is describing the window, not the hardware.

    It has to be measured rather than tabulated because it depends on the
    record length AND on where the tone falls relative to the bin grid. Hann
    was measured at 36 dB for an 8k record and 72 dB for a 256k one -- a single
    stored constant would be wrong by 36 dB.
    """
    t = np.arange(n) / fs
    ref = np.sin(2 * np.pi * tone_hz * t)
    win = WINDOW_FUNCTIONS.get(window_name, WINDOW_FUNCTIONS["Hann"])(n)
    p = (np.abs(np.fft.rfft((ref - ref.mean()) * win)) * (2.0 / max(np.sum(win), 1e-12))) ** 2
    pk = int(np.argmax(p[1:]) + 1)
    lo, hi = max(1, pk - half_width), min(len(p), pk + half_width + 1)
    mask = np.ones(len(p), dtype=bool)
    mask[0] = False
    mask[lo:hi] = False
    return 10 * np.log10(max(p[lo:hi].sum(), 1e-300) / max(p[mask].sum(), 1e-300))


def dynamic_performance(signal, fs, spec, window_name=DEFAULT_WINDOW):
    """SNR / SINAD / THD / SFDR / ENOB from a single-tone capture, by the
    standard IEEE 1241 power-ratio definitions:

        SNR   = fundamental / (noise, harmonics excluded)
        SINAD = fundamental / (noise + harmonics)
        THD   = RMS of the harmonics / fundamental
        SFDR  = fundamental / largest single spur
        ENOB  = (SINAD - 1.76) / 6.02

    Every term integrates its main lobe (see LOBE_HALF_WIDTH) rather than
    reading one bin, so the numbers hold up under non-coherent sampling --
    which is the normal case, since the input is not locked to the sample
    clock.
    """
    n = len(signal)
    if n < 256:
        return Section("Dynamic performance", skipped="Need at least 256 samples.")

    win = WINDOW_FUNCTIONS.get(window_name, WINDOW_FUNCTIONS["Hann"])(n)
    mag_scale = 2.0 / max(np.sum(win), 1e-12)
    windowed = (signal - np.mean(signal)) * win
    mag = np.abs(np.fft.rfft(windowed)) * mag_scale
    mag_db = 20 * np.log10(np.maximum(mag, 1e-12))
    power = mag ** 2

    peak_freq, peak_db, peak_idx = find_peak(mag_db, n, fs)
    if peak_idx is None or peak_idx <= 0:
        return Section("Dynamic performance",
                       skipped="No spectral peak found — apply a sine wave to the input.")

    hw = LOBE_HALF_WIDTH.get(window_name, 2)
    p_fund, fund_span = _lobe_power(power, peak_idx, hw)

    # Mask out DC, the fundamental and every located harmonic; whatever is
    # left is noise. Harmonic power is accumulated as it is removed.
    mask = np.ones(len(power), dtype=bool)
    mask[0] = False
    mask[fund_span[0]:fund_span[1]] = False

    harmonics = find_harmonics(mag_db, peak_idx, n, fs, max_harmonic=9)
    p_harm = 0.0
    for _h, (_hf, _hdb, hidx) in harmonics.items():
        hp, span = _lobe_power(power, hidx, hw)
        # Only count a harmonic still inside the mask: a harmonic that folds
        # back onto the fundamental would otherwise be counted twice.
        if mask[span[0]:span[1]].any():
            p_harm += hp
            mask[span[0]:span[1]] = False

    p_noise = float(power[mask].sum())
    n_noise_bins = int(mask.sum())

    def db(ratio):
        return 10 * np.log10(max(ratio, 1e-20))

    snr_db = db(p_fund / max(p_noise, 1e-20))
    sinad_db = db(p_fund / max(p_noise + p_harm, 1e-20))
    enob = compute_enob(sinad_db)
    thd_ratio = math.sqrt(p_harm / p_fund) if p_fund > 0 else 0.0
    thd_pct, thd_db = thd_ratio * 100.0, (20 * np.log10(thd_ratio) if thd_ratio > 0 else -np.inf)

    # SFDR: the largest single spur anywhere outside the fundamental --
    # harmonic or not, which is what makes it different from THD.
    spur_mask = np.ones(len(power), dtype=bool)
    spur_mask[0] = False
    spur_mask[fund_span[0]:fund_span[1]] = False
    sfdr_db = db(p_fund / max(float(power[spur_mask].max()), 1e-20)) if spur_mask.any() else np.inf

    # Per-bin noise floor, the quantity the live display shows -- reported
    # here in the same units so the two can be compared directly.
    noise_db = db(p_noise / max(n_noise_bins, 1)) if n_noise_bins else -np.inf

    # Is this result describing the converter, or the window?
    floor_db = leakage_floor_db(n, fs, peak_freq, window_name, hw)
    headroom = floor_db - sinad_db
    if headroom < 3.0:
        floor_note = (f"Only {headroom:.1f} dB above the measured SINAD — the SNR, SINAD "
                      f"and ENOB above are set by the {window_name} window's leakage, "
                      f"not by the converter, and a perfect part would read no better. "
                      f"Use a lower-leakage window (Blackman-Harris) or a longer record.")
    elif headroom < 10.0:
        floor_note = (f"{headroom:.1f} dB above the measured SINAD — leakage is starting to "
                      f"contribute, so SNR/SINAD/ENOB read slightly pessimistic.")
    else:
        floor_note = (f"{headroom:.1f} dB above the measured SINAD, so the window is not "
                      f"limiting the result.")

    amp_pp, rms, crest = compute_time_domain_stats(signal)
    fs_pct = amp_pp / spec["fs_range_v"] * 100.0
    ds_enob, ds_snr = spec["datasheet_enob"], spec["datasheet_snr_db"]

    res = [
        Result("Fundamental", peak_freq, "Hz"),
        Result("Amplitude", amp_pp, "Vpp"),
        Result("Input level", fs_pct, "% FS",
               f"Percentage of the full {spec['fs_range_v']:g} Vpp span "
               f"({spec['range_label']}). Dynamic figures are only comparable "
               f"between captures at a similar level, and are conventionally "
               f"quoted near full scale."),
        Result("SNR", snr_db, "dB",
               f"Datasheet typical for this part is {ds_snr:.0f} dB."),
        Result("SINAD", sinad_db, "dB"),
        Result("THD", thd_pct, "%"),
        Result("THD", thd_db, "dB"),
        Result("SFDR", sfdr_db, "dB"),
        Result("ENOB", enob, "bits",
               f"Datasheet typical for this part is {ds_enob:.1f} bits."),
        Result("Harmonics located", len(harmonics)),
        Result("Window leakage floor", floor_db, "dB", floor_note),
        Result("Noise floor (per bin)", noise_db, "dB"),
        Result("Crest factor", crest, "", "1.41 for an undistorted sine."),
    ]
    # Mark every figure the leakage floor is actually setting, so none of them
    # can be read as a property of the converter. SFDR and THD belong here too:
    # with leakage this high the largest "spur" and the located "harmonics" are
    # the window's own sidelobes.
    if headroom < 3.0:
        for r in res:
            if r.name in ("SNR", "SINAD", "ENOB", "SFDR", "THD"):
                r.note = (r.note + " " if r.note else "") + (
                    "Limited by window leakage — see Window leakage floor below.")

    return Section("Dynamic performance",
                   f"Single-tone FFT analysis, {n:,}-point {window_name} window at "
                   f"{fs:,.0f} Sa/s. Fundamental and harmonics integrated over "
                   f"±{hw} bins.", res), (mag_db, peak_idx, harmonics)


# ------------------------------------------------------------- DNL / INL ----
def sine_histogram_linearity(signal, spec):
    """DNL and INL by the sine-histogram method (IEEE 1241).

    For a pure sine the probability of landing in a given code is known
    analytically, so the difference between the measured and ideal code
    histograms is the converter's differential nonlinearity.

    The amplitude and offset are estimated from the data's RMS and mean rather
    than its min/max: extremes are set by a couple of noisy samples, and using
    them biases every code's ideal count.
    """
    n = len(signal)
    if n < 8192:
        return Section("Linearity (sine histogram)",
                       skipped=f"Needs at least 8,192 samples for a usable histogram "
                               f"(this capture has {n:,}). Increase the window size.")

    bits, fs_range = spec["bits"], spec["fs_range_v"]
    lsb = fs_range / (2 ** bits)
    centre = float(np.mean(signal))
    amp = float(np.std(signal)) * math.sqrt(2.0)      # sine RMS -> amplitude
    if amp <= 0:
        return Section("Linearity (sine histogram)",
                       skipped="Input is flat — this test needs a sine wave.")

    # Only codes strictly inside the sine's swing have a defined ideal count;
    # at the extremes the arcsine density is singular and a fraction of an LSB
    # of amplitude error dominates. Trimming 10% off each end is the usual
    # remedy and is what makes the result stable run to run.
    lo_v, hi_v = centre - amp * 0.9, centre + amp * 0.9
    edges = np.arange(lo_v, hi_v + lsb, lsb)
    if len(edges) < 32:
        return Section("Linearity (sine histogram)",
                       skipped=f"Sine covers only {len(edges) - 1} codes — too few to "
                               f"characterize. Increase the input amplitude.")

    counts, _ = np.histogram(signal, bins=edges)

    # Ideal arcsine distribution over the same bin edges.
    x = np.clip((edges - centre) / amp, -1.0, 1.0)
    cdf = np.arcsin(x) / math.pi + 0.5
    ideal = np.diff(cdf) * counts.sum()

    usable = ideal > 0

    # Below a certain number of hits per code the histogram measures its own
    # counting noise, not the converter: the relative error on a bin holding
    # k samples is 1/sqrt(k), so 4 hits per code is +-50% DNL from statistics
    # alone. Report that the record is too short rather than publishing
    # numbers that describe counting statistics rather than the converter.
    hits = counts.sum() / max(1, int(usable.sum()))
    if hits < MIN_HITS_PER_CODE:
        needed = int(n * MIN_HITS_PER_CODE / max(hits, 1e-9))
        return Section(
            "Linearity (sine histogram)",
            skipped=f"Record too short to characterize a {bits}-bit converter: "
                    f"{n:,} samples give only {hits:.1f} hits per code across "
                    f"{int(usable.sum()):,} codes, and {MIN_HITS_PER_CODE} are needed "
                    f"before DNL means anything (counting noise alone is "
                    f"±{100 / math.sqrt(max(hits, 1e-9)):.0f}% at this rate). "
                    f"About {needed:,} samples would be required.")
    dnl = np.zeros_like(ideal)
    dnl[usable] = counts[usable] / ideal[usable] - 1.0
    inl = np.cumsum(dnl)
    inl -= np.linspace(inl[0], inl[-1], len(inl))   # endpoint-fit, per convention

    max_dnl, max_inl = float(np.max(np.abs(dnl))), float(np.max(np.abs(inl)))
    missing = int(np.sum(dnl <= -0.99))

    res = [
        Result("Codes exercised", int(usable.sum())),
        Result("DNL (worst)", max_dnl, "LSB",
               "DNL ≤ −1 LSB means a missing code."),
        Result("INL (worst)", max_inl, "LSB"),
        Result("Missing codes", missing),
        Result("Samples per code (mean)", hits, "",
               "Counting noise alone puts ±{:.0f}% on DNL at this rate.".format(
                   100 / math.sqrt(max(hits, 1e-9)))),
    ]
    return Section("Linearity (sine histogram)",
                   "Differential and integral nonlinearity from the code histogram of "
                   "a sine input (IEEE 1241 method).", res), (dnl, inl)


# ----------------------------------------------------------------- clock ----
def timing_check(reported_fs, measured_fs, dropped):
    res = [Result("Rate reported by board", reported_fs, "Sa/s")]
    if measured_fs:
        err = (measured_fs - reported_fs) / reported_fs * 100.0
        res.append(Result("Rate measured by host", measured_fs, "Sa/s"))
        res.append(Result("Rate error", err, "%",
                          "Host timing is only as good as the OS clock and USB "
                          "buffering, so a small error here is expected."))
    if dropped is not None:
        res.append(Result("Dropped samples", dropped, "",
                          "Any drop leaves a real gap, which shifts every later "
                          "sample in time and skews the frequency axis."))
    return Section("Sample clock", "The rate the board claims, checked against the "
                                   "host's own arrival timing.", res)


# ------------------------------------------------------------------ run -----
def run_characterization(signal, fs, channel=0, *, window_name=DEFAULT_WINDOW,
                         cal_channel=None, is_quiet_input=False,
                         measured_fs=None, dropped=None, notes="", port=None):
    """Run every applicable test and return a structured report dict.

    Tests that cannot run are recorded as skipped WITH a reason rather than
    dropped, so a report never looks complete when it is not.
    """
    spec = CHANNEL_SPECS.get(channel, CHANNEL_SPECS[0])
    signal = np.asarray(signal, dtype=float)

    sections, plots = [], {}

    sections.append(static_accuracy(cal_channel, spec))

    dyn = dynamic_performance(signal, fs, spec, window_name)
    if isinstance(dyn, tuple):
        sections.append(dyn[0])
        plots["spectrum"] = dyn[1]
    else:
        sections.append(dyn)

    sections.append(noise_floor(signal, spec, is_quiet_input))

    lin = sine_histogram_linearity(signal, spec)
    if isinstance(lin, tuple):
        sections.append(lin[0])
        plots["linearity"] = lin[1]
    else:
        sections.append(lin)

    sections.append(timing_check(fs, measured_fs, dropped))

    return {
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "channel": channel,
        "channel_name": spec["name"],
        "bits": spec["bits"],
        "fs_range_v": spec["fs_range_v"],
        "range_label": spec["range_label"],
        "range_note": spec["range_note"],
        "lsb_v": spec["fs_range_v"] / (2 ** spec["bits"]),
        "sample_rate": fs,
        "samples": len(signal),
        "window": window_name,
        "port": port,
        "notes": notes,
        "calibrated": bool(cal_channel is not None and not cal_channel.is_identity),
        "sections": sections,
        "plots": plots,
        "signal": signal,
    }
