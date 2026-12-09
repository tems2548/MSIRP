"""Pure signal-processing math for the FFT test bench: synthetic waveform
generation, FFT window functions, peak/harmonic detection, and the derived
measurements (SNR, SINAD, THD, ENOB, noise density, duty cycle, cepstrum,
Goertzel, pulse timing). No Qt or serial-port dependencies -- everything
here is a plain function/array in, value/array out, so the test suite
exercises it directly without needing a running GUI.
"""
import numpy as np

WAVE_TYPES = ["demo", "sine", "chirp", "square", "sawtooth", "noise"]


def _cosine_sum_window(n, coeffs):
    """Generic cosine-sum window: coeffs[0] - coeffs[1]*cos(2*pi*k/(n-1)) +
    coeffs[2]*cos(4*pi*k/(n-1)) - ... Covers Hann/Hamming/Blackman/
    Blackman-Harris/flat-top, which are all members of this family."""
    k = np.arange(n)
    w = np.zeros(n)
    for i, c in enumerate(coeffs):
        sign = -1.0 if i % 2 else 1.0
        w += sign * c * np.cos(2 * np.pi * i * k / (n - 1))
    return w


# Each window trades frequency resolution (narrow main lobe) against
# amplitude/SFDR accuracy (low sidelobes, wide main lobe) differently:
# Rectangular has the narrowest main lobe but leaks badly; flat-top has a
# very wide main lobe but the flattest passband, so it's the standard
# choice when you need an accurate amplitude reading rather than to
# resolve closely-spaced tones. Coefficients match scipy.signal.windows
# so results are the same as elsewhere without adding a scipy dependency.
WINDOW_FUNCTIONS = {
    "Hann": lambda n: np.hanning(n),
    "Hamming": lambda n: np.hamming(n),
    "Blackman": lambda n: np.blackman(n),
    "Blackman-Harris": lambda n: _cosine_sum_window(n, [0.35875, 0.48829, 0.14128, 0.01168]),
    "Flat-top": lambda n: _cosine_sum_window(n, [0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368]),
    "Rectangular": lambda n: np.ones(n),
}


def sweep_phase(t, f_lo, f_hi, period):
    """Closed-form phase for a frequency that sweeps sinusoidally between
    f_lo and f_hi with the given period, evaluated at absolute time t so it
    stays continuous across chunk boundaries."""
    fc = (f_hi + f_lo) / 2.0
    fd = (f_hi - f_lo) / 2.0
    w = 2 * np.pi / period
    return 2 * np.pi * fc * t + fd * period * (1 - np.cos(w * t))


def generate_chunk(wave, start_n, n, fs, freq, freq2, sweep_period, noise_level):
    t = (start_n + np.arange(n)) / fs

    if wave == "sine":
        s = np.sin(2 * np.pi * freq * t)
    elif wave == "chirp":
        s = np.sin(sweep_phase(t, freq, freq2, sweep_period))
    elif wave == "square":
        s = np.sign(np.sin(2 * np.pi * freq * t))
    elif wave == "sawtooth":
        s = 2 * (t * freq - np.floor(0.5 + t * freq))
    elif wave == "noise":
        s = np.zeros(n)
    elif wave == "demo":
        s = (
            0.6 * np.sin(2 * np.pi * 6 * t)
            + 0.4 * np.sin(2 * np.pi * 14 * t)
            + 0.5 * np.sin(sweep_phase(t, 20, 80, 8.0))
        )
    else:
        raise ValueError(f"unknown wave type {wave!r}")

    if noise_level > 0:
        s = s + np.random.normal(0.0, noise_level, n)
    return s


def parabolic_interpolation(mag_db, idx):
    """Quadratic fit through the bin at idx and its two neighbors.

    FFT bin spacing is coarse, so the raw argmax lands on whichever bin
    happens to be closest to the true tone frequency, off by up to half a
    bin. Fitting a parabola through the (log-magnitude) peak and its
    neighbors gives a sub-bin estimate of the true peak location and
    amplitude without needing a larger FFT.

    Returns (interpolated_bin, interpolated_value_db).
    """
    n = len(mag_db)
    if idx <= 0 or idx >= n - 1:
        return float(idx), mag_db[idx]
    alpha, beta, gamma = mag_db[idx - 1], mag_db[idx], mag_db[idx + 1]
    denom = alpha - 2 * beta + gamma
    if denom == 0:
        return float(idx), beta
    p = 0.5 * (alpha - gamma) / denom
    peak_bin = idx + p
    peak_val = beta - 0.25 * (alpha - gamma) * p
    return peak_bin, peak_val


def find_peak(mag_db, window_size, fs):
    """Locate the dominant tone (skipping DC) with sub-bin accuracy."""
    idx = int(np.argmax(mag_db[1:]) + 1)
    peak_bin, peak_val = parabolic_interpolation(mag_db, idx)
    freq = peak_bin * fs / window_size
    return freq, peak_val, idx


def find_harmonic(mag_db, fundamental_bin, window_size, fs, harmonic_number=2, search_radius=3):
    """Look for a harmonic near harmonic_number * fundamental_bin.

    Real tones rarely land on an exact integer multiple of the fundamental
    bin, so this searches a small window around the expected location for
    the local max, then refines it the same way as find_peak.
    """
    target_bin = fundamental_bin * harmonic_number
    n = len(mag_db)
    if target_bin < 1 or target_bin >= n - 1:
        return None
    lo = max(1, int(round(target_bin)) - search_radius)
    hi = min(n - 1, int(round(target_bin)) + search_radius + 1)
    local_idx = lo + int(np.argmax(mag_db[lo:hi]))
    peak_bin, peak_val = parabolic_interpolation(mag_db, local_idx)
    freq = peak_bin * fs / window_size
    return freq, peak_val, local_idx


def compute_snr(mag, peak_idx, harmonic_indices=(), exclude_radius=2):
    """Fundamental peak power vs. average noise-floor power.

    The bins around the fundamental and *every* given harmonic are
    excluded from the noise floor estimate, since they carry real
    (deterministic) signal, not noise; DC is excluded too. This is what
    distinguishes SNR from SINAD (see compute_sinad, which deliberately
    leaves harmonics in) -- excluding only one harmonic (as an earlier
    version of this function did, passing just the 2nd) let real energy
    from the 3rd, 4th, ... harmonics leak into the "noise" floor for any
    harmonic-rich signal. Verified this matters a lot: for a square wave,
    excluding just the 2nd harmonic read ~38dB SNR; excluding the full
    located set (up to Nyquist) reads ~52dB for the same signal -- a 14dB
    error from real, deterministic harmonic content being miscounted as
    noise.

    Returns (snr_db, noise_floor_db).
    """
    power = mag ** 2
    n = len(power)
    mask = np.ones(n, dtype=bool)
    mask[0] = False
    for idx in (peak_idx, *harmonic_indices):
        if idx is None:
            continue
        lo, hi = max(0, idx - exclude_radius), min(n, idx + exclude_radius + 1)
        mask[lo:hi] = False
    noise_floor = power[mask].mean() if mask.any() else 1e-20
    signal_power = power[peak_idx]
    noise_floor_db = 10 * np.log10(max(noise_floor, 1e-20))
    # Floor the numerator too: a silent or DC-only input makes
    # signal_power exactly 0, and log10(0) warns and yields -inf. Reached
    # whenever a steady DC level is applied, e.g. during calibration.
    snr_db = 10 * np.log10(max(signal_power, 1e-20) / max(noise_floor, 1e-20))
    return snr_db, noise_floor_db


def find_harmonics(mag_db, fundamental_bin, window_size, fs, max_harmonic=5, search_radius=3):
    """Locate harmonics 2..max_harmonic in a single pass.

    The on-screen 2nd-harmonic reading and the THD calculation both need
    harmonic locations; computing them once here and sharing the result
    avoids running find_harmonic for h=2 twice per frame.

    Returns {harmonic_number: (freq, db, idx)} for whichever harmonics were
    found (some may be missing near/above Nyquist).
    """
    results = {}
    for h in range(2, max_harmonic + 1):
        result = find_harmonic(mag_db, fundamental_bin, window_size, fs, harmonic_number=h, search_radius=search_radius)
        if result is not None:
            results[h] = result
    return results


def find_second_peak(mag_db, primary_idx, window_size, fs, exclude_radius=2):
    """Locate the second-strongest independent spectral component, with
    sub-bin accuracy — for multi-tone signals where a second tone isn't
    harmonically related to the first (an arbitrary frequency, unlike
    find_harmonic which only searches near integer multiples of the
    fundamental). DC and the primary peak's own bins are excluded.

    Returns (freq, db, idx), or None if nothing else is present.
    """
    n = len(mag_db)
    mask = np.ones(n, dtype=bool)
    mask[0] = False
    lo, hi = max(0, primary_idx - exclude_radius), min(n, primary_idx + exclude_radius + 1)
    mask[lo:hi] = False
    if not mask.any():
        return None
    masked_positions = np.flatnonzero(mask)
    idx = int(masked_positions[np.argmax(mag_db[mask])])
    peak_bin, peak_val = parabolic_interpolation(mag_db, idx)
    freq = peak_bin * fs / window_size
    return freq, peak_val, idx


def compute_sfdr(mag_db, peak_idx, window_size, fs, exclude_radius=2):
    """Spurious-Free Dynamic Range: dB gap between the fundamental peak and
    the next-largest spectral component (DC and the fundamental's own bins
    excluded) — how far the signal sits above its worst spur, whether
    that spur is a harmonic, an unrelated second tone, or noise.
    """
    second = find_second_peak(mag_db, peak_idx, window_size, fs, exclude_radius)
    if second is None:
        return np.inf
    _freq, spur_db, _idx = second
    return mag_db[peak_idx] - spur_db


def compute_time_domain_stats(buffer):
    """Peak-to-peak amplitude, RMS, and crest factor (zero-to-peak / RMS —
    how "peaky" the waveform is; ~1.41 for a sine, higher for impulsive
    signals) of the current time-domain window."""
    amplitude_pp = buffer.max() - buffer.min()
    rms = float(np.sqrt(np.mean(buffer ** 2)))
    peak = float(np.max(np.abs(buffer)))
    crest_factor = peak / rms if rms > 0 else np.inf
    return amplitude_pp, rms, crest_factor


def compute_duty_cycle(buffer):
    """Percentage of samples above the buffer's own midlevel (0V in live
    mode, since it's already AC-coupled by the caller; synthetic
    waveforms are zero-mean by construction). Most meaningful for
    square/PWM-like signals -- a symmetric sine naturally comes out near
    50%."""
    if len(buffer) == 0:
        return 0.0
    return float(np.mean(buffer > 0.0) * 100.0)


def classify_waveform(mag, peak_idx, harmonics, noise_floor_db, crest_factor):
    """Best-effort waveform-shape hint from crest factor and which
    harmonics carry real energy above the noise floor. Heuristic, not
    authoritative: real-world noise, asymmetry, and bandwidth limiting can
    all fool it. Square/sawtooth/triangle waves have distinct, well-known
    harmonic signatures (odd-only vs. odd+even, and how fast the harmonic
    amplitudes fall off), which is what this keys off rather than crest
    factor alone (crest factor alone can't tell a triangle from a sine).
    """
    peak_db = 20 * np.log10(mag[peak_idx] + 1e-12)
    if peak_db < noise_floor_db + 6:
        return "No clear signal"

    def rel_db(h):
        result = harmonics.get(h)
        if result is None:
            return None
        _freq, h_db, _idx = result
        return h_db - peak_db

    h2, h3, h4, h5 = rel_db(2), rel_db(3), rel_db(4), rel_db(5)
    margin = noise_floor_db - peak_db + 6  # "at least 6dB above the noise floor", relative to peak

    def present(x):
        return x is not None and x > margin

    odd_present = present(h3) or present(h5)
    even_present = present(h2) or present(h4)

    if not odd_present and not even_present:
        # No measurable harmonics could also just mean "noisy signal with
        # a random peak, no real periodic content" -- a true sine's crest
        # factor should be close to sqrt(2) ~= 1.41.
        return "Sine wave" if 1.0 <= crest_factor <= 2.2 else "Sine-like / noisy"
    if even_present and odd_present:
        return "Sawtooth wave"
    if odd_present:
        # Square's odd harmonics fall off as 1/n (3rd ~ -9.5dB); triangle's
        # fall off much faster, as 1/n^2 (3rd ~ -19dB) -- a clear gap to
        # threshold on.
        if h3 is not None and h3 < -15:
            return "Triangle wave"
        return "Square wave"
    return "Complex / harmonic-rich"


def compute_noise_metrics(power_avg, mag_scale, window_func, window_size, fs, mask):
    """Three related but distinct noise readings, over the given (already
    signal-excluding) bin mask:

    - rms_noise: representative per-bin RMS amplitude (V) -- the
      linear-volts version of noise_floor_db (verified:
      20*log10(rms_noise) == noise_floor_db exactly).
    - density: amplitude spectral density (V/sqrt(Hz)), noise normalized
      to a 1 Hz bandwidth, for comparing against datasheet noise specs.
      Needs the window's *noise* gain (sum(w^2)), not the *coherent*
      (tone) gain mag_scale uses for amplitude accuracy -- conflating the
      two overstated the integrated RMS below by ~40% in testing before
      this conversion was added.
    - integrated: total broadband RMS noise (V) across all masked bins --
      what a true-RMS meter would read looking at just the noise.

    Verified against synthetic white noise of a known RMS level (frame-
    averaged like real usage): integrated RMS converged to within 0.1% of
    the injected value, and density to within 1%.
    """
    if not mask.any():
        return 0.0, 0.0, 0.0

    rms_noise = float(np.sqrt(np.mean(power_avg[mask])))

    win_power = np.sum(window_func ** 2)
    psd = power_avg / (mag_scale ** 2) * 2.0 / (fs * win_power)
    delta_f = fs / window_size
    noise_psd = psd[mask]
    density = float(np.sqrt(np.mean(noise_psd)))
    integrated = float(np.sqrt(np.sum(noise_psd) * delta_f))
    return rms_noise, density, integrated


def format_density(density_v):
    """Auto-scaled V/sqrt(Hz) -> the most readable of nV, uV, or mV per
    sqrt(Hz), matching how real noise-analysis tools present this."""
    if density_v < 1e-6:
        return f"{density_v * 1e9:7.2f} nV/rtHz"
    if density_v < 1e-3:
        return f"{density_v * 1e6:7.2f} uV/rtHz"
    return f"{density_v * 1e3:7.2f} mV/rtHz"


def compute_sinad(mag, peak_idx, exclude_radius=2):
    """Signal-to-Noise-and-Distortion: fundamental power vs. everything else
    in the spectrum (noise floor AND harmonics together), unlike SNR which
    excludes harmonics. This is what ENOB is derived from.
    """
    power = mag ** 2
    n = len(power)
    mask = np.ones(n, dtype=bool)
    mask[0] = False  # DC
    lo, hi = max(0, peak_idx - exclude_radius), min(n, peak_idx + exclude_radius + 1)
    mask[lo:hi] = False  # fundamental itself
    signal_power = power[peak_idx]
    noise_and_distortion_power = power[mask].sum()
    # Numerator floored for the same reason as in compute_snr().
    return 10 * np.log10(max(signal_power, 1e-20)
                         / max(noise_and_distortion_power, 1e-20))


def compute_enob(sinad_db):
    """Effective Number of Bits: the standard SINAD -> ENOB conversion used
    to characterize real-world ADC resolution."""
    return (sinad_db - 1.76) / 6.02


def compute_thd(mag, peak_idx, harmonics):
    """Total Harmonic Distortion: RMS of the given harmonics relative to
    the fundamental amplitude, as a percentage and in dB.

    Takes a harmonics dict from find_harmonics rather than searching
    again. Callers should pass the *complete* set of located harmonics up
    to Nyquist (not just the 2nd-5th shown on screen) -- truncating to
    2-5 silently under-reports THD for harmonic-rich signals: verified
    ~39% vs. a more complete ~47% for a square wave (ideal square wave
    THD with infinite harmonics is ~48.3%), and ~68% vs. ~79% for a
    sawtooth. update_frame() computes one full up-to-60th-harmonic set
    and reuses it both here and for the noise floor exclusion mask, so
    this is "for free" as far as extra FFT/search work goes.

    Returns (None, None) if harmonics is empty. This happens once the
    fundamental is high enough that even the 2nd harmonic falls above
    Nyquist (fs/2) -- there's no harmonic content left in the sampled band
    to measure at all, a hard physical limit of FFT analysis, not a bug.
    Reporting 0% in that case would misleadingly claim a verified-clean
    signal instead of "couldn't be measured".
    """
    if not harmonics:
        return None, None
    fundamental_mag = mag[peak_idx]
    if fundamental_mag <= 0:
        return 0.0, -np.inf
    harmonic_power_sum = sum(mag[idx] ** 2 for (_, _, idx) in harmonics.values())
    thd_ratio = np.sqrt(harmonic_power_sum) / fundamental_mag
    thd_percent = thd_ratio * 100
    thd_db = 20 * np.log10(thd_ratio) if thd_ratio > 0 else -np.inf
    return thd_percent, thd_db


def compute_real_cepstrum(spectrum, window_size):
    """Real cepstrum: IFFT(log|FFT(x)|), i.e. the "spectrum of a spectrum".

    A strong peak at quefrency tau means the log-magnitude spectrum itself
    has periodic structure with period 1/tau -- e.g. evenly-spaced
    harmonics (pitch/fundamental period detection) or a delayed copy of the
    signal added to itself (echo detection). This is information a plain
    magnitude spectrum can't separate from the overall spectral envelope
    shape.

    Reuses the rfft spectrum already computed for the main display rather
    than running a second forward FFT: the full-length complex spectrum a
    real signal would produce is exactly recoverable from the rfft half via
    conjugate symmetry, so only the log-magnitude needs mirroring before
    the (unavoidable) inverse FFT.
    """
    log_mag_half = np.log(np.abs(spectrum) + 1e-12)
    if window_size % 2 == 0:
        log_mag_full = np.concatenate([log_mag_half, log_mag_half[-2:0:-1]])
    else:
        log_mag_full = np.concatenate([log_mag_half, log_mag_half[:0:-1]])
    return np.real(np.fft.ifft(log_mag_full))


def find_cepstrum_peak(cepstrum, fs, min_quefrency_samples=8):
    """Locate the dominant quefrency peak, skipping the first few samples.

    Low-quefrency bins reflect the slowly-varying overall spectral
    envelope shape (not periodicity), so they'd otherwise always dominate
    and mask any genuine periodic structure -- min_quefrency_samples
    excludes that region the same way find_peak excludes DC.

    Returns (quefrency_s, equivalent_freq_hz, amplitude, idx), or None if
    the search range is empty (pathologically small window).
    """
    n = len(cepstrum) // 2
    if n <= min_quefrency_samples:
        return None
    idx = int(np.argmax(cepstrum[min_quefrency_samples:n])) + min_quefrency_samples
    quefrency_s = idx / fs
    equivalent_freq_hz = fs / idx
    return quefrency_s, equivalent_freq_hz, float(cepstrum[idx]), idx


def compute_goertzel(windowed_signal, target_freq, fs, mag_scale):
    """Goertzel algorithm: the DFT coefficient at one specific target
    frequency, without computing (or needing the fixed bin grid of) a full
    FFT.

    Classic hardware Goertzel is a 2nd-order IIR recursion evaluated one
    sample at a time, valued on embedded/fixed-point targets because it
    avoids a full FFT's log(N) passes when only a handful of frequencies
    matter. A per-sample Python loop over a multi-thousand-sample window
    every UI frame would be far slower than numpy here, so this computes
    the mathematically identical result (both are the exact DFT value
    X(k) at the same target bin -- verified: matches np.fft.rfft's own bin
    to within float error when target_freq lands exactly on an FFT bin)
    via one vectorized dot product instead of the recursive loop.

    Unlike reading an FFT bin, target_freq isn't restricted to the FFT's
    fixed fs/N grid spacing -- k = target_freq * n / fs is evaluated as a
    real (non-integer) number, so a known tone (mains hum, a DTMF digit, a
    specific frequency of interest) can be measured exactly rather than
    via the nearest quantized bin.

    windowed_signal must already have the same window function applied as
    the main spectrum, for a consistent (comparable) amplitude scale via
    mag_scale.
    """
    n = len(windowed_signal)
    k = target_freq * n / fs
    sample_idx = np.arange(n)
    w = 2 * np.pi * k / n
    real = np.dot(windowed_signal, np.cos(w * sample_idx))
    imag = -np.dot(windowed_signal, np.sin(w * sample_idx))
    magnitude = np.sqrt(real ** 2 + imag ** 2) * mag_scale
    return magnitude


def parse_goertzel_targets(text, fs):
    """Comma-separated frequency list -> sorted list of valid targets
    (0 < f < Nyquist). Silently drops unparseable tokens and out-of-range
    values rather than erroring, so a user mid-edit (trailing comma,
    partial number) doesn't get an exception on every keystroke."""
    targets = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            f = float(token)
        except ValueError:
            continue
        if 0 < f < fs / 2:
            targets.append(f)
    return sorted(targets)


def _threshold_crossings(buffer, fs, level):
    """Sample indices where buffer crosses `level`, refined to a sub-sample
    time via linear interpolation between the two straddling samples.

    Returns (times_s, directions) where directions[i] is +1 for a rising
    crossing (below to above) and -1 for falling -- used both for the 50%
    crossings (period/duty/pulse-width) and the 10%/90% crossings
    (rise/fall time) by compute_pulse_metrics().
    """
    above = buffer > level
    edge_idx = np.flatnonzero(np.diff(above.astype(np.int8)))
    times, directions = [], []
    for i in edge_idx:
        y0, y1 = buffer[i], buffer[i + 1]
        if y1 == y0:
            continue
        frac = (level - y0) / (y1 - y0)
        times.append((i + frac) / fs)
        directions.append(1 if y1 > y0 else -1)
    return np.array(times), np.array(directions)


def compute_pulse_metrics(buffer, fs):
    """Oscilloscope-style pulse measurements via threshold crossings
    (50% for period/duty/pulse-width, 10%/90% for rise/fall time),
    sub-sample-interpolated for accuracy well below one sample period.

    Meaningful for square/pulse/PWM-like signals; a smooth sine will still
    produce a period/frequency/~50% duty reading (its "edges" are just the
    steepest part of the curve), but rise/fall time there reflects the
    sine's slope near the midpoint rather than a true edge speed.

    Returns None if the window is flat (no amplitude range to threshold)
    or doesn't contain enough edges to measure a full period.
    """
    lo, hi = float(buffer.min()), float(buffer.max())
    span = hi - lo
    if span <= 0:
        return None

    t50, dir50 = _threshold_crossings(buffer, fs, lo + 0.5 * span)
    rising = t50[dir50 == 1]
    falling = t50[dir50 == -1]
    if len(rising) < 2 and len(falling) < 2:
        return None

    # Period from consecutive same-direction edges (falls back to falling
    # edges if the window happens to catch only one rising edge).
    periods = np.diff(rising) if len(rising) >= 2 else np.diff(falling)
    period = float(np.mean(periods))
    frequency = 1.0 / period if period > 0 else np.nan

    def paired_gaps(starts, ends):
        gaps = []
        for s in starts:
            later = ends[ends > s]
            if len(later):
                gaps.append(later[0] - s)
        return float(np.mean(gaps)) if gaps else np.nan

    high_time = paired_gaps(rising, falling)
    low_time = paired_gaps(falling, rising)
    duty_percent = (high_time / period * 100.0) if (period > 0 and not np.isnan(high_time)) else np.nan

    t10, dir10 = _threshold_crossings(buffer, fs, lo + 0.1 * span)
    t90, dir90 = _threshold_crossings(buffer, fs, lo + 0.9 * span)

    def edge_speed(cross_first, cross_second):
        # cross_second times matched to the nearest preceding cross_first
        # time -- i.e. the 10%->90% (or 90%->10%) transition of one edge.
        deltas = []
        for t2 in cross_second:
            earlier = cross_first[cross_first < t2]
            if len(earlier):
                deltas.append(t2 - earlier[-1])
        return float(np.mean(deltas)) if deltas else np.nan

    rise_time = edge_speed(t10[dir10 == 1], t90[dir90 == 1])
    fall_time = edge_speed(t90[dir90 == -1], t10[dir10 == -1])

    return {
        "duty_percent": duty_percent,
        "high_time": high_time,
        "low_time": low_time,
        "rise_time": rise_time,
        "fall_time": fall_time,
        "pulse_width": high_time,  # positive pulse width -- same quantity as HIGH time, standard scope terminology
        "period": period,
        "frequency": frequency,
    }


# ---------------------------------------------------------------------------
# Digital filtering
# ---------------------------------------------------------------------------
# Windowed-sinc FIR rather than an IIR biquad, for two reasons that matter in a
# measurement instrument:
#   * Linear phase. A symmetric FIR delays every frequency equally, so the
#     displayed waveform keeps its shape; an IIR would smear edges and skew
#     phase readings.
#   * No scipy. np.convolve covers the whole implementation, keeping this
#     module's existing numpy-only dependency (same reason the window
#     coefficients above are spelled out by hand).
# The cost is a group delay of (numtaps-1)/2 samples, which shifts the time
# trace slightly. It does not affect magnitude spectra or any of the derived
# metrics.

FILTER_MODES = ("Off", "Low-pass", "High-pass", "Band-pass", "Band-stop")

# Tap counts offered in the UI. More taps = sharper transition, longer delay.
FILTER_TAP_CHOICES = (31, 63, 127, 255, 511)


def design_fir(mode, fs, f_low, f_high, numtaps=127):
    """Design a windowed-sinc FIR and return its taps (or None for no filter).

    mode     -- one of FILTER_MODES
    fs       -- sample rate (Hz)
    f_low    -- cutoff for Low-/High-pass; lower edge for Band-pass/-stop
    f_high   -- upper edge for Band-pass/-stop (ignored otherwise)
    numtaps  -- forced odd so the filter is Type I (integer group delay)

    Returns None when the request is degenerate (mode Off, non-positive fs,
    a cutoff at/above Nyquist for a low-pass, an inverted band, ...) so the
    caller can simply skip filtering rather than special-casing each one.
    """
    if mode not in FILTER_MODES or mode == "Off" or fs <= 0:
        return None

    nyq = fs / 2.0
    numtaps = max(3, int(numtaps)) | 1          # odd -> symmetric, integer delay
    n = np.arange(numtaps)
    center = (numtaps - 1) / 2.0
    win = np.hamming(numtaps)

    def lowpass(fc_hz):
        # Normalised cutoff in cycles/sample; np.sinc(x) is sin(pi x)/(pi x).
        ft = float(fc_hz) / fs
        h = 2.0 * ft * np.sinc(2.0 * ft * (n - center)) * win
        s = h.sum()
        return h / s if s != 0 else h

    def spectral_inverse(h):
        # All-pass minus the low-pass -> the complementary high-pass/band-stop.
        inv = -h.copy()
        inv[int(center)] += 1.0
        return inv

    if mode == "Low-pass":
        if not (0 < f_low < nyq):
            return None
        return lowpass(f_low)

    if mode == "High-pass":
        if not (0 < f_low < nyq):
            return None
        return spectral_inverse(lowpass(f_low))

    # Band modes need a valid, non-inverted band inside (0, Nyquist).
    lo, hi = float(f_low), float(f_high)
    if lo > hi:
        lo, hi = hi, lo
    if not (0 < lo < hi < nyq):
        return None

    band = lowpass(hi) - lowpass(lo)             # band-pass
    return band if mode == "Band-pass" else spectral_inverse(band)


class StreamFilter:
    """Applies FIR taps to a live sample stream, chunk by chunk.

    Keeps the tail of the previous chunk so successive calls join seamlessly:
    filtering each frame independently would inject a discontinuity at every
    frame boundary, which shows up as a broadband smear in the spectrum.
    """

    def __init__(self):
        self.taps = None
        self._tail = np.zeros(0)

    def configure(self, taps):
        """Install new taps (or None to pass through). Resets continuity state,
        since old tail samples are meaningless to a differently-shaped filter."""
        self.taps = taps
        self._tail = np.zeros(0 if taps is None else len(taps) - 1)

    @property
    def active(self):
        return self.taps is not None

    def reset(self):
        if self.taps is not None:
            self._tail = np.zeros(len(self.taps) - 1)

    def process(self, x):
        """Filter one chunk, returning the same number of samples."""
        if self.taps is None or x is None or len(x) == 0:
            return x
        buf = np.concatenate((self._tail, np.asarray(x, dtype=float)))
        # 'full' then slice past the tail: output[i] lines up with x[i], with
        # the filter's inherent (numtaps-1)/2 group delay.
        y = np.convolve(buf, self.taps)[len(self._tail): len(self._tail) + len(x)]
        keep = len(self.taps) - 1
        self._tail = buf[-keep:] if keep and len(buf) >= keep else buf
        return y


# ---------------------------------------------------------------------------
# Short-Time Fourier Transform
# ---------------------------------------------------------------------------
# Distinct from the rolling spectrogram the UI already draws: that one appends
# a single FFT of the whole display buffer once per render frame, so its time
# resolution is the frame interval (~33 ms) and is tied to display speed. A
# real STFT slices the captured buffer into short overlapping segments, so the
# time/frequency trade-off is set by nperseg and hop rather than by the GUI.

STFT_SEGMENTS = (64, 128, 256, 512, 1024)
STFT_OVERLAPS = (0.0, 0.5, 0.75, 0.875)


def compute_stft(signal, fs, nperseg=256, overlap=0.75, window_name="Hann"):
    """Short-Time Fourier Transform of `signal`.

    Returns (times_s, freqs_hz, mag_db) where mag_db is [n_frames, n_bins].
    Returns (None, None, None) when the signal is too short for even one
    segment, so callers can skip drawing rather than special-case the shape.

    Amplitude is normalised by the window's coherent gain, so a full-scale
    sine reads the same level here as in the main spectrum regardless of
    which window or segment length is chosen.
    """
    x = np.asarray(signal, dtype=float)
    nperseg = int(nperseg)
    if nperseg < 8 or len(x) < nperseg or fs <= 0:
        return None, None, None

    overlap = min(max(float(overlap), 0.0), 0.95)
    hop = max(1, int(round(nperseg * (1.0 - overlap))))
    n_frames = 1 + (len(x) - nperseg) // hop
    if n_frames < 1:
        return None, None, None

    win = WINDOW_FUNCTIONS.get(window_name, WINDOW_FUNCTIONS["Hann"])(nperseg)
    # Gather every segment at once: frames[i] = x[i*hop : i*hop + nperseg].
    # Fancy-indexing a [n_frames, nperseg] index matrix keeps this one
    # vectorised operation instead of a Python loop per frame.
    idx = np.arange(nperseg)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * win

    spec = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec) * (2.0 / max(win.sum(), 1e-12))
    mag_db = 20.0 * np.log10(mag + 1e-12)

    # Timestamp each frame at its CENTRE, which is where its energy actually
    # sits -- labelling by the segment's start would bias every event early
    # by half a window.
    times = (np.arange(n_frames) * hop + nperseg / 2.0) / fs
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    return times, freqs, mag_db


# ---------------------------------------------------------------------------
# Musical analysis
# ---------------------------------------------------------------------------

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# Instrument/voice fundamentals, as (low_hz, high_hz). Ranges cover the
# FUNDAMENTAL only -- harmonics extend far above the upper bound.
MUSIC_RANGES = {
    "Full (A0–C8)":     (27.50, 4186.01),   # 88-key piano
    "Bass guitar":      (41.20,  392.00),   # E1–G4
    "Guitar":           (82.41, 1318.51),   # E2–E6
    "Cello":            (65.41,  987.77),
    "Violin":           (196.00, 3520.00),  # G3–A7
    "Voice (bass)":     (82.41,  349.23),
    "Voice (tenor)":    (130.81, 523.25),
    "Voice (alto)":     (174.61, 698.46),
    "Voice (soprano)":  (261.63, 1046.50),
}


def freq_to_midi(freq_hz, a4_hz=440.0):
    """Fractional MIDI note number. 69.0 == A4."""
    if freq_hz is None or freq_hz <= 0 or a4_hz <= 0:
        return None
    return 69.0 + 12.0 * np.log2(freq_hz / a4_hz)


def midi_to_freq(midi, a4_hz=440.0):
    return a4_hz * (2.0 ** ((np.asarray(midi, dtype=float) - 69.0) / 12.0))


def freq_to_note(freq_hz, a4_hz=440.0):
    """Nearest note to `freq_hz`.

    Returns a dict with name/octave/midi/cents/exact_hz, or None for a
    non-positive frequency. `cents` is the signed deviation from equal
    temperament: negative = flat, positive = sharp, range (-50, +50].
    """
    m = freq_to_midi(freq_hz, a4_hz)
    if m is None or not np.isfinite(m):
        return None
    nearest = int(np.round(m))
    exact = float(midi_to_freq(nearest, a4_hz))
    return {
        "name": NOTE_NAMES[nearest % 12],
        "octave": nearest // 12 - 1,       # MIDI 60 -> C4
        "midi": nearest,
        "cents": float((m - nearest) * 100.0),
        "exact_hz": exact,
        "label": f"{NOTE_NAMES[nearest % 12]}{nearest // 12 - 1}",
    }


def compute_note_bands(mag, freqs, f_lo, f_hi, a4_hz=440.0):
    """Fold a linear spectrum into semitone-wide bands.

    Each band spans +-50 cents around an equal-tempered note, so the result
    is directly comparable to what a musician hears as "one note" rather
    than to the FFT's linear bins (which are far too fine at low notes and
    far too coarse at high ones).

    Returns (midi_numbers, amplitude_per_band). Powers are summed inside a
    band and square-rooted, so the value stays an amplitude.
    """
    if f_lo <= 0 or f_hi <= f_lo or len(freqs) == 0:
        return np.array([], dtype=int), np.array([])

    m_lo = int(np.ceil(freq_to_midi(f_lo, a4_hz)))
    m_hi = int(np.floor(freq_to_midi(f_hi, a4_hz)))
    if m_hi < m_lo:
        return np.array([], dtype=int), np.array([])

    midis = np.arange(m_lo, m_hi + 1)
    # Edges sit halfway between adjacent notes, i.e. at +-50 cents.
    edges = midi_to_freq(np.append(midis - 0.5, midis[-1] + 0.5), a4_hz)

    power = np.asarray(mag, dtype=float) ** 2
    slot = np.searchsorted(edges, freqs, side="right") - 1
    valid = (slot >= 0) & (slot < len(midis))

    bands = np.zeros(len(midis))
    np.add.at(bands, slot[valid], power[valid])
    return midis, np.sqrt(bands)


def analyze_music(mag, freqs, peak_freq, f_lo, f_hi, a4_hz=440.0):
    """Musical summary of one spectrum.

    `peak_freq` is the already-interpolated fundamental from the main
    analysis path -- reused rather than re-detected so the note readout can
    never disagree with the frequency readout shown next to it.
    """
    note = freq_to_note(peak_freq, a4_hz) if peak_freq else None
    midis, bands = compute_note_bands(mag, freqs, f_lo, f_hi, a4_hz)

    dominant = None
    if len(bands) and np.any(bands > 0):
        dom_midi = int(midis[int(np.argmax(bands))])
        dominant = {
            "midi": dom_midi,
            "label": f"{NOTE_NAMES[dom_midi % 12]}{dom_midi // 12 - 1}",
            "exact_hz": float(midi_to_freq(dom_midi, a4_hz)),
        }

    # Energy per pitch class (C, C#, ... B) summed across every octave --
    # a chroma vector, which is what makes a key or chord visible.
    chroma = np.zeros(12)
    if len(bands):
        np.add.at(chroma, midis % 12, bands ** 2)
        total = chroma.sum()
        if total > 0:
            chroma = np.sqrt(chroma / total)

    return {
        "note": note,
        "midis": midis,
        "bands": bands,
        "dominant_band": dominant,
        "chroma": chroma,
        "in_range": bool(peak_freq and f_lo <= peak_freq <= f_hi),
    }
