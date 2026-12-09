# FFT visualizer — STM32 / ADS8681 usage

The Python visualizer here is copied from the sibling ESP32 project
(`PlatformIO/Projects/FFT`). `README.md` next to this file is that project's
original documentation — it describes the **ESP32-S3** setup. This file covers
what's different when the data source is **this** board (STM32G474 + ADS8681).

The Python code **has since diverged** from that upstream copy. Changes made
here (all backward-compatible with the ESP32's single-channel stream):

| Added | Where |
|---|---|
| Dual-channel `DAT2` packet + per-channel queues | `protocol.py` |
| Link-health tracking (`connected`, `is_stalled`) | `protocol.py` |
| Source-channel selector + both-channel overlay | `ui.py` |
| Digital filter panel (windowed-sinc FIR) | `ui.py`, `dsp.py` |
| STFT graph (configurable segment / overlap) | `ui.py`, `dsp.py` |
| Musical note-band analysis (cents, chroma, A4 ref) | `ui.py`, `dsp.py` |
| Host → device command channel + runtime rate control | `protocol.py`, `ui.py` |
| Multi-point ADC calibration + persistence | `calibration.py` (new) |
| Characterization suite (DNL/INL, ENOB, noise bits) | `characterize.py` (new) |
| Self-contained HTML/CSV measurement reports | `report.py` (new) |
| Crash safety + logging (slot exceptions are fatal in PyQt) | `diagnostics.py` (new) |
| Bounded sample queues (unbounded backlog froze the UI) | `protocol.py` |
| Threaded report generation + adaptive frame pacing | `ui.py` |
| Reconnect button + port fallback | `ui.py` |
| Dark / light themes, incl. chrome and contrast checks | `ui.py` |
| Tabbed sidebar, dockable measurements panel, menu bar | `ui.py` |
| Multi-column plot grid (`--plot-columns`) | `ui.py` |
| Double-click a graph to fill the window (Esc restores) | `ui.py` |
| Wheel guard -- the wheel scrolled controls, not the panel | `ui.py` |
| `--max-freq` display bandwidth cap | `ui.py` |
| `serial_probe.py` link diagnostic | new file |

## Layout

```
Tools/
  FFT.py               launcher (run this)
  FFT_Visualize/
    dsp.py             signal-processing math
    protocol.py        serial wire format + reader thread (+ commands)
    ui.py              PyQt6/pyqtgraph application
    calibration.py     gain/offset fit + calibration.json persistence
    characterize.py    ADC measurement suite (dynamic, noise, DNL/INL)
    report.py          self-contained HTML + CSV report writer
    diagnostics.py     crash safety, logging, rate-limited error reporting
  serial_probe.py      link diagnostic -- what is a port actually sending?
  README.md            upstream (ESP32) documentation
  README_STM32.md      this file
```

## Dependencies

```
pip install numpy pyqtgraph PyQt6 pyserial
pip install psutil PyOpenGL     # optional: CPU/RAM readout, 3D spectrogram
```

## Running

```
python Tools/FFT.py --serial COMx
```

Or `--serial` with no value to pick the port from a GUI list.

**Point it at the target's own USB CDC port** — the connector wired to
`PA11`/`PA12` — **not** the ST-Link VCP port. Two different COM ports show up:

| Port | Carries |
|---|---|
| USB CDC (PA11/PA12) | the binary sample stream — **use this one** |
| ST-Link VCP | `BOOT` / `ads-range` diagnostic text only |

`--baud` is ignored for USB CDC (it's a USB bulk pipe, not a real UART), so the
`3000000` default the ESP32 needed is irrelevant here — leave it alone.

## Differences from the ESP32 source

- **Sample rate** is reported in the META packet, derived at runtime from the
  live TIM7 registers (see `FFT_Stream_Init` in `main.c`) rather than hardcoded,
  so changing TIM7's prescaler/period automatically keeps Python's frequency
  axis correct. It is also **settable from the host** — see
  `FFT_Stream_SetSampleRate()` and `fft_cmd.c`. The ESP32 had no inbound
  channel at all.
- **Two channels, not one.** The board sends `DAT2` packets carrying the
  ADS8681 *and* the STM32's internal ADC, sampled on the same TIM7 tick. The
  ESP32 only ever sent one channel; its `DATA` packet is still accepted.
- **`temp_c` is always `NaN`.** The ESP32 sent its die temperature for drift
  tracking. ADC1 here is wired to the PA0 aux input channel rather than the
  internal temperature sensor, so there is no reading to send. `protocol.py`
  treats NaN as "no reading" rather than a fabricated 0 °C.
- **No 1s startup delay.** `protocol.py`'s `CONNECT_TIMEOUT_S = 6.0` exists
  because the ESP32 reboots on port-open and measures its real ADC rate for ~1s
  before its first META. The STM32 doesn't reboot on port-open and sends META
  immediately, so connection is near-instant.
- **No decimation.** The ESP32 measured its actual ADC rate and decimated down
  to a target; the ADS8681 is hardware-clocked by TIM7 at exactly the configured
  rate, so samples are streamed 1:1.

## Channels

| Channel | Source | Range | Bits |
|---|---|---|---|
| Ch1 | ADS8681 (external, SPI2) | ±5.12 V bipolar | 16 |
| Ch2 | STM32 ADC1 on `PA0` | 0–3.3 V unipolar | 12 |

```
python Tools/FFT.py --serial COMx --channel 2     # analyse Ch2
python Tools/FFT.py --serial COMx --show-both     # overlay both traces
```

The **selected** channel feeds every measurement; the overlay is display-only.
See the main [`README.md`](../README.md) for the full description.

## Checking the link

`serial_probe.py` reports what a port is actually sending, which distinguishes
the failure modes `FFT.py`'s "No META packet received" message cannot:

```
python Tools/serial_probe.py            # auto-detects the STM32 CDC port
```

It identifies ST-Link VCP ports by USB PID (`0483:374B` etc.) versus the
target's own CDC (`0483:5740`), so the two can't be confused, and reports
whether packets are `DATA` (one channel) or `DAT2` (two).

## If the plot looks wrong

Check `FFT_Stream_DroppedSamples` (in `fft_stream.c`) with the debugger. It
counts samples the sampling ISR overwrote before USB could drain them — i.e.
USB not keeping up. Any non-zero value means there are real gaps in the stream,
which shifts every subsequent sample in time and skews the FFT. The fix is
lowering TIM7's rate (see `MX_TIM7_Init`) until it reads zero.

Note that USB — not the ADS8681 (a 1 MSPS part) — is what limits the rate here,
because `CDC_Transmit_FS()` allows only one transfer in flight. If you raise
the sample rate, raise `FFT_STREAM_PACKET_SAMPLES` to match; see the
"Why ~250 kSPS is the practical ceiling" section of the main
[`README.md`](../README.md).
