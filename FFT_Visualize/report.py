"""Renders a characterization run as a self-contained HTML measurement
report, plus a companion CSV.

The report states measured values and nothing else -- no limits, no pass/fail
column, no overall verdict. Notes carry the context needed to read a number
correctly (a datasheet typical, or a caveat about the measurement's validity),
which is not the same as judging the hardware against a threshold this tool
has no business choosing.

Deliberately dependency-free: plots are emitted as inline SVG built from the
numpy arrays directly, rather than through matplotlib. A report has to survive
being emailed, archived, or opened on a machine that has never had the analyzer
installed, so it must be one file with nothing to fetch -- no CDN, no image
sidecar, no plotting library.
"""
from __future__ import annotations

import csv
import datetime
import html
import os

import numpy as np

# ------------------------------------------------------------------ SVG -----
def _svg_plot(series, width=720, height=240, xlabel="", ylabel="",
              xlim=None, ylim=None, markers=(), hlines=(), logx=False):
    """One inline SVG line plot.

    `series`   : [(x, y, colour, label), ...]
    `markers`  : [(x, y, colour, label), ...] annotated points
    `hlines`   : [(y, colour, label), ...] horizontal reference lines
    """
    pad_l, pad_r, pad_t, pad_b = 62, 16, 14, 40
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b

    xs = np.concatenate([np.asarray(s[0], dtype=float) for s in series if len(s[0])])
    ys = np.concatenate([np.asarray(s[1], dtype=float) for s in series if len(s[1])])
    ys = ys[np.isfinite(ys)]
    if not len(xs) or not len(ys):
        return "<p class='muted'>No data to plot.</p>"

    x0, x1 = xlim or (float(np.min(xs)), float(np.max(xs)))
    y0, y1 = ylim or (float(np.min(ys)), float(np.max(ys)))
    if x1 <= x0:
        x1 = x0 + 1.0
    if y1 <= y0:
        y1 = y0 + 1.0
    ypad = (y1 - y0) * 0.08
    y0, y1 = y0 - ypad, y1 + ypad

    def sx(v):
        if logx:
            lo, hi = max(x0, 1e-9), max(x1, 1e-9)
            v = max(float(v), 1e-9)
            return pad_l + (np.log10(v / lo) / max(np.log10(hi / lo), 1e-12)) * pw
        return pad_l + (float(v) - x0) / (x1 - x0) * pw

    def sy(v):
        return pad_t + ph - (float(v) - y0) / (y1 - y0) * ph

    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" '
           f'preserveAspectRatio="xMidYMid meet" role="img">']
    out.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" class="plotbg"/>')

    # Gridlines and tick labels.
    for i in range(5):
        yv = y0 + (y1 - y0) * i / 4
        y = sy(yv)
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" class="tick" text-anchor="end">{yv:.4g}</text>')
    for i in range(6):
        if logx:
            lo, hi = max(x0, 1e-9), max(x1, 1e-9)
            xv = lo * (hi / lo) ** (i / 5)
        else:
            xv = x0 + (x1 - x0) * i / 5
        x = sx(xv)
        out.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t+ph}" class="grid"/>')
        label = f"{xv:,.0f}" if abs(xv) >= 100 else f"{xv:.4g}"
        out.append(f'<text x="{x:.1f}" y="{pad_t+ph+16}" class="tick" text-anchor="middle">{label}</text>')

    for yv, colour, label in hlines:
        y = sy(yv)
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l+pw}" y2="{y:.1f}" '
                   f'stroke="{colour}" stroke-width="1" stroke-dasharray="5 4" opacity="0.85"/>')
        if label:
            out.append(f'<text x="{pad_l+pw-4}" y="{y-5:.1f}" class="tick" '
                       f'text-anchor="end" fill="{colour}">{html.escape(label)}</text>')

    for x_arr, y_arr, colour, label in series:
        x_arr = np.asarray(x_arr, dtype=float)
        y_arr = np.asarray(y_arr, dtype=float)
        # Cap the vertex count: a 130k-bin spectrum makes an unopenable file,
        # and nothing is visible beyond a couple of points per pixel anyway.
        max_pts = pw * 2
        if len(x_arr) > max_pts:
            step = int(np.ceil(len(x_arr) / max_pts))
            # Decimate by taking the MAX of each block, not every Nth point --
            # for a spectrum, plain subsampling walks straight past the peaks.
            trim = (len(y_arr) // step) * step
            y_arr = y_arr[:trim].reshape(-1, step).max(axis=1)
            x_arr = x_arr[:trim].reshape(-1, step)[:, 0]
        pts = " ".join(f"{sx(a):.1f},{sy(b):.1f}"
                       for a, b in zip(x_arr, y_arr) if np.isfinite(b))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" '
                   f'stroke-width="1.4" stroke-linejoin="round"/>')

    for mx, my, colour, label in markers:
        x, y = sx(mx), sy(my)
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{colour}"/>')
        if label:
            out.append(f'<text x="{x:.1f}" y="{y-9:.1f}" class="tick" '
                       f'text-anchor="middle" fill="{colour}">{html.escape(label)}</text>')

    if xlabel:
        out.append(f'<text x="{pad_l+pw/2:.0f}" y="{height-6}" class="axis" '
                   f'text-anchor="middle">{html.escape(xlabel)}</text>')
    if ylabel:
        out.append(f'<text x="14" y="{pad_t+ph/2:.0f}" class="axis" text-anchor="middle" '
                   f'transform="rotate(-90 14 {pad_t+ph/2:.0f})">{html.escape(ylabel)}</text>')
    out.append("</svg>")
    return "".join(out)


def _spectrum_svg(report):
    mag_db, peak_idx, harmonics = report["plots"]["spectrum"]
    fs, n = report["sample_rate"], report["samples"]
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    markers = [(freqs[peak_idx], mag_db[peak_idx], "#ef4444", "f0")]
    for h, (hf, hdb, hidx) in sorted(harmonics.items()):
        if hidx < len(freqs) and h <= 5:
            markers.append((freqs[hidx], mag_db[hidx], "#f59e0b", f"h{h}"))
    return _svg_plot([(freqs, mag_db, "#38bdf8", "spectrum")],
                     height=280, xlabel="Frequency (Hz)", ylabel="Magnitude (dB)",
                     xlim=(0, fs / 2), markers=markers)


def _linearity_svg(report):
    dnl, inl = report["plots"]["linearity"]
    codes = np.arange(len(dnl))
    a = _svg_plot([(codes, dnl, "#a78bfa", "DNL")], height=200,
                  xlabel="Code", ylabel="DNL (LSB)",
                  hlines=[(1.0, "#ef4444", "+1 LSB"), (-1.0, "#ef4444", "missing code")])
    b = _svg_plot([(codes, inl, "#34d399", "INL")], height=200,
                  xlabel="Code", ylabel="INL (LSB)")
    return a + b


def _calibration_svg(cal_channel):
    if cal_channel is None or not cal_channel.points:
        return ""
    ref = np.array([p[0] for p in cal_channel.points])
    meas = np.array([p[1] for p in cal_channel.points])
    order = np.argsort(ref)
    ref, meas = ref[order], meas[order]
    resid_mv = (meas - (ref / cal_channel.gain + cal_channel.offset)) * 1000.0
    return _svg_plot([(ref, resid_mv, "#fbbf24", "residual")],
                     height=200, xlabel="Reference input (V)",
                     ylabel="Residual (mV)",
                     hlines=[(0.0, "#64748b", "ideal")],
                     markers=[(r, v, "#fbbf24", "") for r, v in zip(ref, resid_mv)])


# ----------------------------------------------------------------- HTML -----
CSS = """
:root{--bg:#ffffff;--fg:#111827;--muted:#6b7280;--line:#e5e7eb;--panel:#f9fafb;
--accent:#0284c7;--plotbg:#f8fafc;}
@media (prefers-color-scheme:dark){:root{--bg:#0b1220;--fg:#e5e7eb;--muted:#9ca3af;
--line:#1f2937;--panel:#111827;--accent:#38bdf8;--plotbg:#0f172a;}}
*{box-sizing:border-box}
body{margin:0;padding:32px;background:var(--bg);color:var(--fg);
font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;}
.wrap{max-width:900px;margin:0 auto}
h1{font-size:26px;margin:0 0 4px}
h2{font-size:19px;margin:34px 0 6px;padding-bottom:6px;border-bottom:1px solid var(--line)}
.sub{color:var(--muted);margin:0 0 22px}
.meta{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;
background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;margin:18px 0}
.meta div{font-size:13px}.meta .k{color:var(--muted);display:block}
.meta .v{font-weight:600;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;margin:10px 0 4px;font-size:14px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
td.num{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap}
td.unit{color:var(--muted);width:64px}
.note{color:var(--muted);font-size:12.5px;padding:0 10px 8px;border-bottom:1px solid var(--line)}
.skip{background:var(--panel);border:1px dashed var(--line);border-radius:8px;
padding:13px 15px;color:var(--muted);font-size:13.5px}
.desc{color:var(--muted);font-size:13.5px;margin:2px 0 10px}
.plot{background:var(--panel);border:1px solid var(--line);border-radius:10px;
padding:10px;margin:14px 0;overflow-x:auto}
.plotbg{fill:var(--plotbg)}.grid{stroke:var(--line);stroke-width:1}
.tick{fill:var(--muted);font-size:10px}.axis{fill:var(--muted);font-size:11px}
.muted{color:var(--muted)}
footer{margin-top:40px;padding-top:14px;border-top:1px solid var(--line);
color:var(--muted);font-size:12.5px}
@media print{body{padding:0}.plot{break-inside:avoid}h2{break-after:avoid}}
"""


def _table(section):
    rows = []
    for r in section.results:
        rows.append(
            f'<tr><td>{html.escape(r.name)}</td>'
            f'<td class="num">{html.escape(r.formatted())}</td>'
            f'<td class="unit">{html.escape(r.unit)}</td></tr>')
        if r.note:
            rows.append(f'<tr><td colspan="3" class="note">{html.escape(r.note)}</td></tr>')
    return ('<table><tr><th>Measurement</th><th style="text-align:right">Value</th>'
            '<th>Unit</th></tr>' + "".join(rows) + "</table>")


def render_html(report, cal_channel=None):
    r = report
    parts = [f"<style>{CSS}</style><div class='wrap'>"]
    parts.append("<h1>ADC characterization report</h1>")
    parts.append(f"<p class='sub'>{html.escape(r['channel_name'])} &middot; "
                 f"{r['sample_rate']:,.0f} Sa/s &middot; {r['samples']:,} samples</p>")

    meta = [
        ("Generated", r["generated_at"].replace("T", " ")),
        ("Channel", r["channel_name"]),
        ("Resolution", f"{r['bits']}-bit"),
        ("Input range", r.get("range_label", f"{r['fs_range_v']:g} Vpp")),
        ("Range setting", r.get("range_note", "—")),
        ("1 LSB", f"{r.get('lsb_v', 0) * 1e6:,.1f} µV"),
        ("Sample rate", f"{r['sample_rate']:,.0f} Sa/s"),
        ("Record length", f"{r['samples']:,} samples"),
        ("Analysis window", r["window"]),
        ("Port", r["port"] or "—"),
        ("Calibration", "applied" if r["calibrated"] else "none"),
    ]
    parts.append("<div class='meta'>" + "".join(
        f"<div><span class='k'>{html.escape(k)}</span>"
        f"<span class='v'>{html.escape(str(v))}</span></div>" for k, v in meta) + "</div>")

    if r["notes"]:
        parts.append(f"<p class='desc'><strong>Notes:</strong> {html.escape(r['notes'])}</p>")

    for s in r["sections"]:
        parts.append(f"<h2>{html.escape(s.title)}</h2>")
        if s.description:
            parts.append(f"<p class='desc'>{html.escape(s.description)}</p>")
        if s.skipped:
            parts.append(f"<div class='skip'><strong>Not run.</strong> {html.escape(s.skipped)}</div>")
            continue
        parts.append(_table(s))

        if s.title.startswith("Dynamic") and "spectrum" in r["plots"]:
            parts.append(f"<div class='plot'>{_spectrum_svg(r)}</div>")
        elif s.title.startswith("Linearity") and "linearity" in r["plots"]:
            parts.append(f"<div class='plot'>{_linearity_svg(r)}</div>")
        elif s.title.startswith("Static") and cal_channel is not None:
            svg = _calibration_svg(cal_channel)
            if svg:
                parts.append(f"<div class='plot'>{svg}</div>")

    parts.append(
        "<footer>Generated by the STM32G474 + ADS8681 analyzer. "
        "Dynamic figures follow IEEE 1241 power-ratio definitions with main-lobe "
        "integration; linearity uses the sine-histogram method. These are measured "
        "values only — no acceptance limits are applied.</footer></div>")
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>ADC report {r['generated_at'][:10]}</title></head><body>"
            + "".join(parts) + "</body></html>")


# ------------------------------------------------------------------ IO ------
# Reports go here rather than to the current working directory. Writing to
# cwd means output lands wherever the app happened to be launched from -- for
# this project that was Tools/, next to the source, where generated artifacts
# then turn up in git status.
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "reports")


def default_basename(report):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"adc_report_ch{report['channel'] + 1}_{stamp}"


def write_report(report, cal_channel=None, directory=None, basename=None):
    """Write the HTML report and its CSV companion. Returns (html_path, csv_path).

    The CSV exists because a report is often one point in a series -- across
    rates, temperatures, or boards -- and comparing those means a spreadsheet,
    not fifteen HTML files.
    """
    base = basename or default_basename(report)
    directory = directory or REPORTS_DIR
    os.makedirs(directory, exist_ok=True)
    html_path = os.path.join(directory, base + ".html")
    csv_path = os.path.join(directory, base + ".csv")

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(render_html(report, cal_channel))

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["# generated", report["generated_at"]])
        w.writerow(["# channel", report["channel_name"]])
        w.writerow(["# sample_rate_hz", f"{report['sample_rate']:.3f}"])
        w.writerow(["# samples", report["samples"]])
        w.writerow(["# window", report["window"]])
        w.writerow(["# port", report["port"] or ""])
        w.writerow(["# calibrated", report["calibrated"]])
        w.writerow([])
        w.writerow(["section", "measurement", "value", "unit", "note"])
        for s in report["sections"]:
            if s.skipped:
                w.writerow([s.title, "(not run)", "", "", s.skipped])
                continue
            for res in s.results:
                w.writerow([s.title, res.name, res.formatted(), res.unit, res.note])
    return html_path, csv_path
