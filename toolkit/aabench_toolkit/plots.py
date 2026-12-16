"""Plot waveforms, spectra and spectrograms."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._base import load_signal, segment, tool
from .spectral import _check, spectrogram, spectrum

_QUANTITY = {"rms": "RMS level", "peak": "Peak level", "power": "Power level", "psd": "PSD level"}


def _ref_text(unit: str) -> str:
    return "20 µPa" if unit == "Pa" else f"1 {unit}" if unit else "1"


def level_label(unit: str, scaling: str) -> str:
    """Describe the quantity, dB scale and reference for an axis or color bar."""
    ref = _ref_text(unit)
    if scaling in ("rms", "peak"):
        return f"{_QUANTITY[scaling]} [dB re {ref}]"
    if scaling == "power":
        return f"{_QUANTITY[scaling]} [dB re ({ref})²]"
    return f"{_QUANTITY[scaling]} [dB re ({ref})²/Hz]"


def _check_marks(marks) -> list[dict]:
    out = []
    for m in marks or []:
        if not isinstance(m, dict) or ("x" not in m and "y" not in m):
            raise ValueError('marks must be a list of dictionaries with numeric x or y coordinates and an optional label')
        for k in ("x", "y"):
            v = m.get(k)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating))):
                raise ValueError(f'Expected a number for {k} in marks, got {v!r}')
        out.append(m)
    return out


def _draw_marks(ax, marks: list[dict]) -> None:
    for m in marks:
        label = str(m.get("label", ""))
        x, y = m.get("x"), m.get("y")
        if x is not None and y is not None:
            ax.plot([x], [y], "o", mfc="none", mec="red", ms=9, mew=1.5)
            if label:
                ax.annotate(label, (x, y), xytext=(6, 6), textcoords="offset points", color="red")
        elif x is not None:
            ax.axvline(x, color="red", ls="--", lw=1)
            if label:
                ax.annotate(label, (x, 1), xycoords=("data", "axes fraction"), xytext=(3, -12),
                            textcoords="offset points", color="red")
        else:
            ax.axhline(y, color="red", ls="--", lw=1)
            if label:
                ax.annotate(label, (0, y), xycoords=("axes fraction", "data"), xytext=(3, 3),
                            textcoords="offset points", color="red")


def _fit_ylim(ax, lo: float, hi: float) -> None:
    pad = 0.05 * (hi - lo) if hi > lo else 1.0
    ax.set_ylim(lo - pad, hi + pad)


def _figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    return fig, ax


def _save(fig, ax, out: str, title: str | None, marks: list[dict]) -> dict:
    import matplotlib.pyplot as plt

    _draw_marks(ax, marks)
    ax.set_title(title or "")
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return {"path": str(path), "xlabel": ax.get_xlabel(), "ylabel": ax.get_ylabel(), "n_marks": len(marks)}


@tool("Plotting")
def plot_waveform(signal: str, out: str, channel: int = 0, t_start: float | None = None,
                  t_end: float | None = None, marks: list[dict] | None = None, title: str | None = None) -> dict:
    """Save a waveform as a PNG over the selected time interval in seconds.

    Each mark may specify x (seconds), y (amplitude) and a label. One coordinate draws a dashed
    line and both draw a circle. Return path, xlabel, ylabel and n_marks.
    """
    marks = _check_marks(marks)
    sig = load_signal(signal, channel)
    x = segment(sig, t_start, t_end)
    t0 = 0.0 if t_start is None else float(t_start)
    fig, ax = _figure()
    ax.plot(t0 + np.arange(len(x)) / sig.fs, x, lw=0.8)
    ax.grid(True)
    ax.set_xlim(t0, t0 + len(x) / sig.fs)
    _fit_ylim(ax, float(np.min(x)), float(np.max(x)))
    ax.set_xlabel("Time [s]")
    ax.set_ylabel(f"Amplitude [{sig.unit}]" if sig.unit else "Amplitude")
    return _save(fig, ax, out, title, marks)


@tool("Plotting")
def plot_spectrum(signal: str, out: str, channel: int = 0, window: str = "hann", nfft: int = 8192,
                  overlap: float = 0.5, scaling: str = "rms", t_start: float | None = None,
                  t_end: float | None = None, fmin: float | None = None, fmax: float | None = None,
                  log_freq: bool = False, marks: list[dict] | None = None, title: str | None = None) -> dict:
    """Save a Welch spectrum in dB as a PNG, optionally with a logarithmic frequency axis.

    See spectrum for analysis settings. Axis limits exclude DC and Nyquist. Marks use x in Hz
    and y in dB as described in plot_waveform. Return path, xlabel, ylabel and n_marks.
    """
    _check(window, scaling)
    marks = _check_marks(marks)
    sig = load_signal(signal, channel)
    x = segment(sig, t_start, t_end)
    if nfft > len(x):
        raise ValueError(f'nfft={nfft} exceeds the interval length of {len(x)} samples')
    fig, ax = _figure()
    r = spectrum.__wrapped__(sig, 0, window, nfft, overlap, "linear", scaling, t_start, t_end, None, None)
    ax.plot(r["freq_hz"], r["level_db"], lw=0.8)
    ax.grid(True)
    if log_freq:
        ax.set_xscale("log")
    lo = fmin if fmin is not None else (sig.fs / nfft if log_freq else 0.0)
    hi = fmax if fmax is not None else sig.fs / 2
    ax.set_xlim(lo, hi)
    f, lv = (np.asarray(v, dtype=float) for v in ax.lines[0].get_data())
    # Exclude DC and Nyquist from axis limits for consistency across implementations.
    inner = (f > 0) & (f < sig.fs / 2)
    seen = lv[(f >= lo) & (f <= hi) & inner & np.isfinite(lv)]
    if seen.size:
        _fit_ylim(ax, float(seen.min()), float(seen.max()))
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel(level_label(sig.unit, scaling))
    return _save(fig, ax, out, title, marks)


@tool("Plotting")
def plot_spectrogram(signal: str, out: str, channel: int = 0, window: str = "hann", nfft: int = 4096,
                     overlap: float = 0.5, scaling: str = "psd", fmax: float | None = None,
                     db_range: float | None = 80.0, marks: list[dict] | None = None,
                     title: str | None = None) -> dict:
    """Save a spectrogram as a PNG with colors representing level_db.

    Set db_range below the maximum or use None for the full range. Marks use x in seconds and y
    in Hz as described in plot_waveform. Return path, xlabel, ylabel, colorbar and n_marks.
    """
    _check(window, scaling)
    marks = _check_marks(marks)
    sig = load_signal(signal, channel)
    if nfft > len(sig.x):
        raise ValueError(f'nfft={nfft} exceeds the signal length of {len(sig.x)} samples')
    fig, ax = _figure()
    r = spectrogram.__wrapped__(sig, 0, window, nfft, overlap, scaling, fmax)
    lv = r["level_db"]
    vmax = float(np.max(lv))
    mesh = ax.pcolormesh(r["time_s"], r["freq_hz"], lv, shading="auto", cmap="jet",
                         vmin=None if db_range is None else vmax - db_range, vmax=vmax)
    cbar_label = level_label(sig.unit, scaling)
    cbars = [a for a in fig.axes if a is not ax]
    if cbars:
        cbars[-1].set_ylabel(cbar_label)
    else:
        fig.colorbar(mesh, ax=ax).set_label(cbar_label)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Frequency [Hz]")
    ax.set_ylim(0, fmax if fmax is not None else sig.fs / 2)
    ax.set_xlim(0, len(sig.x) / sig.fs)
    res = _save(fig, ax, out, title, marks)
    return {**res, "colorbar": cbar_label, "level_max_db": vmax}


__all__ = ["level_label", "plot_spectrogram", "plot_spectrum", "plot_waveform"]
