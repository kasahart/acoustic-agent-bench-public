"""Signal inspection and spectral analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal as sps

from . import _wandas
from .io import read_json
from ._base import Signal, db_ref, load_signal, segment, tool

WINDOWS = ("hann", "hamming", "flattop", "blackmanharris", "boxcar")
SCALINGS = ("rms", "peak", "power", "psd")


@tool("Signal inspection")
def signal_info(path: str) -> dict:
    """Read a WAV file and adjacent meta.json to report channel names, units, full_scale, sample rate and duration."""
    meta = read_json(Path(path).parent / "meta.json")
    sig = load_signal(path, 0)
    return {"fs_hz": sig.fs, "duration_s": len(sig.x) / sig.fs, "n_samples": len(sig.x),
            "channels": meta["channels"]}


@tool("Signal inspection")
def signal_stats(signal: str, channel: int = 0, t_start: float | None = None, t_end: float | None = None,
                 histogram_bins: int = 50) -> dict:
    """Compute RMS, peak, crest factor, DC offset, kurtosis, near-full-scale fraction and amplitude histogram.

    Select a channel by name or index and an optional time interval in seconds. histogram_bins
    controls the number of bins across the full amplitude range.
    """
    sig = load_signal(signal, channel)
    x = segment(sig, t_start, t_end)
    meta_fs = None
    if not isinstance(signal, Signal):
        chans = read_json(Path(signal).parent / "meta.json")["channels"]
        idx = channel if isinstance(channel, int) else [c["name"] for c in chans].index(channel)
        meta_fs = float(chans[idx]["full_scale"])
    return _wandas.signal_stats(x, sig.fs, sig.unit, meta_fs, histogram_bins)


def _check(window: str, scaling: str):
    if window not in WINDOWS:
        raise ValueError(f'window must be one of {WINDOWS}')
    if scaling not in SCALINGS:
        raise ValueError(f'scaling must be one of {SCALINGS}')


def _frames_spectrum(x, fs, window, nfft, overlap, scaling):
    """Return frequency, time and scaled one-sided frame spectra indexed by frequency and time."""
    nover = int(round(nfft * overlap))
    f, t, p = _wandas.frame_power(x, fs, window, nfft, nover, density=scaling == "psd")
    if scaling == "rms":
        p = np.sqrt(p)
    elif scaling == "peak":
        p = np.sqrt(2 * p)
    return f, t, p


@tool("Frequency analysis")
def spectrum(signal: str, channel: int = 0, window: str = "hann", nfft: int = 8192, overlap: float = 0.5,
             average: str = "linear", scaling: str = "rms", t_start: float | None = None,
             t_end: float | None = None, fmin: float | None = None, fmax: float | None = None) -> dict:
    """Compute a Welch spectrum for the selected channel and time interval in seconds.

    Set window to hann, hamming, flattop, blackmanharris or boxcar. Frames contain nfft samples
    with fractional overlap (0 to 0.9) and bin spacing fs/nfft. Use linear power averaging or
    peak_hold per bin. Scaling options are rms, peak, power (RMS squared) and psd (units squared
    per Hz). Return freq_hz within the requested band, values, level_db relative to db_ref,
    df_hz, enbw_hz and n_averages.
    """
    _check(window, scaling)
    if average not in ("linear", "peak_hold"):
        raise ValueError('average must be linear or peak_hold')
    sig = load_signal(signal, channel)
    x = segment(sig, t_start, t_end)
    if nfft > len(x):
        raise ValueError(f'nfft={nfft} exceeds the interval length of {len(x)} samples')
    if average == "linear":
        f, v, n_avg = _wandas.spectrum(x, sig.fs, sig.unit, window, nfft, overlap, scaling)
    else:
        f, _, p = _frames_spectrum(x, sig.fs, window, nfft, overlap, scaling)
        v = np.max(p, axis=1)
        n_avg = p.shape[1]
    m = np.ones_like(f, dtype=bool)
    if fmin is not None:
        m &= f >= fmin
    if fmax is not None:
        m &= f <= fmax
    w = sps.get_window(window, nfft)
    enbw = sig.fs * np.sum(w**2) / np.sum(w) ** 2
    ref = db_ref(sig.unit)
    lv = 10 * np.log10(v[m] / ref**2 + 1e-300) if scaling in ("power", "psd") else 20 * np.log10(v[m] / ref + 1e-300)
    unit = {"rms": sig.unit, "peak": sig.unit, "power": f"{sig.unit}^2", "psd": f"{sig.unit}^2/Hz"}[scaling]
    return {"freq_hz": f[m], "values": v[m], "level_db": lv, "unit": unit, "db_ref": ref,
            "df_hz": sig.fs / nfft, "enbw_hz": float(enbw), "n_averages": n_avg,
            "window": window, "nfft": nfft, "scaling": scaling}


@tool("Frequency analysis")
def spectral_peaks(signal: str, channel: int = 0, window: str = "hann", nfft: int = 8192, overlap: float = 0.5,
                   t_start: float | None = None, t_end: float | None = None, fmin: float | None = None,
                   fmax: float | None = None, min_prominence_db: float = 10.0, max_peaks: int = 20,
                   interpolation: str = "none") -> dict:
    """Find the strongest peaks above min_prominence_db in an averaged RMS spectrum.

    Use raw bins (none) or parabolic interpolation in dB. Return df_hz and up to max_peaks in
    frequency order with freq_hz, amplitude_rms, level_db and prominence_db.
    """
    if interpolation not in ("none", "parabolic"):
        raise ValueError('interpolation must be none or parabolic')
    _check(window, "rms")
    sig = load_signal(signal, channel)
    x = segment(sig, t_start, t_end)
    if nfft > len(x):
        raise ValueError(f'nfft={nfft} exceeds the interval length of {len(x)} samples')
    return _wandas.spectral_peaks(
        x, sig.fs, sig.unit, window, nfft, overlap, fmin, fmax, min_prominence_db, max_peaks, interpolation
    )


@tool("Frequency analysis")
def spectrogram(signal: str, channel: int = 0, window: str = "hann", nfft: int = 4096, overlap: float = 0.5,
                scaling: str = "psd", fmax: float | None = None) -> dict:
    """Compute short-time spectra up to fmax in Hz using the window and scaling options of spectrum.

    Return time_s, freq_hz, values and level_db. Both matrices are indexed by frequency and
    time.
    """
    _check(window, scaling)
    sig = load_signal(signal, channel)
    f, t, p = _frames_spectrum(sig.x, sig.fs, window, nfft, overlap, scaling)
    m = np.ones_like(f, dtype=bool) if fmax is None else f <= fmax
    ref = db_ref(sig.unit)
    lv = 10 * np.log10(p[m] / ref**2 + 1e-300) if scaling in ("power", "psd") else 20 * np.log10(p[m] / ref + 1e-300)
    return {"time_s": t, "freq_hz": f[m], "values": p[m], "level_db": lv, "df_hz": sig.fs / nfft,
            "db_ref": ref, "scaling": scaling}
