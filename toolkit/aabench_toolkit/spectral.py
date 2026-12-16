"""Signal inspection and spectral analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal as sps
from scipy.stats import kurtosis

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
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))
    out = {
        "unit": sig.unit, "rms": rms, "peak": peak, "mean": float(np.mean(x)),
        "crest_factor": peak / rms if rms > 0 else None, "kurtosis": float(kurtosis(x, fisher=False)),
        "rms_db": float(20 * np.log10(rms / db_ref(sig.unit))), "peak_db": float(20 * np.log10(peak / db_ref(sig.unit))),
        "db_ref": db_ref(sig.unit),
    }
    if meta_fs is not None:
        counts, edges = np.histogram(x, bins=histogram_bins, range=(-meta_fs, meta_fs))
        out.update({
            "full_scale": meta_fs, "peak_over_full_scale": peak / meta_fs,
            "fraction_near_full_scale": float(np.mean(np.abs(x) >= 0.999 * meta_fs)),
            "histogram": {"edges": edges, "counts": counts},
        })
    return out


def _check(window: str, scaling: str):
    if window not in WINDOWS:
        raise ValueError(f'window must be one of {WINDOWS}')
    if scaling not in SCALINGS:
        raise ValueError(f'scaling must be one of {SCALINGS}')


def _frames_spectrum(x, fs, window, nfft, overlap, scaling):
    """Return frequency, time and scaled one-sided frame spectra indexed by frequency and time."""
    nover = int(round(nfft * overlap))
    f, t, p = sps.spectrogram(x, fs, window=window, nperseg=nfft, noverlap=nover,
                              scaling="density" if scaling == "psd" else "spectrum", mode="psd")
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
    f, _, p = _frames_spectrum(x, sig.fs, window, nfft, overlap, scaling)
    n_avg = int(p.shape[1])
    if average == "linear":
        v = np.sqrt(np.mean(p**2, axis=1)) if scaling in ("rms", "peak") else np.mean(p, axis=1)
    else:
        v = np.max(p, axis=1)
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
    sp = spectrum.__wrapped__(signal, channel, window, nfft, overlap, "linear", "rms", t_start, t_end, None, None)
    f, a, lv = sp["freq_hz"], sp["values"], sp["level_db"]
    idx, prop = sps.find_peaks(lv, prominence=min_prominence_db)
    keep = np.ones(len(idx), dtype=bool)
    if fmin is not None:
        keep &= f[idx] >= fmin
    if fmax is not None:
        keep &= f[idx] <= fmax
    idx, prom = idx[keep], prop["prominences"][keep]
    order = np.argsort(lv[idx])[::-1][:max_peaks]
    peaks = []
    for i, pr in zip(idx[order], prom[order]):
        fi, li = f[i], lv[i]
        if interpolation == "parabolic" and 0 < i < len(f) - 1:
            al, b, c = lv[i - 1], lv[i], lv[i + 1]
            d = 0.5 * (al - c) / (al - 2 * b + c)
            fi, li = f[i] + d * sp["df_hz"], b - 0.25 * (al - c) * d
        peaks.append({"freq_hz": float(fi), "amplitude_rms": float(sp["db_ref"] * 10 ** (li / 20)),
                      "level_db": float(li), "prominence_db": float(pr)})
    peaks.sort(key=lambda p: p["freq_hz"])
    return {"peaks": peaks, "df_hz": sp["df_hz"], "unit": sp["unit"], "db_ref": sp["db_ref"]}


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
