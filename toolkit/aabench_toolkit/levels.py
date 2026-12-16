"""Frequency and time weighting and octave-band levels."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from . import _wandas, dsp
from ._base import db_ref, load_signal, segment, tool

TIME_CONSTANTS = {"F": 0.125, "S": 1.0, "I": 0.035}
OCTAVE_NOMINAL = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]


def weighting_sos(weighting: str, fs: float) -> np.ndarray | None:
    """Return IEC 61672-1 A or C filter sections, or None for Z weighting."""
    if weighting == "Z":
        return None
    if weighting == "A":
        return dsp.a_weighting_sos(fs)
    if weighting == "C":
        f1, f4, c1000 = 20.598997, 12194.217, 0.0619
        w1, w4 = 2 * np.pi * f1, 2 * np.pi * f4
        z, p, k = sps.bilinear_zpk([0.0, 0.0], [-w1, -w1, -w4, -w4], w4**2 * 10 ** (c1000 / 20), fs)
        return sps.zpk2sos(z, p, k)
    raise ValueError('weighting must be A, C or Z')


def _bands(fraction: int, fmin: float, fmax: float):
    if fraction == 3:
        nominal = dsp.THIRD_OCTAVE_NOMINAL + [12500, 16000, 20000]
        edges = dsp.third_octave_edges
    elif fraction == 1:
        nominal = OCTAVE_NOMINAL

        def edges(fc):
            n = round(10 * np.log10(fc / 1000.0) / 3)  # Base-10 octave index
            exact = 1000.0 * 10 ** (3 * n / 10)
            return exact * 10 ** (-3 / 20), exact * 10 ** (3 / 20)
    else:
        raise ValueError('fraction must be 1 (octave) or 3 (third octave)')
    return [(fc, *edges(fc)) for fc in nominal if fmin <= fc <= fmax]


@tool("Noise levels")
def octave_bands(signal: str, channel: int = 0, fraction: int = 3, weighting: str = "Z", fmin: float = 25.0,
                 fmax: float = 10000.0, t_start: float | None = None, t_end: float | None = None) -> dict:
    """Compute full (fraction=1) or third (fraction=3) octave levels with A, C or Z weighting.

    Integrate the Welch PSD over base-10 band edges using 1 s Hann frames with 50% overlap.
    Select nominal centers from fmin to fmax in Hz and a time interval in seconds. Return bands
    with nominal_hz, lower_hz, upper_hz and level_db, plus overall_db for the selected bands.
    """
    sig = load_signal(signal, channel)
    x = segment(sig, t_start, t_end)
    nper = int(sig.fs)
    f, psd = sps.welch(x, sig.fs, window="hann", nperseg=nper, noverlap=nper // 2)
    if weighting != "Z":
        weighting_sos(weighting, sig.fs)  # Validate the weighting.
        if weighting == "A":
            psd = psd * 10 ** (dsp.a_weighting_db(np.maximum(f, 1e-3)) / 10)
        else:
            h = sps.sosfreqz(weighting_sos("C", sig.fs), worN=f, fs=sig.fs)[1]
            psd = psd * np.abs(h) ** 2
    ref = db_ref(sig.unit)
    df = f[1] - f[0]
    bands = []
    for fc, lo, hi in _bands(fraction, fmin, fmax):
        m = (f >= lo) & (f < hi)
        bands.append({"nominal_hz": fc, "lower_hz": lo, "upper_hz": hi,
                      "level_db": float(10 * np.log10(np.sum(psd[m]) * df / ref**2 + 1e-30))})
    total = 10 * np.log10(sum(10 ** (b["level_db"] / 10) for b in bands))
    return {"bands": bands, "overall_db": float(total), "weighting": weighting, "fraction": fraction, "db_ref": ref}


@tool("Noise levels")
def sound_level(signal: str, channel: int = 0, frequency_weighting: str = "A", time_weighting: str = "F",
                percentiles: list[float] = (5, 10, 50, 90, 95), ignore_initial_s: float = 0.0,
                history_rate_hz: float = 10.0) -> dict:
    """Compute equivalent, time-weighted and peak levels for sound pressure in Pa.

    Use A, C or Z frequency weighting and F (125 ms), S (1 s) or simplified I (35 ms attack
    only) time weighting. Percentiles specify exceedance percentages. Exclude ignore_initial_s
    from extrema and exceedance statistics. Return leq_db, lmax_db, lmin_db, ln_db,
    instantaneous peak_db and a level history sampled at history_rate_hz.
    """
    if time_weighting not in TIME_CONSTANTS:
        raise ValueError('time_weighting must be F, S or I')
    sig = load_signal(signal, channel)
    ref = db_ref(sig.unit)
    if _wandas.sound_level_supported(sig.unit, frequency_weighting, time_weighting):
        xw, lev, leq = _wandas.sound_level(sig.x, sig.fs, sig.unit, frequency_weighting, time_weighting)
    else:
        sos = weighting_sos(frequency_weighting, sig.fs)
        xw = sig.x if sos is None else sps.sosfilt(sos, sig.x)
        tau = TIME_CONSTANTS[time_weighting]
        a = np.exp(-1.0 / (sig.fs * tau))
        e = sps.lfilter([1 - a], [1, -a], xw**2)
        lev = 10 * np.log10(e / ref**2 + 1e-300)
        leq = float(10 * np.log10(np.mean(xw**2) / ref**2))
    i0 = int(ignore_initial_s * sig.fs)
    lw = lev[i0:]
    step = max(1, int(sig.fs / history_rate_hz))
    return {
        "leq_db": leq,
        "lmax_db": float(np.max(lw)), "lmin_db": float(np.min(lw)),
        "ln_db": {str(p): float(np.percentile(lw, 100 - p)) for p in percentiles},
        "peak_db": float(20 * np.log10(np.max(np.abs(xw)) / ref)),
        "history": {"time_s": np.arange(0, len(lev), step) / sig.fs, "level_db": lev[::step]},
        "frequency_weighting": frequency_weighting, "time_weighting": time_weighting, "db_ref": ref,
    }
