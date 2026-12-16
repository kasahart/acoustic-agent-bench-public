"""Rotating machinery analysis, order tracking, envelopes and characteristic frequencies."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from . import dsp
from ._base import db_ref, load_signal, tool
from .spectral import WINDOWS


def _pulse_times(tach, fs, pulses_per_rev, threshold):
    thr = 0.5 * (np.max(tach) + np.min(tach)) if threshold is None else threshold
    edges = np.flatnonzero((tach[1:] > thr) & (tach[:-1] <= thr)) + 1
    if len(edges) < 3:
        raise ValueError('Fewer than three rising edges detected. Check the tachometer threshold.')
    # Refine rising-edge times by linear interpolation.
    frac = (thr - tach[edges - 1]) / (tach[edges] - tach[edges - 1])
    t = (edges - 1 + frac) / fs
    rev = np.arange(len(t)) / pulses_per_rev
    return t, rev


@tool("Rotating machinery")
def rpm_profile(signal: str, tacho_channel: int, pulses_per_rev: int = 1, threshold: float | None = None) -> dict:
    """Estimate shaft speed from tachometer pulses using pulses_per_rev.

    The rising-edge threshold defaults to the midpoint of the signal range. Return time_s and
    rpm per pulse interval, rpm_min and rpm_max.
    """
    tach = load_signal(signal, tacho_channel)
    t, rev = _pulse_times(tach.x, tach.fs, pulses_per_rev, threshold)
    rpm = 60 * np.diff(rev) / np.diff(t)
    return {"time_s": 0.5 * (t[1:] + t[:-1]), "rpm": rpm, "rpm_min": float(rpm.min()), "rpm_max": float(rpm.max())}


def _angle_resample(signal, channel, tacho_channel, pulses_per_rev, samples_per_rev, threshold):
    sig = load_signal(signal, channel)
    tach = load_signal(signal, tacho_channel)
    t, rev = _pulse_times(tach.x, tach.fs, pulses_per_rev, threshold)
    theta = np.arange(rev[0], rev[-1], 1 / samples_per_rev)
    tg = np.interp(theta, rev, t)
    xa = np.interp(tg, np.arange(len(sig.x)) / sig.fs, sig.x)
    return sig, theta, tg, xa


@tool("Rotating machinery")
def order_spectrum(signal: str, channel: int, tacho_channel: int, pulses_per_rev: int = 1,
                   samples_per_rev: int = 64, revs_per_block: int = 16, window: str = "hann",
                   threshold: float | None = None, rpm_range: list[float] | None = None) -> dict:
    """Compute an average RMS order spectrum by angular resampling.

    Use the vibration or audio channel and a tachometer channel. The maximum order is
    samples_per_rev / 2 and order spacing is 1 / revs_per_block. Optionally average only within
    rpm_range. Return order, amplitude_rms, level_db, d_order and n_averages.
    """
    if window not in WINDOWS:
        raise ValueError(f'window must be one of {WINDOWS}')
    sig, theta, tg, xa = _angle_resample(signal, channel, tacho_channel, pulses_per_rev, samples_per_rev, threshold)
    if rpm_range is not None:
        rpm_t = 60 / np.gradient(tg, theta)
        m = (rpm_t >= rpm_range[0]) & (rpm_t <= rpm_range[1])
        xa = xa[m]
    o, p = sps.welch(xa, samples_per_rev, window=window, nperseg=samples_per_rev * revs_per_block,
                     scaling="spectrum")
    amp = np.sqrt(p)
    return {"order": o, "amplitude_rms": amp, "level_db": 20 * np.log10(amp / db_ref(sig.unit) + 1e-300),
            "d_order": 1 / revs_per_block, "n_averages": int(len(xa) // (samples_per_rev * revs_per_block / 2) - 1),
            "unit": sig.unit, "db_ref": db_ref(sig.unit)}


@tool("Rotating machinery")
def order_tracks(signal: str, channel: int, tacho_channel: int, orders: list[float], pulses_per_rev: int = 1,
                 samples_per_rev: int = 64, revs_per_block: int = 8, window: str = "hann",
                 threshold: float | None = None) -> dict:
    """Track RMS amplitudes at selected orders against shaft speed.

    See order_spectrum for tachometer settings. More revolutions per block improve order
    resolution at the expense of speed resolution. Return rpm per block and tracks keyed by
    order.
    """
    sig, theta, tg, xa = _angle_resample(signal, channel, tacho_channel, pulses_per_rev, samples_per_rev, threshold)
    nb = samples_per_rev * revs_per_block
    w = sps.get_window(window, nb)
    gain = np.sum(w) / nb
    rpms, tr = [], {str(o): [] for o in orders}
    for i0 in range(0, len(xa) - nb + 1, nb // 2):
        seg = xa[i0:i0 + nb]
        X = np.fft.rfft(seg * w) / (nb * gain)
        oo = np.fft.rfftfreq(nb, 1 / samples_per_rev)
        rpms.append(60 * revs_per_block / (tg[i0 + nb - 1] - tg[i0]))
        for o in orders:
            k = int(np.argmin(np.abs(oo - o)))
            sl = slice(max(k - 1, 0), k + 2)
            tr[str(o)].append(float(np.sqrt(2) * np.max(np.abs(X[sl]))))
    return {"rpm": np.array(rpms), "tracks": {k: np.array(v) for k, v in tr.items()}, "unit": sig.unit,
            "d_order": 1 / revs_per_block}


@tool("Rotating machinery")
def campbell(signal: str, channel: int, tacho_channel: int, pulses_per_rev: int = 1, nfft: int = 4096,
             overlap: float = 0.5, window: str = "hann", fmax: float | None = None,
             threshold: float | None = None) -> dict:
    """Compute a Campbell diagram using tachometer speed for each FFT frame.

    Set nfft, overlap and window for the short-time spectra. Return rpm, freq_hz up to fmax and
    RMS level_db indexed by frequency and frame.
    """
    sig = load_signal(signal, channel)
    tach = load_signal(signal, tacho_channel)
    t, rev = _pulse_times(tach.x, tach.fs, pulses_per_rev, threshold)
    f, tt, p = sps.spectrogram(sig.x, sig.fs, window=window, nperseg=nfft, noverlap=int(nfft * overlap),
                               scaling="spectrum")
    rpm_pulse = 60 * np.diff(rev) / np.diff(t)
    rpm = np.interp(tt, 0.5 * (t[1:] + t[:-1]), rpm_pulse)
    m = np.ones_like(f, dtype=bool) if fmax is None else f <= fmax
    return {"rpm": rpm, "time_s": tt, "freq_hz": f[m],
            "level_db": 10 * np.log10(p[m] / db_ref(sig.unit) ** 2 + 1e-300), "df_hz": sig.fs / nfft,
            "db_ref": db_ref(sig.unit)}


@tool("Rotating machinery")
def spectral_kurtosis(signal: str, channel: int = 0, nfft: int = 256, overlap: float = 0.75,
                      fmin: float | None = None, fmax: float | None = None) -> dict:
    """Find impulsive frequency bands using short-time spectral kurtosis.

    Shorter frames improve impulse sensitivity but reduce frequency resolution. Return freq_hz,
    kurtosis (zero for Gaussian noise) and max_freq_hz within the requested band.
    """
    sig = load_signal(signal, channel)
    f, _, z = sps.stft(sig.x, sig.fs, window="hann", nperseg=nfft, noverlap=int(nfft * overlap))
    a2 = np.abs(z) ** 2
    sk = np.mean(a2**2, axis=1) / (np.mean(a2, axis=1) ** 2 + 1e-300) - 2
    m = (f > 0) & (f < sig.fs / 2)  # Real DC and Nyquist bins have a different kurtosis baseline.
    if fmin is not None:
        m &= f >= fmin
    if fmax is not None:
        m &= f <= fmax
    return {"freq_hz": f[m], "kurtosis": sk[m], "max_freq_hz": float(f[m][np.argmax(sk[m])]), "df_hz": sig.fs / nfft}


@tool("Rotating machinery")
def envelope_spectrum(signal: str, channel: int, band_hz: list[float], filter_order: int = 6,
                      fmax: float = 1000.0, window: str = "hann") -> dict:
    """Compute the RMS spectrum of a resonance band envelope.

    Apply a zero-phase Butterworth filter over band_hz, take the Hilbert magnitude, remove DC
    and window the entire envelope. Return freq_hz up to fmax, amplitude and df_hz.
    """
    lo, hi = band_hz
    sig = load_signal(signal, channel)
    if not 0 < lo < hi < sig.fs / 2:
        raise ValueError(f'band_hz must satisfy 0 < lower < upper < fs/2 = {sig.fs / 2}')
    sos = sps.butter(filter_order, [lo, hi], btype="band", fs=sig.fs, output="sos")
    env = np.abs(sps.hilbert(sps.sosfiltfilt(sos, sig.x)))
    env -= env.mean()
    w = sps.get_window(window, len(env))
    f = np.fft.rfftfreq(len(env), 1 / sig.fs)
    amp = np.sqrt(2) * np.abs(np.fft.rfft(env * w)) / np.sum(w)
    m = f <= fmax
    return {"freq_hz": f[m], "amplitude": amp[m], "df_hz": sig.fs / len(env), "unit": sig.unit, "band_hz": band_hz}


@tool("Rotating machinery")
def bearing_frequencies(shaft_speed_rpm: float, n_rolling_elements: int, rolling_element_diameter: float,
                        pitch_diameter: float, contact_angle_deg: float = 0.0) -> dict:
    """Compute bearing fault frequencies for a fixed outer ring and a rotating inner ring.

    Use the same unit for both diameters and degrees for contact angle. Return shaft_hz, FTF,
    BPFO, BPFI and BSF in Hz. Rolling-element faults often produce impacts at twice BSF.
    """
    fr = shaft_speed_rpm / 60
    bf = dsp.bearing_frequencies(fr, n_rolling_elements, rolling_element_diameter, pitch_diameter, contact_angle_deg)
    return {"shaft_hz": fr, **{k: float(v) for k, v in bf.items()}}


@tool("Rotating machinery")
def gear_frequencies(input_speed_rpm: float, input_teeth: int, output_teeth: int) -> dict:
    """Compute single-stage gear frequencies from input rpm and tooth counts.

    Return input_shaft_hz, output_shaft_hz, gmf_hz and hunting_tooth_hz.
    """
    f1 = input_speed_rpm / 60
    f2 = f1 * input_teeth / output_teeth
    return {"input_shaft_hz": f1, "output_shaft_hz": f2, "gmf_hz": f1 * input_teeth,
            "hunting_tooth_hz": float(f1 * input_teeth / np.lcm(input_teeth, output_teeth))}
