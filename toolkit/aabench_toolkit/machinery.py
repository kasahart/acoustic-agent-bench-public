"""Rotating machinery analysis, order tracking, envelopes and characteristic frequencies."""

from __future__ import annotations

import numpy as np
from wandas_extras.operations import rising_edge_times

from . import _wandas, dsp
from ._base import db_ref, load_signal, tool
from .spectral import WINDOWS


def _pulse_times(tach, fs, pulses_per_rev, threshold):
    t = rising_edge_times(tach, fs, threshold)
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
    sig = load_signal(signal, channel)
    tach = load_signal(signal, tacho_channel)
    return _wandas.order_spectrum(
        sig, tach, pulses_per_rev, samples_per_rev, revs_per_block, window, threshold, rpm_range
    )


@tool("Rotating machinery")
def order_tracks(signal: str, channel: int, tacho_channel: int, orders: list[float], pulses_per_rev: int = 1,
                 samples_per_rev: int = 64, revs_per_block: int = 8, window: str = "hann",
                 threshold: float | None = None) -> dict:
    """Track RMS amplitudes at selected orders against shaft speed.

    See order_spectrum for tachometer settings. More revolutions per block improve order
    resolution at the expense of speed resolution. Return rpm per block and tracks keyed by
    order.
    """
    sig = load_signal(signal, channel)
    tach = load_signal(signal, tacho_channel)
    return _wandas.order_tracks(
        sig, tach, orders, pulses_per_rev, samples_per_rev, revs_per_block, window, threshold
    )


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
    f, tt, p = _wandas.frame_power(sig.x, sig.fs, window, nfft, int(nfft * overlap))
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
    return _wandas.spectral_kurtosis(sig.x, sig.fs, sig.unit, nfft, overlap, fmin, fmax)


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
    return _wandas.envelope_spectrum(sig.x, sig.fs, sig.unit, band_hz, filter_order, fmax, window)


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
