"""Frequency weighting, frequency bands and bearing calculations."""

from __future__ import annotations

import numpy as np
from scipy import signal

# IEC 61672-1 nominal third-octave centers from 25 Hz to 10 kHz
THIRD_OCTAVE_NOMINAL = [
    25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
    1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000,
]


def a_weighting_db(f: np.ndarray) -> np.ndarray:
    """Compute the analytical IEC 61672-1 A-weighting response in dB."""
    f = np.asarray(f, dtype=float)
    f2 = f**2
    ra = (12194.0**2 * f2**2) / (
        (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2)
    )
    with np.errstate(divide="ignore"):
        return 20 * np.log10(ra) + 2.0


def a_weighting_sos(fs: float) -> np.ndarray:
    """Design an A-weighting IIR filter by bilinear transformation of the analog prototype."""
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    a1000 = 1.9997
    w = 2 * np.pi * np.array([f1, f2, f3, f4])
    zeros = [0.0, 0.0, 0.0, 0.0]
    poles = [-w[0], -w[0], -w[1], -w[2], -w[3], -w[3]]
    k = (w[3] ** 2) * 10 ** (a1000 / 20)
    z, p, kd = signal.bilinear_zpk(zeros, poles, k, fs)
    return signal.zpk2sos(z, p, kd)


def third_octave_edges(fc: float) -> tuple[float, float]:
    """Return band edges using the exact base-10 center nearest the nominal center."""
    n = round(10 * np.log10(fc / 1000.0))
    exact = 1000.0 * 10 ** (n / 10)
    return exact * 10 ** (-1 / 20), exact * 10 ** (1 / 20)


def bearing_frequencies(shaft_hz: float, n_balls: int, d_ball: float, d_pitch: float,
                        contact_deg: float = 0.0) -> dict[str, float]:
    """Compute rolling-element bearing defect frequencies in Hz."""
    r = d_ball / d_pitch * np.cos(np.deg2rad(contact_deg))
    return {
        "FTF": shaft_hz / 2 * (1 - r),
        "BPFO": n_balls / 2 * shaft_hz * (1 - r),
        "BPFI": n_balls / 2 * shaft_hz * (1 + r),
        "BSF": d_pitch / (2 * d_ball) * shaft_hz * (1 - r**2),
    }
