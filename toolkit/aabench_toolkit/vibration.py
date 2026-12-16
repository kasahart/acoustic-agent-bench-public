"""Vibration units, ISO 20816-3 zones, frequency response and modal analysis."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import optimize
from scipy import signal as sps

from ._base import G, load_signal, segment, tool

# Input unit to quantity and SI scale factor
UNITS = {"m/s^2": ("acceleration", 1.0), "g": ("acceleration", G), "mm/s^2": ("acceleration", 1e-3),
         "m/s": ("velocity", 1.0), "mm/s": ("velocity", 1e-3),
         "m": ("displacement", 1.0), "mm": ("displacement", 1e-3), "um": ("displacement", 1e-6)}
ORDER = {"acceleration": 0, "velocity": 1, "displacement": 2}
SI_UNIT = {"acceleration": "m/s^2", "velocity": "m/s", "displacement": "m"}

# ISO 20816-3 zone limits in mm/s RMS (A/B, B/C, C/D)
ISO20816_3 = {(1, "rigid"): (2.3, 4.5, 7.1), (1, "flexible"): (3.5, 7.1, 11.0),
              (2, "rigid"): (1.4, 2.8, 4.5), (2, "flexible"): (2.3, 4.5, 7.1)}


@tool("Vibration")
def vibration_rms(signal: str, channel: int, input_unit: str, quantity: str, fmin: float, fmax: float,
                  output_unit: str | None = None, t_start: float | None = None, t_end: float | None = None) -> dict:
    """Compute band-limited acceleration, velocity or displacement RMS.

    Use input_unit from the recording metadata. Integrate or differentiate in the frequency
    domain and retain fmin through fmax in Hz. Return rms, peak, unit and filtered waveform in
    output_unit (SI by default).
    """
    if input_unit not in UNITS:
        raise ValueError(f'input_unit must be one of {list(UNITS)}')
    if quantity not in ORDER:
        raise ValueError(f'quantity must be one of {list(ORDER)}')
    q_in, k_in = UNITS[input_unit]
    sig = load_signal(signal, channel)
    x = segment(sig, t_start, t_end) * k_in
    unit = output_unit or SI_UNIT[quantity]
    if unit not in UNITS or UNITS[unit][0] != quantity:
        raise ValueError(f'output_unit {unit} is invalid for {quantity}')
    k = ORDER[quantity] - ORDER[q_in]  # Positive for integration, negative for differentiation
    n = len(x)
    f = np.fft.rfftfreq(n, 1 / sig.fs)
    X = np.fft.rfft(x)
    band = (f >= fmin) & (f <= fmax)
    Y = np.zeros_like(X)
    jw = 2j * np.pi * f[band]
    Y[band] = X[band] / jw**k if k >= 0 else X[band] * jw ** (-k)
    y = np.fft.irfft(Y, n)
    y = y / UNITS[unit][1]
    return {"rms": float(np.sqrt(np.mean(y**2))), "peak": float(np.max(np.abs(y))), "unit": unit,
            "quantity": quantity, "band_hz": [fmin, fmax], "waveform": y}


@tool("Vibration")
def iso20816_zone(velocity_rms_mm_s: float, machine_group: int, support: str) -> dict:
    """Classify industrial machinery above 15 kW into ISO 20816-3 zones A through D.

    Use RMS velocity in mm/s over 10 to 1000 Hz above 600 rpm or 2 to 1000 Hz at 120 to 600 rpm.
    Group 1 covers above 300 kW through 50 MW and group 2 covers 15 to 300 kW. Select rigid or
    flexible support from the combined system's natural frequency in the measurement direction
    relative to the main excitation frequency. Return zone and limits_mm_s.
    """
    key = (int(machine_group), support)
    if key not in ISO20816_3:
        raise ValueError('machine_group must be 1 or 2 and support must be rigid or flexible')
    lim = ISO20816_3[key]
    zone = "ABCD"[int(np.searchsorted(lim, velocity_rms_mm_s))]
    return {"zone": zone, "limits_mm_s": {"A/B": lim[0], "B/C": lim[1], "C/D": lim[2]}}


FRF_TYPES = ("as_measured", "inertance", "mobility", "receptance")


@tool("Vibration")
def frf(signal: str, input_channel: int, output_channel: int, estimator: str = "H1", nfft: int = 4096,
        window: str = "hann", overlap: float = 0.5, output_type: str = "as_measured",
        response_quantity: str | None = None, fmax: float | None = None) -> dict:
    """Estimate the frequency response function and coherence from excitation and response channels.

    Use H1 for output noise, H2 for input noise or Hv for their geometric mean. Bin spacing is
    fs/nfft. Choose as_measured or supply response_quantity (acceleration, velocity or
    displacement) to convert to inertance, mobility or receptance. Return frequency, complex
    components, magnitude, magnitude in dB re 1 unit, phase in degrees, coherence, average
    count, bin spacing and type.
    """
    if estimator not in ("H1", "H2", "Hv"):
        raise ValueError('estimator must be H1, H2 or Hv')
    if output_type not in FRF_TYPES:
        raise ValueError(f'output_type must be one of {FRF_TYPES}')
    xi, yo = load_signal(signal, input_channel), load_signal(signal, output_channel)
    fs = xi.fs
    nover = int(nfft * overlap)
    kw = dict(fs=fs, window=window, nperseg=nfft, noverlap=nover)
    f, gxx = sps.welch(xi.x, **kw)
    _, gyy = sps.welch(yo.x, **kw)
    _, gxy = sps.csd(xi.x, yo.x, **kw)
    h1 = gxy / gxx
    h2 = gyy / np.conj(gxy)
    coh = np.abs(gxy) ** 2 / (gxx * gyy)
    h = {"H1": h1, "H2": h2, "Hv": np.sqrt(np.abs(h1 * h2)) * np.exp(1j * np.angle(h1))}[estimator]
    typ = "as_measured"
    if output_type != "as_measured":
        if response_quantity not in ORDER:
            raise ValueError('Converting output_type requires response_quantity (e.g. acceleration)')
        target = {"inertance": 0, "mobility": 1, "receptance": 2}[output_type]
        k = target - ORDER[response_quantity]
        jw = 2j * np.pi * np.maximum(f, 1e-9)
        h = h / jw**k if k >= 0 else h * jw ** (-k)
        h[0] = 0
        typ = output_type
    m = np.ones_like(f, dtype=bool) if fmax is None else f <= fmax
    n_avg = 1 + (len(xi.x) - nfft) // (nfft - nover)
    mag = np.abs(h[m])
    return {"freq_hz": f[m], "real": h[m].real, "imag": h[m].imag, "magnitude": mag,
            "magnitude_db": 20 * np.log10(mag + 1e-300), "phase_deg": np.degrees(np.angle(h[m])),
            "coherence": coh[m], "estimator": estimator, "type": typ, "response_quantity": response_quantity,
            "unit": f"{yo.unit}/{xi.unit}" if typ == "as_measured" else typ, "n_averages": int(n_avg),
            "df_hz": fs / nfft}


def _frf_arrays(frf_result):
    """Extract frequency, complex response, coherence and the receptance conversion exponent from an FRF result or NPZ file."""
    if isinstance(frf_result, (str, Path)):
        d = np.load(frf_result, allow_pickle=False)
        get = {k: d[k] for k in d.files}
        typ, resp = str(get.get("type", "as_measured")), str(get.get("response_quantity", "None"))
    else:
        get = frf_result
        typ, resp = frf_result.get("type", "as_measured"), str(frf_result.get("response_quantity"))
    h = np.asarray(get["real"]) + 1j * np.asarray(get["imag"])
    if typ == "as_measured":
        typ = {"acceleration": "inertance", "velocity": "mobility", "displacement": "receptance"}.get(resp)
    if typ is None:
        raise ValueError('Unknown FRF type. Specify output_type or response_quantity in frf.')
    return np.asarray(get["freq_hz"]), h, get.get("coherence"), {"inertance": 2, "mobility": 1, "receptance": 0}[typ]


def _half_power(f, mag, i):
    half = mag[i] / np.sqrt(2)
    lo, hi = i, i
    while lo > 0 and mag[lo] > half:
        lo -= 1
    while hi < len(mag) - 1 and mag[hi] > half:
        hi += 1
    fl = np.interp(half, [mag[lo], mag[lo + 1]], [f[lo], f[lo + 1]])
    fh = np.interp(half, [mag[hi], mag[hi - 1]], [f[hi], f[hi - 1]])
    return (fh - fl) / (2 * f[i])


def _sdof_fit(f, h, fr0, z0, lo, hi):
    """Fit one mode and residual stiffness and mass terms to receptance over [lo, hi] by complex least squares."""
    m = (f >= lo) & (f <= hi) & (f > 0)  # Residual terms diverge at DC.
    if m.sum() < 4:  # Fall back to half-power estimates if too few points remain.
        return fr0, z0
    w, hb = 2 * np.pi * f[m], h[m]
    wr0 = 2 * np.pi * fr0
    a0 = hb[np.argmin(np.abs(f[m] - fr0))] * (2j * z0 * wr0**2)

    def model(p):
        return ((p[2] + 1j * p[3]) / (p[0] ** 2 - w**2 + 2j * p[1] * p[0] * w)
                + (p[4] + 1j * p[5]) + (p[6] + 1j * p[7]) / w**2)

    def res(p):
        r = (model(p) - hb) / np.max(np.abs(hb))
        return np.concatenate([r.real, r.imag])

    sol = optimize.least_squares(res, [wr0, z0, a0.real, a0.imag, 0.0, 0.0, 0.0, 0.0], x_scale="jac")
    return sol.x[0] / (2 * np.pi), abs(sol.x[1])


@tool("Vibration")
def modal_parameters(frf_result: str, method: str = "half_power", fmin: float | None = None,
                     fmax: float | None = None, min_prominence_db: float = 6.0,
                     bands_hz: list[list[float]] | None = None) -> dict:
    """Estimate natural frequencies and damping ratios from a lightly damped driving-point FRF.

    Supply an frf result or NPZ path including the response type. Use half_power for half-power
    bandwidth or sdof_fit for a complex single-mode fit with residual terms. Select peaks by
    frequency range and prominence or provide explicit bands_hz pairs. Return modes with
    freq_hz, damping_ratio, peak_magnitude and coherence_at_peak.
    """
    if method not in ("half_power", "sdof_fit"):
        raise ValueError('method must be half_power or sdof_fit')
    f, h, coh, k = _frf_arrays(frf_result)
    mag = np.abs(h)
    sel = np.ones_like(f, dtype=bool)
    if fmin is not None:
        sel &= f >= fmin
    if fmax is not None:
        sel &= f <= fmax
    if bands_hz:
        idx = [int(np.flatnonzero((f >= lo) & (f <= hi))[np.argmax(mag[(f >= lo) & (f <= hi)])]) for lo, hi in bands_hz]
    else:
        i_sel = np.flatnonzero(sel)
        pk, _ = sps.find_peaks(20 * np.log10(mag[i_sel] + 1e-300), prominence=min_prominence_db)
        idx = i_sel[pk]
    hr = h / (2j * np.pi * np.maximum(f, 1e-9)) ** k  # Fit the receptance.
    modes = []
    for j, i in enumerate(idx):
        fr, z = float(f[i]), float(_half_power(f, mag, i))
        if method == "sdof_fit":
            lo, hi = bands_hz[j] if bands_hz else (fr * (1 - 3 * z), fr * (1 + 3 * z))
            fr, z = _sdof_fit(f, hr, fr, max(z, 1e-3), lo, hi)
        modes.append({"freq_hz": float(fr), "damping_ratio": float(z), "peak_magnitude": float(mag[i]),
                      "coherence_at_peak": None if coh is None else float(np.asarray(coh)[i])})
    return {"modes": modes, "method": method, "df_hz": float(f[1] - f[0])}
