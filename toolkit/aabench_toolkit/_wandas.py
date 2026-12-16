"""Adapt wandas frame outputs to the toolkit API."""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

from ._base import db_ref


def _frame(x: np.ndarray, fs: float, unit: str):
    import wandas as wd

    return wd.from_numpy(np.asarray(x, dtype=float), fs, ch_units=unit)


def _row(frame) -> np.ndarray:
    return np.asarray(frame.data, dtype=float).reshape(-1)


def sound_level_supported(unit: str, frequency_weighting: str, time_weighting: str) -> bool:
    """Return whether wandas supports the requested weighting for sound pressure."""
    return unit == "Pa" and frequency_weighting in ("A", "Z") and time_weighting in ("F", "S")


def sound_level(x: np.ndarray, fs: float, unit: str, frequency_weighting: str,
                time_weighting: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the weighted waveform, time-weighted level and Leq."""
    cf = _frame(x, fs, unit)
    xw = _row(cf.a_weighting()) if frequency_weighting == "A" else np.asarray(x, dtype=float)
    tw = {"F": "Fast", "S": "Slow"}[time_weighting]
    level = _row(cf.sound_level(freq_weighting=frequency_weighting, time_weighting=tw, dB=True))
    leq = float(cf.leq(frequency_weighting)[0])
    return xw, level, leq


def _extras_frame(rows, fs: float, units, labels=None):
    from wandas_extras import ExtrasFrame

    return ExtrasFrame.from_numpy(np.atleast_2d(np.asarray(rows, dtype=float)), fs, ch_labels=labels, ch_units=units)


def signal_stats(x: np.ndarray, fs: float, unit: str, full_scale: float | None, histogram_bins: int) -> dict:
    """Return wandas statistics in the toolkit schema."""
    cf = _extras_frame(x, fs, unit)
    rms, peak = float(cf.rms[0]), float(cf.peak[0])
    ref = db_ref(unit)
    with np.errstate(divide="ignore"):
        s = {
            "unit": unit,
            "rms": rms,
            "peak": peak,
            "mean": float(np.mean(_row(cf))),
            "crest_factor": float(cf.crest_factor[0]) if rms > 0 else None,
            "kurtosis": float(cf.kurtosis[0]),
            "rms_db": float(20 * np.log10(rms / ref)),
            "peak_db": float(20 * np.log10(peak / ref)),
            "db_ref": ref,
        }
    if full_scale is not None:
        counts, edges = cf.amplitude_histogram(full_scale, bins=histogram_bins)
        s.update({"full_scale": float(full_scale), "peak_over_full_scale": peak / full_scale,
                  "fraction_near_full_scale": float(cf.full_scale_fraction(full_scale)[0]),
                  "histogram": {"edges": edges, "counts": counts[0]}})
    return s


def spectral_peaks(x: np.ndarray, fs: float, unit: str, window: str, nfft: int, overlap: float,
                   fmin: float | None, fmax: float | None, min_prominence_db: float, max_peaks: int,
                   interpolation: str) -> dict:
    """Return Welch peaks with amplitudes converted to RMS."""
    hop = nfft - int(round(nfft * overlap))
    sp = _frame(x, fs, unit).welch(n_fft=nfft, hop_length=hop, window=window)
    table = sp.find_peaks(min_prominence_db, fmin=fmin, fmax=fmax, max_peaks=max_peaks, interpolation=interpolation)
    ref = db_ref(unit)
    shift = 20 * np.log10(float(sp.channels[0].ref) / (np.sqrt(2) * ref))
    peaks = [{"freq_hz": float(r.frequency), "amplitude_rms": float(r.amplitude) / np.sqrt(2),
              "level_db": float(r.level_db) + shift, "prominence_db": float(r.prominence_db)}
             for r in table.itertuples()]
    return {"peaks": peaks, "df_hz": fs / nfft, "unit": unit, "db_ref": db_ref(unit)}


def _tacho_frame(sig, tach):
    """Combine the signal and tachometer channels in one ExtrasFrame."""
    if float(sig.fs) != float(tach.fs):
        raise ValueError("frame and tacho must have the same sampling rate")
    return _extras_frame(np.vstack([sig.x, tach.x]), sig.fs, [sig.unit, tach.unit], ["signal", "tacho"])


def order_spectrum(sig, tach, pulses_per_rev, samples_per_rev, revs_per_block, window, threshold, rpm_range) -> dict:
    """Convert the angle-domain spectrum from peak to RMS amplitude."""
    rng = None if rpm_range is None else (float(rpm_range[0]), float(rpm_range[1]))
    angle = _tacho_frame(sig, tach).angle_resample("tacho", pulses_per_rev, samples_per_rev, threshold, rng)
    spec = angle.order_spectrum(revs_per_block=revs_per_block, window=window)
    amp = np.abs(_row(spec)) / np.sqrt(2)
    nb = samples_per_rev * revs_per_block
    amp[0] *= np.sqrt(2)
    if nb % 2 == 0:
        amp[-1] *= np.sqrt(2)
    ref = db_ref(sig.unit)
    return {"unit": sig.unit, "db_ref": ref, "order": np.asarray(spec.orders), "amplitude_rms": amp,
            "level_db": 20 * np.log10(amp / ref + 1e-300), "d_order": 1 / revs_per_block,
            "n_averages": int((angle.n_samples - nb) // (nb // 2) + 1)}


def order_tracks(sig, tach, orders, pulses_per_rev, samples_per_rev, revs_per_block, window, threshold) -> dict:
    """Map the order tracking table to RMS arrays keyed by order."""
    tracked_orders = orders or [0.0]
    table = _tacho_frame(sig, tach).order_tracks(
        tracked_orders, "tacho", pulses_per_rev, samples_per_rev, revs_per_block, window, threshold
    )
    first = table[table["order"] == float(tracked_orders[0])]
    tracks = {str(o): table[table["order"] == float(o)]["amplitude"].to_numpy() / np.sqrt(2) for o in orders}
    return {"unit": sig.unit, "rpm": first["rpm"].to_numpy(), "tracks": tracks, "d_order": 1 / revs_per_block}


def spectral_kurtosis(x, fs, unit, nfft, overlap, fmin, fmax) -> dict:
    """Evaluate kurtosis over the STFT frames provided by wandas."""
    hop = nfft - int(nfft * overlap)
    spec = _frame(x, fs, unit).stft(n_fft=nfft, hop_length=hop)
    f = np.asarray(spec.freqs, dtype=float)
    sk = np.asarray(spec.spectral_kurtosis, dtype=float).reshape(-1, len(f))[0]
    m = (f > 0) & (f < fs / 2)
    if fmin is not None:
        m &= f >= fmin
    if fmax is not None:
        m &= f <= fmax
    return {"freq_hz": f[m], "kurtosis": sk[m], "max_freq_hz": float(f[m][np.argmax(sk[m])]), "df_hz": fs / nfft}


def envelope_spectrum(x, fs, unit, band_hz, filter_order, fmax, window) -> dict:
    """Restore the toolkit RMS convention at DC and Nyquist."""
    lo, hi = float(band_hz[0]), float(band_hz[1])
    spec = _frame(x, fs, unit).band_pass_filter(lo, hi, order=filter_order).envelope().remove_dc().fft(window=window)
    f = np.asarray(spec.freqs, dtype=float)
    amp = np.abs(np.asarray(spec.data).reshape(-1)) / np.sqrt(2)
    amp[0] *= 2
    if len(x) % 2 == 0:
        amp[-1] *= 2
    m = f <= fmax
    return {"freq_hz": f[m], "amplitude": amp[m], "df_hz": fs / len(x), "unit": unit, "band_hz": band_hz}


def frf(x_in: np.ndarray, y_out: np.ndarray, fs: float, unit_in: str, unit_out: str, nfft: int, hop: int,
        window: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract the output-to-input FRF and coherence from the two-channel result."""
    import wandas as wd

    cf = wd.from_numpy(np.vstack([x_in, y_out]).astype(float), fs, ch_labels=["in", "out"],
                       ch_units=[unit_in, unit_out])
    kw = {"n_fft": nfft, "hop_length": hop, "window": window}
    # The flattened matrix is indexed by response, then excitation.
    h1 = np.asarray(cf.transfer_function(estimator="H1", **kw).data)[2]
    h2 = np.asarray(cf.transfer_function(estimator="H2", **kw).data)[2]
    co = cf.coherence(**kw)
    return np.asarray(co.freqs, dtype=float), h1, h2, np.asarray(co.data)[2].real


class _Arrays:
    """Expose the array attributes required by wandas-extras modal analysis."""

    def __init__(self, freqs: np.ndarray, data: np.ndarray):
        self.freqs, self.data = freqs, data


def modal_parameters(f, h, coh, k_to_receptance, method, fmin, fmax, min_prominence_db, bands_hz) -> list[dict]:
    """Adapt toolkit FRF arrays to wandas-extras."""
    from wandas_extras import modal_parameters as _modal

    frf_type = {0: "receptance", 1: "mobility", 2: "inertance"}[k_to_receptance]
    coherence = None if coh is None else _Arrays(f, np.asarray(coh))
    bands = None if not bands_hz else [(float(lo), float(hi)) for lo, hi in bands_hz]
    return _modal(_Arrays(f, h), frf_type, method=method, coherence=coherence, fmin=fmin, fmax=fmax,
                  min_prominence_db=min_prominence_db, bands_hz=bands)


def spectrum(x: np.ndarray, fs: float, unit: str, window: str, nfft: int, overlap: float,
             scaling: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert the wandas Welch spectrum to the requested scaling."""
    hop = nfft - int(round(nfft * overlap))
    sp = _frame(x, fs, unit).welch(n_fft=nfft, hop_length=hop, window=window)
    rms = _row(sp) / np.sqrt(2)
    rms[0] *= np.sqrt(2)
    if nfft % 2 == 0:
        rms[-1] *= np.sqrt(2)
    w = sps.get_window(window, nfft)
    enbw = fs * np.sum(w**2) / np.sum(w) ** 2
    v = {"peak": rms * np.sqrt(2), "rms": rms, "power": rms**2, "psd": rms**2 / enbw}[scaling]
    n_avg = 1 + (len(x) - nfft) // hop
    return np.asarray(sp.freqs, dtype=float), v, int(n_avg)


def frame_power(x, fs, window, nfft, noverlap, density=False):
    """Return detrended, one-sided STFT power for complete windows only."""
    nfft = min(nfft, len(x))
    hop = nfft - noverlap
    if not 0 < hop <= nfft:
        raise ValueError("overlap must be nonnegative and smaller than the frame length")
    center = nfft // 2
    # Align wandas's centered frame grid with a first window starting at sample zero.
    pad = (-center) % hop
    samples = np.pad(x, (pad, 0)) if pad else x
    spec = _frame(samples, fs, "").stft(n_fft=nfft, hop_length=hop, window=window, detrend="constant")
    starts = np.rint(spec.frame_center_times[0] * fs).astype(int) - center - pad
    full = (starts >= 0) & (starts + nfft <= len(x))
    power = np.abs(np.asarray(spec.data).reshape(len(spec.freqs), -1)[:, full]) ** 2 / 2
    power[0] *= 2
    if nfft % 2 == 0:
        power[-1] *= 2
    if density:
        w = sps.get_window(window, nfft)
        power /= fs * np.sum(w**2) / np.sum(w) ** 2
    return np.asarray(spec.freqs), (starts[full] + nfft / 2) / fs, power
