"""Sound quality metrics using MoSQITo (https://github.com/Eomys/MoSQITo)."""

from __future__ import annotations

import numpy as np

from ._base import load_signal, segment, tool


def _mosqito():
    try:
        from mosqito import sq_metrics
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError('Sound quality analysis requires MoSQITo. Run pip install ".[psycho]" from the toolkit directory.') from e
    return sq_metrics


def _pa(signal, channel, t_start, t_end):
    sig = load_signal(signal, channel)
    if sig.unit != "Pa":
        raise ValueError(f'Sound quality analysis requires sound pressure in Pa, got {sig.unit}')
    return sig, segment(sig, t_start, t_end)


@tool("Sound quality")
def loudness(signal: str, channel: int = 0, method: str = "stationary", field_type: str = "free",
             t_start: float | None = None, t_end: float | None = None) -> dict:
    """Compute ISO 532-1 Zwicker loudness from pressure in Pa in a free or diffuse field.

    For stationary sounds return loudness in sones, level in phons and specific loudness in
    sones/Bark. For time_varying sounds return time_s, loudness_sone, n5_sone, n10_sone and
    nmax_sone.
    """
    sq = _mosqito()
    if field_type not in ("free", "diffuse"):
        raise ValueError('field_type must be free or diffuse')
    sig, x = _pa(signal, channel, t_start, t_end)
    if method == "stationary":
        n, n_spec, bark = sq.loudness_zwst(x, int(sig.fs), field_type=field_type)[:3]
        n = float(n)
        phon = 40 + 10 * np.log2(n) if n >= 1 else 40 * (n + 0.0005) ** 0.35
        return {"loudness_sone": n, "loudness_level_phon": float(phon), "specific_loudness": np.asarray(n_spec),
                "bark_axis": np.asarray(bark), "method": method, "field_type": field_type}
    if method == "time_varying":
        n, n_spec, bark, t = sq.loudness_zwtv(x, int(sig.fs), field_type=field_type)[:4]
        n = np.asarray(n)
        return {"time_s": np.asarray(t), "loudness_sone": n, "n5_sone": float(np.percentile(n, 95)),
                "n10_sone": float(np.percentile(n, 90)), "nmax_sone": float(np.max(n)), "method": method,
                "field_type": field_type}
    raise ValueError('method must be stationary or time_varying')


@tool("Sound quality")
def sharpness(signal: str, channel: int = 0, weighting: str = "din", method: str = "stationary",
              field_type: str = "free", t_start: float | None = None, t_end: float | None = None) -> dict:
    """Compute sharpness in acum for pressure in Pa using din (DIN 45692), aures, bismarck or fastl weighting.

    Select a free or diffuse field. Return sharpness_acum as a scalar for stationary signals or
    an array with time_s for time_varying signals.
    """
    sq = _mosqito()
    if weighting not in ("din", "aures", "bismarck", "fastl"):
        raise ValueError('weighting must be din, aures, bismarck or fastl')
    sig, x = _pa(signal, channel, t_start, t_end)
    if method == "stationary":
        s = sq.sharpness_din_st(x, int(sig.fs), weighting=weighting, field_type=field_type)
        return {"sharpness_acum": float(s), "weighting": weighting, "method": method}
    if method == "time_varying":
        s, t = sq.sharpness_din_tv(x, int(sig.fs), weighting=weighting, field_type=field_type)[:2]
        return {"time_s": np.asarray(t), "sharpness_acum": np.asarray(s), "weighting": weighting, "method": method}
    raise ValueError('method must be stationary or time_varying')


@tool("Sound quality")
def tonality(signal: str, channel: int = 0, metric: str = "PR", prominent_only: bool = False,
             t_start: float | None = None, t_end: float | None = None) -> dict:
    """Compute ECMA-418-1 tone-to-noise ratio (TNR) or prominence ratio (PR) for stationary pressure in Pa.

    Return total_db and tones with freq_hz, value_db and prominent. Set prominent_only to keep
    only tones meeting the standard's prominence criterion.
    """
    sq = _mosqito()
    sig, x = _pa(signal, channel, t_start, t_end)
    if metric == "TNR":
        total, vals, prom, freqs = sq.tnr_ecma_st(x, int(sig.fs), prominence=prominent_only)
    elif metric == "PR":
        total, vals, prom, freqs = sq.pr_ecma_st(x, int(sig.fs), prominence=prominent_only)
    else:
        raise ValueError('metric must be TNR or PR')
    tones = [{"freq_hz": float(f), "value_db": float(v), "prominent": bool(p)}
             for f, v, p in zip(np.ravel(freqs), np.ravel(vals), np.ravel(prom))]
    return {"total_db": float(np.ravel(total)[0]) if np.size(total) else None, "tones": tones, "metric": metric,
            "standard": "ECMA-418-1"}
