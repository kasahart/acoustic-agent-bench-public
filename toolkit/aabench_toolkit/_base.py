"""Signal loading, physical units and function registration."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .io import read_json, read_wav

P_REF = 20e-6
G = 9.80665

# Registered functions
REGISTRY: dict[str, dict] = {}


@dataclass
class Signal:
    """A single channel of samples in physical units."""

    x: np.ndarray
    fs: float
    unit: str
    name: str = ""


def db_ref(unit: str) -> float:
    """Return the dB reference (20 µPa for sound pressure, 1 unit otherwise)."""
    return P_REF if unit == "Pa" else 1.0


def _channels(path: Path) -> tuple[int, np.ndarray, list[dict]]:
    meta_path = path.parent / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f'Missing {meta_path} (required for full_scale and units)')
    chans = read_json(meta_path)["channels"]
    fs, x = read_wav(path, [c["full_scale"] for c in chans])
    return fs, x, chans


def load_signal(signal, channel: int | str = 0) -> Signal:
    """Load a Signal or scale a WAV channel using meta.json in the same directory."""
    if isinstance(signal, Signal):
        return signal
    path = Path(signal)
    fs, x, chans = _channels(path)
    if isinstance(channel, str):
        names = [c["name"] for c in chans]
        if channel not in names:
            raise ValueError(f'Unknown channel {channel}. Available channels: {names}')
        channel = names.index(channel)
    if not 0 <= channel < len(chans):
        raise ValueError(f'Channel {channel} is outside the range 0 to {len(chans) - 1}')
    c = chans[channel]
    return Signal(x[channel], float(fs), c.get("unit", ""), c.get("name", ""))


def segment(sig: Signal, t_start: float | None, t_end: float | None) -> np.ndarray:
    i0 = 0 if t_start is None else int(round(t_start * sig.fs))
    i1 = len(sig.x) if t_end is None else int(round(t_end * sig.fs))
    if not 0 <= i0 < i1 <= len(sig.x):
        raise ValueError(f'Interval [{t_start}, {t_end}] s is outside the signal')
    return sig.x[i0:i1]


def tool(group: str):
    """Register an analysis function under its category."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            result = fn(*args, **kwargs)
            return {"tool": fn.__name__, **result} if isinstance(result, dict) else result

        REGISTRY[fn.__name__] = {"fn": wrapper, "group": group}
        return wrapper
    return deco
