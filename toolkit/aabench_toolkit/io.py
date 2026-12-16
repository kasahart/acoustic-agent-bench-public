"""Read WAV files and channel metadata."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def read_wav(path: Path, full_scale: list[float] | None = None) -> tuple[int, np.ndarray]:
    """Return sample rate and data shaped (channels, samples), applying full_scale if supplied."""
    fs, data = wavfile.read(path)
    data = np.atleast_2d(data.T).astype(float)
    if full_scale is not None:
        data = data * np.asarray(full_scale, dtype=float)[:, None]
    return fs, data


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
