"""Detect clicks and measure the intervals between consecutive peaks."""
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

import aabench_toolkit as tk


def analyze():
    fs, pcm = wavfile.read(Path(__file__).resolve().parents[1] / "labeler.wav")
    # The recording is mono 16-bit PCM. Normalize to a full scale of 1.
    sig = tk.Signal(x=pcm.astype(float) / 32768, fs=fs, unit="FS")
    # Sum broadband power in 20 ms windows spaced 5 ms apart.
    result = tk.spectrogram(sig, window="hann", nfft=320, overlap=0.75, scaling="psd")
    amplitude = np.sqrt(result["values"].sum(axis=0) * result["df_hz"])
    times = result["time_s"]
    # Use a recording-specific threshold and merge closely spaced peaks.
    indices, _ = find_peaks(amplitude, height=0.04, distance=20)
    return times, amplitude, times[indices]


if __name__ == "__main__":
    _, _, peaks = analyze()
    gaps = np.diff(peaks)
    i = int(np.argmax(gaps))
    print(f"Detected {len(peaks)} clicks. Median interval: {np.median(gaps):.3f} s")
    print(f"Longest gap: {peaks[i]:.3f} to {peaks[i+1]:.3f} s ({gaps[i]:.3f} s)")
