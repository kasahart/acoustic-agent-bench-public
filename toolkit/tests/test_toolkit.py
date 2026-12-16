"""Smoke-test the installed toolkit on public and elementary synthetic inputs."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram

import aabench_toolkit as tk


class ToolkitTest(unittest.TestCase):
    def test_public_example(self):
        script = Path(__file__).resolve().parents[1] / "example.py"
        completed = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
        self.assertEqual(completed.stdout.splitlines(), [
            "Detected 15 clicks. Median interval: 0.500 s",
            "Longest gap: 4.250 to 5.255 s (1.005 s)",
        ])

    def test_spectrogram_frame_alignment(self):
        fs = 16000
        x = np.random.default_rng(1).normal(size=439)
        result = tk.spectrogram(tk.Signal(x, fs, "FS"), nfft=75, overlap=0.5)
        f, t, psd = spectrogram(x, fs, window="hann", nperseg=75, noverlap=38)
        np.testing.assert_allclose(result["freq_hz"], f)
        np.testing.assert_allclose(result["time_s"], t)
        np.testing.assert_allclose(result["values"], psd, rtol=1e-10)

    def test_registry(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fs = 48000
            time = np.arange(2 * fs) / fs
            pressure = 0.05 * np.sin(2 * np.pi * 375 * time)
            pressure += np.random.default_rng(0).normal(0, 0.001, len(time))
            tacho = (np.arange(len(time)) % 1600 < 400).astype(float)
            response = 2 * pressure
            path = str(folder / "test.wav")
            wavfile.write(path, fs, np.column_stack([pressure, tacho, response]).astype(np.float32))
            channels = [
                {"name": name, "unit": unit, "full_scale": 1.0}
                for name, unit in [("mic", "Pa"), ("tacho", "V"), ("acc", "m/s^2")]
            ]
            (folder / "meta.json").write_text(json.dumps({"channels": channels}), encoding="utf-8")

            frf = tk.frf(path, "mic", "acc", response_quantity="acceleration")
            args = {
                "frf": (path, "mic", "acc"),
                "rpm_profile": (path, "tacho"),
                "order_spectrum": (path, "mic", "tacho"),
                "order_tracks": (path, "mic", "tacho", [1.0, 2.0]),
                "campbell": (path, "mic", "tacho"),
                "envelope_spectrum": (path, "mic", [250, 750]),
                "bearing_frequencies": (1800, 7, 3, 20),
                "gear_frequencies": (1200, 20, 35),
                "vibration_rms": (path, "acc", "m/s^2", "acceleration", 100, 2000),
                "iso20816_zone": (1.8, 2, "rigid"),
                "modal_parameters": (frf,),
            }

            self.assertEqual(len(tk.REGISTRY), 25)
            for name, entry in tk.REGISTRY.items():
                with self.subTest(tool=name):
                    if name.startswith("plot_"):
                        out = folder / f"{name}.png"
                        result = entry["fn"](path, str(out))
                        self.assertGreater(out.stat().st_size, 0)
                    else:
                        result = entry["fn"](*args.get(name, (path,)))
                    self.assertEqual(result["tool"], name)

            stats = tk.signal_stats(path)
            self.assertAlmostEqual(stats["rms"], float(np.sqrt(np.mean(pressure**2))), places=7)
            self.assertEqual(sum(stats["histogram"]["counts"]), len(time))
            np.testing.assert_allclose(tk.rpm_profile(path, "tacho")["rpm"], 1800)
            np.testing.assert_allclose(frf["magnitude"], 2.0)
            np.testing.assert_allclose(frf["coherence"], 1.0)
            spectrum = tk.spectrum(path, nfft=4096)
            self.assertEqual(spectrum["freq_hz"][np.argmax(spectrum["values"])], 375.0)
            self.assertAlmostEqual(max(spectrum["values"]), 0.05 / np.sqrt(2), places=4)


if __name__ == "__main__":
    unittest.main()
