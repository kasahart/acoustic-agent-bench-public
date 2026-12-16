# aabench-toolkit (Python preview)

[Back to Acoustic Agent Bench](../README.md)

This preview bundles 22 analysis functions and 3 plotting functions with the public example. It excludes the MCP server, evaluation tasks, input data, generators, reference answers, scoring code and run logs.

- **wandas** computes Welch spectra, spectrograms, spectral peaks and kurtosis, envelope spectra, FRFs, coherence and supported sound level settings.
- **wandas-extras** provides tachometer edge detection, order analysis, modal analysis, amplitude histograms and full-scale checks.
- **aabench-toolkit** exposes the agent-facing Python API, converts units and result formats, and implements the remaining calculations. MoSQITo provides the optional sound quality metrics.

The benchmark results in the repository were measured with the benchmark's built-in implementation. This preview uses the same function names and output formats. Some values, including spectral kurtosis and A-weighted levels, can differ because the implementations use different frame boundaries or filters.

## Try the example

From this directory, run the following commands in a Python 3.10 or newer virtual environment with Git installed.

```sh
python -m pip install .
python example.py
```

The [example script](./example.py) looks for an unusually long gap between clicks in a [synthetic recording of a labeling machine](../labeler.wav). It uses `spectrogram` to compute the root mean square (RMS) amplitude for each time window. The peak detection settings are specific to this recording.

Expected output

```text
Detected 15 clicks. Median interval: 0.500 s
Longest gap: 4.250 to 5.255 s (1.005 s)
```

The recording is uncalibrated, so amplitudes are relative. The audio alone cannot establish whether a product missed its label.

## Explore the functions

```python
import aabench_toolkit as tk

for name, item in tk.REGISTRY.items():
    print(item["group"], name)

help(tk.spectrogram)
```

Plotting uses Matplotlib and the optional sound quality metrics use MoSQITo. To install with the sound quality dependencies, run `python -m pip install ".[plots,psycho]"`.

### Working with WAV files

The example reads 16-bit PCM samples with `scipy.io.wavfile.read`, divides them by 32768, and passes the result to `tk.Signal`. Adjust the scaling for other sample formats.

When passing a WAV path directly to a tool, place a `meta.json` file alongside the WAV file. For the included recording, use the following settings.

```json
{"channels":[{"name":"labeler","unit":"FS","full_scale":0.000030517578125}]}
```

The reader multiplies each channel’s raw sample values by its `full_scale` factor. For sound pressure levels and sound quality metrics, use a recording calibrated in pascals (Pa).
