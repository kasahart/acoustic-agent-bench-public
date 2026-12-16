# aabench-toolkit (Python preview)

[Back to Acoustic Agent Bench](../README.md)

This preview includes 22 analysis functions and 3 plotting functions from the default Acoustic Agent Bench implementation. It omits the MCP server, alternative backends, and run logging. It also excludes the evaluation tasks, input data, generators, reference answers, and scoring code.

The default implementation uses NumPy and SciPy for signal processing and MoSQITo for sound quality metrics. It runs without wandas.

## Try the example

From this directory, run the following commands in a Python 3.10 or newer virtual environment.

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

Plotting requires Matplotlib, and sound quality metrics require MoSQITo. To install both, run `python -m pip install ".[plots,psycho]"`.

### Working with WAV files

The example reads 16-bit PCM samples with `scipy.io.wavfile.read`, divides them by 32768, and passes the result to `tk.Signal`. Adjust the scaling for other sample formats.

When passing a WAV path directly to a tool, place a `meta.json` file alongside the WAV file. For the included recording, use the following settings.

```json
{"channels":[{"name":"labeler","unit":"FS","full_scale":0.000030517578125}]}
```

The reader multiplies each channel’s raw sample values by its `full_scale` factor. For sound pressure levels and sound quality metrics, use a recording calibrated in pascals (Pa).
