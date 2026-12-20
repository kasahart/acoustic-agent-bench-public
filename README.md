# Acoustic Agent Bench

**English** · [日本語](./README.ja.md)

When an operator reports an unusual sound or vibration, can an AI agent decide what to investigate and explain what to do next? Acoustic Agent Bench evaluates how agents plan an investigation, analyze signals, interpret the evidence, and report their findings to engineers and operators.

**Every agent gets the same analysis tools.** Agents choose the metrics and settings and decide what the results mean. Implementing metrics and looking up standards are outside the scope of the evaluation.

Try the [Python toolkit](./toolkit/) on the [labeling machine example](./toolkit/example.py). The bundle includes the 25 Python functions below. The MCP server is available during evaluation only. The toolkit uses wandas and wandas-extras for supported calculations. Run these commands from the repository root with Git and Python 3.10 or newer installed.

```sh
python -m pip install ./toolkit
python toolkit/example.py
```

<details>
<summary>Available tools (Python library and MCP server)</summary>

Agents can call `aabench_toolkit` functions in Python or through an MCP server. Each task leaves tool selection to the agent.

- **Signal inspection** — `signal_info`, `signal_stats`
- **Frequency analysis** — `spectrum`, `spectral_peaks`, `spectrogram`
- **Noise levels** — `sound_level`, `octave_bands`
- **Sound quality** — `loudness`, `sharpness`, `tonality`
- **Vibration and structural dynamics** — `vibration_rms`, `iso20816_zone`, `frf`, `modal_parameters`
- **Rotating machinery** — `rpm_profile`, `order_spectrum`, `order_tracks`, `campbell`, `spectral_kurtosis`, `envelope_spectrum`, `bearing_frequencies`, `gear_frequencies`
- **Plotting** — `plot_waveform`, `plot_spectrum`, `plot_spectrogram`

</details>

## Results

**v0.2.0 · December 20, 2026** · [Interactive leaderboard](https://kasahart.github.io/acoustic-agent-bench-public/)

![Scores for 19 configurations. Claude Opus 5.5 (high) scored 1,570 out of 1,600, Claude Fable 5.2 (unset) scored 1,566, and GPT-6.3-Astra (high) scored 1,560.](./results.en.png)

Blue bars show total points across 16 tasks. Darker green indicates a higher percentage of the points available in each category. Each configuration ran once and received one evaluation. The execution environments varied, so small differences do not establish a reliable ranking.

<details>
<summary>Run conditions and scoring</summary>

Each task uses synthetic data and is worth 100 points, for a maximum of 1,600. A missing submission scores zero. The chart rounds category percentages to whole numbers.

Scoring combines automated numerical checks with an assessment by Claude Opus 5.5. The judge did not see the identity of the model that produced each answer.

- Claude Opus 5.5, Fable 5.2, Sonnet 5.5, and Haiku 5.5 ran as Claude Code subagents. “Unset” means the run did not explicitly specify a reasoning effort.
- Claude Opus 5, 4.8, and 4.5 ran in Claude Code, and the GPT models ran in Codex CLI. Both environments used Docker.
- Qwen models and Muse Glimmer 1.5 30B (Unsloth’s Q8_0) ran locally with llama-server. “On” means thinking mode was enabled. The chart excludes a separate trial with a reduced execution budget.
- DeepSeek-V4.1-Flash-1214 ran twice. The UD-IQ1_S row ran locally with llama.cpp using Unsloth’s UD-IQ1_S quantization (233 GB of weights) and `reasoning_effort` 75. It did not submit an answer for one task, which scored zero. The API row used DeepSeek’s official API with `reasoning_effort` max.

</details>

## Example task · A labeling machine

> I work on a packaging line. Our labeler clicks every time it applies a label. The line was running at a steady speed, but I thought I heard it skip a beat. Could you check the recording and tell our maintenance team where to listen? I’m worried a product might have gone through without a label.

[Download the recording](./labeler.wav) (synthetic audio, 8 seconds, 16 kHz, 16-bit PCM, mono)

Analyze the recording and write a short report explaining your evidence and what the operator should check next.

### How the four scoring categories apply

- **Problem framing (25 points)** — Identify the usual interval between clicks, locate any change, and ask whether sound alone can establish that a label is missing.
- **Accuracy (40 points)** — Check the reported measurements and classifications against reference values. Here, the key measurements are the typical interval and the timing and duration of any longer gap.
- **Technical explanation (20 points)** — Give another engineer enough information to verify how you detected the clicks, which part of the plot supports your conclusion, and what the audio can establish.
- **Operator communication (15 points)** — Tell the operator in plain language where to listen and how to check the product.

<details>
<summary>See the measurements and sample reports for both audiences</summary>

**Measurements**

We detected 15 clicks. The median interval was **0.500 seconds**. The only long gap lasted **1.005 seconds**, from **4.250 to 5.255 seconds** into the recording.

![Clicks occur roughly every half second. The expected peak at 4.75 seconds is absent.](./intervals.en.png)

**For the engineer**

To resolve individual clicks, we used the supplied `spectrogram` tool with a 20 ms Hann window and a 5 ms hop. We computed the broadband RMS amplitude for each frame and counted peaks reaching at least 4% of full scale, with at least 100 ms between peaks.

The dashed line marks the next click expected from the usual rhythm. No peak appears near 4.75 seconds. The recording establishes a missing click. Confirming whether the machine applied a label requires a separate check.

**For the operator**

> Listen from 4 to 6 seconds. The machine usually clicks twice a second, but one click is missing around 4.75 seconds. We can’t tell from the sound alone whether a product missed its label. Find the item that passed through at that time and check it directly or review the inspection camera footage.

</details>

---

We created this example and its audio for public use and excluded them from scoring. To prevent leakage, the evaluation tasks, input data, reference answers, and detailed grading procedures remain private.
