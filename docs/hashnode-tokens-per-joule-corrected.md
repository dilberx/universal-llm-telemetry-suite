> **Correction, December 24, 2026.** The original post claimed a 2.7× efficiency gap (M1 Pro 2.42 T/J, RTX 3080 0.90 T/J). I've withdrawn that ratio. The 3080 figure averaged power over model load and was too high: measured over decode alone it is 0.65 T/J. The M1 Pro figure is unverified, because two sets of my runs disagree on its power by about 2×. I've also withdrawn the Llama-3.1-8B Q8\_0 result (22 t/s at 35W, 13.7GB), which has no recorded run behind it. New batching measurements are below, prompted by a question from Dario Albers in the comments.

Most GPU benchmarks report tokens/sec, but that metric ignores the dominant driver of real-world inference cost: energy. I built a cross-platform telemetry suite to measure Tokens Per Joule (T/J) — tokens/sec ÷ watts — alongside throughput. Think of it as miles per gallon for inference. The answer turns out to depend heavily on how many requests you serve at once.

### TL;DR

*   **Metric:** Tokens Per Joule (T/J) = tokens/sec ÷ watts. The inference equivalent of miles per gallon.
    
*   **One request at a time:** the RTX 3080 gets **0.65 T/J** on Qwen2.5-3B Q4\_K\_M. The M1 Pro reads **2.42 T/J**, but that figure is provisional.
    
*   **Under load:** the same 3080 reaches **13.4 T/J** at 128 concurrent requests. It passes the M1 Pro's single-stream figure somewhere between 4 and 8. I haven't measured the M1 Pro with batching.
    
*   **Methodology:** 11 GGUF models on the M1 Pro and 5 on the 3080, 3 context windows, 10 runs per config, 95% confidence intervals, automated WikiText-2 perplexity validation. The batching test is separate: one model, 3 runs per batch size.
    
*   **Open:** Pluggable architecture — adding AMD/Intel is ~100 LOC. Hardware ledger accepting community PRs.
    

**Repo:** [github.com/dilberx/universal-llm-telemetry-suite](https://github.com/dilberx/universal-llm-telemetry-suite)

* * *

## Why Tokens Per Joule?

Tokens per second tells you how fast a GPU generates text. It doesn't tell you how much that speed costs.

**Tokens Per Joule = Tokens/Sec ÷ Watts.**

Here's what that looks like in practice. At 1M tokens/day inference load:

```plaintext
RTX 3080, 1 request    (0.65 T/J):  1,000,000 / 0.65  = 1,538,462 J = 0.427 kWh/day
RTX 3080, 128 requests (13.36 T/J): 1,000,000 / 13.36 =    74,850 J = 0.021 kWh/day
```

At $0.12/kWh, that's roughly **$0.051/day vs $0.0025/day** for the same card and the same model, about a 20× difference. Small on a single machine, but it compounds across a fleet running 24/7. This counts decode energy on the GPU board only.

For any team where energy cost or power budget matters — edge devices, on-premise clusters, sustainability-conscious deployments — T/J is the metric that maps directly to operational cost.

* * *

## Power Measurement Methodology

Before showing the data, I want to be upfront about how power is measured — because this is the single biggest source of confusion in cross-platform GPU benchmarks.

**NVIDIA RTX 3080:** Power is read via `pynvml`, which reports **GPU board power**, including VRAM. It does NOT include CPU, system RAM, or PSU losses.

**Apple M1 Pro:** Power is read via `sudo powermetrics`, using its `combined_power` value. That is an estimate for the chip, not whole-system power.

**What this means:** The two are not directly comparable. The original post said the mismatch favours NVIDIA. I no longer stand by that, since the NVIDIA figure includes memory and, as far as I know, the Apple one does not.

**What I got wrong:** The telemetry suite samples power every 500ms and averages it over the whole process, including model load, then divides decode speed by that average. On the 3080 this gave 207W when the card actually draws 328W while decoding, which inflated its T/J. The M1 Pro runs were averaged the same way, but their power logs mostly miss the model load, so it changes those numbers by only about 1–3%.

The M1 Pro has a different problem. For the same model at similar speed, one set of runs recorded 21.8W and another 46.1W (Phi-4-mini, 1.86 vs 0.96 T/J). Until I re-measure it, treat every M1 Pro efficiency number here as provisional.

Power and memory usage are logged into `thermal_log.csv` for every run, plus temperature and clock speed on NVIDIA.

* * *

## The Reference Data

**Hardware:**

*   NVIDIA RTX 3080 10GB GDDR6X (Linux, CUDA, latest stable driver)
    
*   Apple M1 Pro 32GB UMA (macOS, Metal via llama.cpp)
    

**Software:** [llama.cpp](https://github.com/ggerganov/llama.cpp) (Metal and CUDA builds), models in [GGUF format](https://github.com/ggerganov/ggml) (a binary format optimized for fast loading and inference with quantized LLMs) from Hugging Face.

**Workload:** 11 GGUF models on the M1 Pro (3B to 11B, including Qwen-2.5, Mistral, Llama-3.1, Phi-4-mini, Gemma-2 and Falcon) and 5 on the 3080 (Qwen-2.5-3B at three quantizations, Mistral-7B and Llama-3.1-8B), 3 context window sizes (512, 2048, 8192 tokens), 10 runs per configuration, 95% confidence intervals computed from the distribution. WikiText-2 perplexity measured alongside throughput to verify that quantization-driven speed gains don't degrade output quality.

Single-stream results for Qwen-2.5-3B Q4\_K\_M:

| Metric | RTX 3080 (10GB) | M1 Pro (32GB UMA) |
| --- | --- | --- |
| Decode speed | 214 t/s | 48 t/s |
| Power | 328W board, decode only | ~20W chip, whole-run average |
| T/J | 0.65 | 2.42 (provisional) |

The 3080 numbers come from the December rerun on a newer llama.cpp build; the M1 Pro numbers are from the original runs. The 3080 is far faster. For a single request the M1 Pro looks more efficient, but I can't put a reliable number on the gap yet.

* * *

## What Happens Under Load

A single request doesn't use all of the GPU's compute, yet the card already draws close to full power. So I ran the same model on the 3080 with more requests in parallel, counting only the energy used during decode:

| Concurrent requests | Decode tokens/s | Board power | T/J |
| --- | --- | --- | --- |
| 1 | 214 | 328W | 0.65 |
| 2 | 385 | 335W | 1.15 |
| 4 | 660 | 314W | 2.10 |
| 8 | 1,184 | 326W | 3.64 |
| 16 | 2,123 | 322W | 6.60 |
| 32 | 2,807 | 316W | 8.89 |
| 64 | 3,750 | 320W | 11.73 |
| 128 | 4,260 | 319W | 13.36 |

Power barely moves, so nearly all the extra throughput is an efficiency gain. Prefill at 128 requests gets about 30 T/J, so it costs less than half as much energy per token as decode.

Two caveats. The M1 Pro should also improve with batching, so this doesn't show which machine wins under load. And this is a synthetic steady-state test with no sampling and no requests arriving or leaving, so real serving will come in lower.

* * *

## The VRAM Boundary

Model weights and KV cache both have to fit in memory. On a 10GB card that is a hard ceiling: an 8-bit 8B model takes about 8.5GB before any context is added. The M1 Pro's 32GB of unified memory gives far more headroom.

This isn't an Apple-vs-NVIDIA argument. It's a memory architecture observation. When a workload exceeds discrete VRAM capacity, the hardware is out of the game regardless of compute throughput. Apple's UMA — and increasingly, Intel's shared memory architecture on Arc — sidesteps this by treating system RAM and GPU memory as a single pool.

**Practical mitigations for the VRAM boundary:**

*   Drop to Q4\_K\_M quantization (roughly halves memory at acceptable perplexity cost — our data shows Q4\_K\_M is the Pareto sweet spot)
    
*   Reduce context window from 8192 to 2048 (significant KV cache savings)
    
*   Use a larger-VRAM discrete card (RTX 3090 24GB, RTX 4090 24GB)
    
*   For Apple Silicon: UMA makes this a non-issue up to your total system RAM
    

* * *

## The Architecture

The telemetry architecture uses a pluggable Abstract Base Class (`TelemetryProvider`) with four contract methods: `get_hardware_info()`, `start()`, `stop()`, and `get_cli_flags()`. Each hardware vendor gets its own provider:

*   **NvidiaProvider** — `pynvml` for GPU board power, temperature, VRAM, and SM clock speed at 500ms intervals via a daemon thread.
    
*   **AppleSiliconProvider** — `sudo powermetrics` with plist output for chip power. `psutil` for per-PID RSS tracking (macOS doesn't expose GPU-specific memory for Metal workloads).
    
*   **ROCmProvider / IntelProvider** — Stub implementations with documented API surfaces (`rocm-smi`, `xpu-smi`). Adding a new backend is ~100 lines of code with no changes to the core benchmark logic.
    

The orchestrator spawns inference via `llama-cli`, links the process PID to the telemetry provider for accurate memory tracking, and computes 95% confidence intervals from 10-run distributions.

* * *

## Limitations and Open Questions

T/J isn't always the primary metric. For low-latency interactive applications (chatbots, real-time coding assistants), raw tokens/sec directly affects user experience — and the RTX 3080 wins throughput on workloads that fit its VRAM. A 4090 or 5090 would win by even more.

T/J becomes the dominant metric when:

*   You're running inference at scale and energy is a line item
    
*   You're on a power-constrained device (laptop, edge, mobile)
    
*   You're choosing hardware for batch/offline inference where latency isn't critical
    
*   Sustainability and carbon footprint factor into procurement decisions
    

Other limitations to note:

*   **Sample size:** This is two devices. The efficiency frontier needs dozens of data points to be truly useful — which is why the repo is open for contributions.
    
*   **Power measurement asymmetry:** Apple reports an estimate for the chip; NVIDIA reports the GPU board, memory included. We cannot make them identical without external metering hardware. We chose transparency over normalization.
    
*   **Driver and firmware dependency:** Results may vary across driver versions. The exact versions used are documented in the repo's hardware configuration files.
    
*   **Workload scope:** The batching test covers one model on one GPU. Batched results for Apple Silicon are still missing.
    

* * *

## The Frontier Is Open

The M1 Pro vs RTX 3080 data is a reference baseline, not a destination.

**Apple M5 is live.** Does the M5's bandwidth leap translate to T/J gains, or is Apple's efficiency already near its ceiling? And how much does it gain from batching?

**NVIDIA Blackwell is shipping.** How far do the RTX 5090 and B200 move the T/J curve, at one request and under full load?

**AMD ROCm is maturing.** Consumer RDNA3+ and data-center MI300X are completely unmapped in open efficiency benchmarks.

**Intel Arc is emerging.** Arc's shared memory architecture offers a third data point between Apple UMA and traditional discrete VRAM.

If you have access to any of this hardware, Setup is straightforward (model download is ~25GB, so budget time for that):

```bash
git clone https://github.com/dilberx/universal-llm-telemetry-suite
cd universal-llm-telemetry-suite
python3 -m venv venv && source venv/bin/activate
pip install -r requirements-apple-silicon.txt  # or requirements.txt for NVIDIA
python src/download_models.py                  # ~25GB of GGUF models
sudo ./venv/bin/python src/orchestrator.py
```

Submit a PR with your `results/<hardware-slug>/` folder to get featured in the global hardware ledger.

The efficiency frontier is a community project. The data so far is two data points. The map needs all of them.

* * *

**Repo:** [github.com/dilberx/universal-llm-telemetry-suite](https://github.com/dilberx/universal-llm-telemetry-suite)

**Raw data:** `results/master_ledger.csv`, `results/m1_pro/production_benchmarks.csv`, `results/reference_benchmarks/rtx_3080_baseline/production_benchmarks.csv`, `reports/experiments/batch_energy_20261224_080916.json`
