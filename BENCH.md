# GaugeOpt Benchmarks & Verification

> **Note (Test It Yourself):** We ran the GPU tests on a **Google Colab NVIDIA L4 (24 GB)** and the FP64/synthetic checks on **local CPU**, and the NanoGPT-124M runs **did not run for long** (`120` steps, `~246k` tokens on TinyShakespeare—not a full pretraining run). Treat these as sanity checks and **run [`test_bench.py`](test_bench.py) and [`test_gaugeopt.py`](test_gaugeopt.py) on your own hardware, model, and workload before trusting them.**

Reproducible results from [`test_gaugeopt.py`](test_gaugeopt.py) and [`test_bench.py`](test_bench.py), run on **CPU** (FP64 oracle & synthetic stress test) and **NVIDIA L4 (24 GB)** via Colab CLI (NanoGPT 124M).

---

## 1. Exact FP64 Gauge-Invariance Oracle (`test_gaugeopt.py`)

- `GaugeAdamW` (1,000 steps, random power-of-2 scale jumps spanning `2^-20 .. 2^20`, zero grads, `1e5` spikes, `1e-7` vanishing grads): **max relative error `< 1e-12`** vs unscaled FP64 AdamW.
- `GaugeMuon` (`matrix` and `row` block modes, 1,000 steps, same scale jumps & spikes): **max relative error `< 1e-12`** vs unscaled FP64 Muon.
- Naive un-transported (`transport=False`) fails invariance (`> 1e-4` error after a single scale jump).

---

## 2. Synthetic Wide-Dynamic-Range Stress Test (`test_bench.py`)

200 steps sweeping gradient scale `1e-5 -> 1e4 -> 1e-6`, `eps=1e-6`:

| Optimizer | Precision | Transport | Cosine vs FP32 | Rel L2 Err vs FP32 |
|---|---|---|---:|---:|
| GaugeAdamW | FP8 | `True` | **0.9946** | **0.2995** |
| GaugeAdamW | FP8 | `False` | 0.3315 | 1.0183 |
| GaugeAdamW | INT8 | `True` | **0.9959** | **0.0639** |
| GaugeAdamW | INT8 | `False` | 0.2530 | 0.9898 |
| GaugeAdamW | FP4 | `True` | 0.9388 | 423.2909 |
| GaugeAdamW | FP4 | `False` | 0.0529 | 499372006761906.5625 |
| GaugeMuon | FP8 | `True` | **0.9745** | **0.2097** |
| GaugeMuon | FP8 | `False` | 0.5176 | 0.9385 |

---

## 3. NanoGPT-124M Apples-to-Apples Streaming Benchmark (`NVIDIA L4`, `123.78M` params)

120 steps x `2,048` tokens (`batch=8, seq=256`, `bfloat16`, TinyShakespeare GPT-2 BPE stream, identical init/seed/data order):

| Variant | Precision | Transport | State VRAM (MB) | Step Time (ms) | Val Loss (start -> end) |
|---|---|---|---:|---:|---|
| GaugeAdamW | FP32 | `True` | 945.4 | 107.6 | 10.899 -> 5.899 |
| GaugeAdamW | FP8 | `True` | **237.1** | 171.3 | **10.899 -> 5.830** |
| GaugeAdamW | FP8 | `False` | 237.1 | 167.3 | 10.899 -> 11.252 |
| GaugeAdamW | INT8 | `True` | **237.1** | 167.9 | **10.899 -> 5.928** |
| GaugeAdamW | FP4 | `True` | **119.1** | 369.9 | 10.899 -> 6.185 |
| GaugeMuon | FP32 | `True` | 620.4 | 154.9 | 10.899 -> 5.139 |
| GaugeMuon | FP8 | `True` | **155.1** | 210.1 | **10.899 -> 5.152** |
| GaugeMuon | FP8 | `False` | 155.1 | 206.4 | 10.899 -> 7.434 |
| GaugeMuon | INT8 | `True` | **155.1** | 206.5 | 10.899 -> 5.435 |
| GaugeMuon | FP4 | `True` | **77.5** | 342.0 | 10.899 -> 8.101 |

### Honest Takeaways
- **Optimizer-state savings vs total VRAM:** Moving Adam's $m$ and $v$ from FP32 (`8 bytes/param`) to FP8 (`2 bytes/param`) cuts **optimizer state** by `4x` (`945.4 MB -> 237.1 MB` on 124M, or `~56 GB -> ~14 GB` on a 7B model). Accounting for full mixed-precision model state (`bf16` weights + `bf16` grads + `fp32` master copy + optimizer states = `16 -> 10 bytes/param`), total model-state VRAM drops by **`~37.5%`** before activations.
- **Gauge transport is essential for dynamic FP8:** `GaugeAdamW FP8` (`5.830` at `237.1 MB`) and `GaugeMuon FP8` (`5.152` at `155.1 MB`) match their `FP32` baselines (`5.899` and `5.139`) at **4x lower state VRAM** (`6.1x` for FP8 Muon vs FP32 AdamW), while `transport=False` breaks (`11.252` and `7.434`).
- **Storing $\sqrt{v_t}$ with positive floor works at 8-bit and stabilizes 4-bit:** `GaugeAdamW INT8` reaches `5.928` (within `0.029` of `FP32`) and `FP4` converges cleanly to `6.185` (`8x` state reduction), though 4-bit Muon (`8.101`) loses meaningful convergence vs FP32 (`5.139`).
- **Step time overhead:** Because this pure-PyTorch reference runs cast/dequant simulation instead of fused CUDA/Triton kernels, simulated `FP8`/`INT8` adds ~55–64 ms/step over native `FP32`.

---

## 4. Spiky-Gradient Warmup-Free NanoGPT-124M vs `bitsandbytes` (`NVIDIA L4`)

120 steps (`lr=1e-3`, warmup-free) with **50x gradient spikes** injected at steps `20, 50, 80`:

| Variant | Step Time (ms) | Val Loss (start -> end) |
|---|---:|---|
| PyTorch `AdamW` (FP32) | 69.0 | 10.899 -> 6.435 |
| `bitsandbytes Adam8bit` | **63.3** | **10.899 -> 6.330** |
| `GaugeAdamW FP8 (transport=True)` | 171.6 | 10.899 -> 6.483 |
| `GaugeAdamW FP8 (transport=False)` | 166.3 | 10.899 -> 8.306 |

- **`bitsandbytes Adam8bit` wins on both speed (`63.3 ms`) and spiky-gradient loss (`6.330`):** Its fused CUDA kernel + dynamic-tree 8-bit quantization outperforms our unfused PyTorch FP8 simulation on AdamW.
- **What this benchmark still proves:** Inside dynamic-scaled FP8, `transport=True` (`6.483`) beats `transport=False` (`8.306`) cleanly, and `GaugeOpt` remains the reference for exact recurrence transport + **low-bit Muon** (`bitsandbytes` has no Muon).
