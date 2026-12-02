# GaugeOpt Benchmarks & Verification

> **Note (Test It Yourself):** We ran the GPU tests on a **Google Colab NVIDIA L4 (`torch.bfloat16`)** and the FP64/synthetic checks on **local CPU**, and the NanoGPT-124M runs **did not run for long** (`120` steps, `~246k` tokens on TinyShakespeare—not a full pretraining run). Treat these as sanity checks and **run [`test_bench.py`](test_bench.py) and [`test_gaugeopt.py`](test_gaugeopt.py) on your own hardware, model, and workload before trusting them.**

---

## 1. Exact FP64 Gauge-Invariance Oracle (`test_gaugeopt.py`)

- `GaugeAdamW` (1,000 steps, random power-of-2 scale jumps spanning `2^-20 .. 2^20`, zero grads, `1e5` spikes, `1e-7` vanishing grads): **max relative error `< 1e-12`** vs unscaled FP64 AdamW.
- `GaugeMuon` (`matrix` and `row` block modes, 1,000 steps, same scale jumps & spikes): **max relative error `< 1e-12`** vs unscaled FP64 Muon.
- Triton FP8 kernel parity (`(32, 256)`, `(16, 192)`, `(16, 3072)` in `bfloat16`): stores native `torch.float8_e4m3fn` states and matches PyTorch FP8 fallback within `< 1.5e-2` over 25 steps.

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

## 3. NanoGPT-124M Streaming Benchmark (`NVIDIA L4`, `123.78M` params)

120 steps x `2,048` tokens (`batch=8, seq=256`, `bfloat16`, TinyShakespeare GPT-2 BPE stream, identical init/seed/data order). **Real State VRAM** is measured via `torch.cuda.memory_allocated()` delta across optimizer state allocation:

| Variant | Transport | Real State VRAM (MB) | Step Time (ms) | Val Loss (`start -> end`) |
|---|---|---:|---:|---|
| AdamW (PyTorch `bf16` states) | `True` | 479.9 | 70.8 | 10.899 -> 5.865 |
| **GaugeAdamW (Triton FP8)** | `True` | **245.6** | **57.7** | **10.899 -> 5.819** |
| GaugeAdamW (Triton FP8, no-transport) | `False` | 247.7 | 57.6 | 10.899 -> 8.948 |
| GaugeAdamW (PyTorch INT8) | `True` | 955.8 | 169.2 | 10.899 -> 5.886 |
| GaugeAdamW (PyTorch FP4) | `True` | 950.2 | 369.5 | 10.899 -> 6.367 |
| GaugeMuon (FP32) | `True` | 622.9 | 154.8 | 10.899 -> 5.134 |
| **GaugeMuon (Triton FP8 row)** | `True` | **166.2** | **111.8** | **10.899 -> 5.139** |
| GaugeMuon (Triton FP8 row, no-transport) | `False` | 162.8 | 111.5 | 10.899 -> 10.794 |

---

## 4. Spiky-Gradient Warmup-Free NanoGPT-124M vs `bitsandbytes` (`NVIDIA L4`)

120 steps (`lr=1e-3`, warmup-free) with **50x gradient spikes** injected at steps `20, 50, 80`:

| Variant | Real State VRAM (MB) | Step Time (ms) | Val Loss (`start -> end`) |
|---|---:|---:|---|
| PyTorch `AdamW` | 480.1 | 69.3 | 10.899 -> 6.339 |
| `bitsandbytes Adam8bit` | **245.1** | 64.8 | **10.899 -> 6.300** |
| **GaugeAdamW FP8 (Triton, `transport=True`)** | **245.3** | **56.5** | 10.899 -> 6.389 |
| GaugeAdamW FP8 (Triton, `transport=False`) | 244.8 | 56.7 | 10.899 -> 10.354 |

### Honest Takeaways
- **Real CUDA speed & memory wins with Triton:** `GaugeAdamW (Triton FP8)` stores native `torch.float8_e4m3fn` states (`245.6 MB` real VRAM — matching `bitsandbytes` `245.1 MB` and `~2x` smaller than `bf16` AdamW / `~4x` smaller than `fp32` AdamW) and runs **faster** (`56.5–57.7 ms/step`) than both PyTorch AdamW (`69.3–70.8 ms`) and `bitsandbytes Adam8bit` (`64.8 ms`). `GaugeMuon (Triton FP8 row)` cuts state VRAM to **`166.2 MB`** (`3.75x` smaller than FP32 Muon) and speeds up steps (`111.8 ms` vs `154.8 ms`) while matching FP32 val loss (`5.139` vs `5.134`).
- **Optimizer-state savings vs total VRAM:** On mixed-precision training (`bf16` weights + `bf16` grads + `fp32` master copy + optimizer states), swapping Adam's FP32 `m, v` (`8 bytes/param`) to FP8 (`2 bytes/param`) cuts total model-state memory from `16 -> 10 bytes/param` (`~37.5%`) before activations.
- **Spiky-gradient comparison vs `bitsandbytes`:** `bitsandbytes Adam8bit` achieved slightly lower final val loss on the 50x-spiky run (`6.300` vs `6.389`), while `GaugeAdamW FP8` was faster (`56.5 ms` vs `64.8 ms`) and `transport=True` (`6.389`) decisively prevented the `transport=False` collapse (`10.354`).
- **PyTorch INT8 / FP4 paths remain simulated:** `INT8` and `FP4` currently run unfused PyTorch cast-dequant (`~950 MB` state, `169–370 ms/step`) as math references rather than packed CUDA kernels.
