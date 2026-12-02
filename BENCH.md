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
| AdamW (PyTorch `fused=True`, `bf16` states) | `True` | 480.0 | 59.9 | 10.899 -> 5.891 |
| AdamW (PyTorch `foreach=True`, `bf16` states) | `True` | 485.7 | 72.0 | 10.899 -> 5.865 |
| `bitsandbytes Adam8bit` | `True` | 251.0 | 67.8 | 10.899 -> 5.871 |
| **GaugeAdamW (Triton FP8)** | `True` | **245.5** | **59.7** | **10.899 -> 5.819** |
| GaugeAdamW (Triton FP8, no-transport) | `False` | 247.7 | 57.6 | 10.899 -> 8.948 |
| GaugeAdamW (PyTorch INT8, simulated) | `True` | 955.8 | 169.2 | 10.899 -> 5.886 |
| GaugeAdamW (PyTorch FP4, simulated) | `True` | 950.2 | 369.5 | 10.899 -> 6.367 |
| GaugeMuon (PyTorch FP32, unfused momentum) | `True` | 622.9 | 154.8 | 10.899 -> 5.134 |
| **GaugeMuon (Triton FP8 row)** | `True` | **166.2** | **111.8** | **10.899 -> 5.139** |
| GaugeMuon (Triton FP8 row, no-transport) | `False` | 162.8 | 111.5 | 10.899 -> 10.794 |

---

## 4. Spiky-Gradient Warmup-Free NanoGPT-124M vs `bitsandbytes` (`NVIDIA L4`)

120 steps (`lr=1e-3`, warmup-free) with **50x gradient spikes** injected at steps `20, 50, 80`:

| Variant | Real State VRAM (MB) | Step Time (ms) | Val Loss (`start -> end`) |
|---|---:|---:|---|
| PyTorch `AdamW (fused=True, bf16 states)` | 480.2 | 58.2 | 10.899 -> 6.338 |
| PyTorch `AdamW (foreach=True, bf16 states)` | 481.3 | 70.0 | 10.899 -> 6.339 |
| `bitsandbytes Adam8bit` | 247.0 | 65.7 | **10.899 -> 6.300** |
| **GaugeAdamW FP8 (Triton, `transport=True`)** | **246.1** | **57.9** | 10.899 -> 6.389 |
| GaugeAdamW FP8 (Triton, `transport=False`) | 244.8 | 56.7 | 10.899 -> 10.354 |

### Honest Takeaways
- **Speed & VRAM parity with `fused=True` AdamW (and faster than `bitsandbytes`):** `GaugeAdamW (Triton FP8)` stores native `torch.float8_e4m3fn` states (`245.5 MB` real VRAM, ~`2 bytes/param` — `2×` smaller than `bf16` AdamW states at `4 bytes/param` / `~480 MB`, and `~4×` smaller than `fp32` AdamW states at `8 bytes/param` / `~945 MB`) while matching PyTorch `AdamW (fused=True)` step time (`59.7 ms` vs `59.9 ms` clean; `57.9 ms` vs `58.2 ms` spiky) and beating `bitsandbytes Adam8bit` (`65.7–67.8 ms`).
- **Muon baseline attribution:** `GaugeMuon (FP32)` runs unfused PyTorch ops for its momentum update before `newton_schulz_5`, whereas `GaugeMuon (Triton FP8 row)` uses our fused Triton kernel; the `154.8 ms -> 111.8 ms` speedup comes from **both kernel fusion and 4× lower HBM state traffic**, at `166.2 MB` state VRAM (`3.75x` smaller than FP32 Muon) and matching val loss (`5.139` vs `5.134`).
- **Blunt `bitsandbytes` comparison:** `GaugeAdamW (Triton FP8)` won on speed (`57.9 ms` vs `65.7 ms` spiky; `59.7 ms` vs `67.8 ms` clean) at matching VRAM, `bitsandbytes Adam8bit` edged it slightly on 50×-spike val loss (`6.300` vs `6.389`) via its non-linear quantile codebook, and `GaugeOpt` also covers `Muon` where `bitsandbytes` doesn't.
- **Optimizer-state savings vs total VRAM:** On mixed-precision training (`bf16` weights + `bf16` grads + `fp32` master copy + optimizer states), swapping Adam's FP32 `m, v` (`8 bytes/param`) to FP8 (`2 bytes/param`) cuts total model-state memory from `16 -> 10 bytes/param` (`~37.5%`) before activations.
- **PyTorch INT8 / FP4 paths remain simulated:** `INT8` and `FP4` currently run unfused PyTorch cast-dequant (`~950 MB` state, `169–370 ms/step`) as math references rather than packed CUDA kernels.
