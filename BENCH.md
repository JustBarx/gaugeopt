# GaugeOpt Benchmarks & Verification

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
| GaugeAdamW | INT8 | `True` | 0.9894 | 12583.7123 |
| GaugeAdamW | INT8 | `False` | 0.2423 | 8717.0598 |
| GaugeAdamW | FP4 | `True` | 0.9109 | 792961.1782 |
| GaugeAdamW | FP4 | `False` | 0.0319 | 502995527987419.6250 |
| GaugeMuon | FP8 | `True` | **0.9745** | **0.2097** |
| GaugeMuon | FP8 | `False` | 0.5176 | 0.9385 |

---

## 3. NanoGPT-124M Streaming Benchmark (`NVIDIA L4`, `123.78M` params)

120 steps x `2,048` tokens (`batch=8, seq=256`, `bfloat16`, TinyShakespeare GPT-2 BPE stream):

| Variant | Precision | Transport | State VRAM (MB) | Step Time (ms) | Val Loss (start -> end) |
|---|---|---|---:|---:|---|
| GaugeAdamW | FP32 | `True` | 945.4 | 107.7 | 10.899 -> 5.899 |
| GaugeAdamW | FP8 | `True` | **237.1** | 166.0 | **10.899 -> 5.896** |
| GaugeAdamW | FP8 | `False` | 237.1 | 160.6 | 10.899 -> 184.069 |
| GaugeAdamW | INT8 | `True` | 237.1 | 162.6 | 10.899 -> 3487.742 |
| GaugeAdamW | FP4 | `True` | 119.1 | 363.3 | 10.899 -> 272677750.000 |
| GaugeMuon | FP8 | `True` | **155.1** | 206.4 | **10.899 -> 5.159** |

### Honest Takeaways
- **FP8 works cleanly:** `GaugeAdamW FP8` matches `FP32` validation loss (`5.896` vs `5.899`) at **4x lower optimizer state VRAM** (`237.1 MB` vs `945.4 MB`), while naive dynamic FP8 without recurrence transport diverges (`184.069`). `GaugeMuon FP8` hits `5.159` at `155.1 MB` state VRAM (`6.1x` smaller than FP32 AdamW).
- **Why uniform INT8/FP4 blew up on AdamW:** Even with linear $\sqrt{v_t}$ scaling, uniform INT8 (`1/127`) and FP4 (`0.5/6.0`) round small-magnitude elements' `r_bar` down to `0.0`, causing `m / (0 + eps)` (`1e8`) spikes. INT8/FP4 AdamW needs non-zero denominator flooring or nonlinear/log quantization (unlike FP8 E4M3, whose subnormals span `~2.3e5x`).
- **Step time overhead:** Because this pure-PyTorch reference runs cast/dequant simulation instead of fused CUDA/Triton kernels, `FP8` adds ~58 ms/step over native `FP32`.
