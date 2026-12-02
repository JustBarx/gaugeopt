# GaugeOpt

*AI-assisted with Gemini 4 Hydrogen.*

Exact gauge-transported low-precision optimizer states (`GaugeAdamW` and `GaugeMuon`) in PyTorch with **fused Triton FP8 CUDA kernels** (native 1-byte `float8_e4m3fn` state storage).

Dynamically rescale per-row or per-matrix optimizer states across wide gradient swings (`1e-6 .. 1e6`) while preserving the **exact** underlying EMA recurrence and Adam's $\epsilon$ term.

> Read [`USES.txt`](USES.txt) before adopting to see when you need this (and when not to).

---

## Quickstart

Dependencies: `torch` (plus `triton` — preinstalled on Linux/Colab CUDA — for fused 1-byte FP8 kernels).

```python
from gaugeopt import GaugeAdamW, GaugeMuon

# Drop-in FP8 GaugeAdamW (4x smaller state vs fp32 / 2x vs bf16, matches convergence)
opt = GaugeAdamW(model.parameters(), lr=6e-4, precision="fp8", transport=True)

# Or FP8 GaugeMuon for 2D hidden weights + FP8 GaugeAdamW for 1D/embeddings
embed_ids = {id(model.wte.weight), id(model.wpe.weight)}
opt = GaugeMuon(
    [
        {"params": [p for p in model.parameters() if id(p) not in embed_ids], "use_muon": True},
        {"params": [p for p in model.parameters() if id(p) in embed_ids], "use_muon": False},
    ],
    lr=2e-3,
    adamw_lr=6e-4,
    precision="fp8",
    transport=True,
)
```

---

## What Each File Is For

| File | Purpose |
|---|---|
| [`gaugeopt.py`](gaugeopt.py) | `GaugeAdamW`, `GaugeMuon`, power-of-2 gauge transport, FP8/INT8/FP4 quantizers, and VRAM estimator. |
| [`test_gaugeopt.py`](test_gaugeopt.py) | 1,000-step FP64 gauge-invariance oracle (`< 1e-12` rel err), zero/spike/vanishing edge cases. |
| [`test_bench.py`](test_bench.py) | Reproducible synthetic dynamic-range stress test + NanoGPT-124M benchmark. |
| [`BENCH.md`](BENCH.md) | Recorded FP64 oracle, synthetic stress test, and NVIDIA L4 NanoGPT-124M results. |
| [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) | Exact recurrence transport math + honest quantization limits. |
| [`USES.txt`](USES.txt) | Plain-English guide on when to use GaugeOpt (and when not to). |
| [`LICENSE`](LICENSE) | Apache License 2.0. |

---

## Running Tests & Benchmarks

```bash
python -m unittest discover -v
python test_bench.py
```

---

## Support

[pls gib moni](gib_moni.md)
