# How GaugeOpt Works (The Math)

If an optimizer update is invariant to positive rescaling of its internal state, that scale $a_t > 0$ is a **gauge**. Dynamically changing $a_t$ keeps low-bit optimizer states (FP8, INT8, simulated FP4) inside their sweet spot—avoiding overflow and underflow—**provided** you transport the EMA recurrence when $a_t$ changes.

---

## 1. Exact Gauge Transport

### Muon (`GaugeMuon`)
Store normalized momentum $\bar{m}_t = m_t / a_t$:

$$\bar{m}_t = \beta \frac{a_{t-1}}{a_t} \bar{m}_{t-1} + (1 - \beta) \frac{g_t}{a_t}$$

- When $a_t$ is a single positive scalar per matrix (`block_mode="matrix"`), $\text{Polar}(\bar{m}_t) = \text{Polar}(m_t)$ identically—so Newton–Schulz never even needs to multiply back by $a_t$.
- When using per-row scales (`block_mode="row"`), each row's $\bar{m}_{t,i}$ is transported identically and reconstructed as $m_{t,i} = a_{t,i} \bar{m}_{t,i}$ before Newton–Schulz.

### AdamW (`GaugeAdamW`)
Store $\bar{m}_t = m_t / a_t$, $\bar{v}_t = v_t / a_t^2$, and normalized $\bar{\epsilon}_t = \epsilon / a_t$:

$$\bar{m}_t = \beta_1 \frac{a_{t-1}}{a_t} \bar{m}_{t-1} + (1 - \beta_1) \frac{g_t}{a_t}, \qquad \bar{v}_t = \beta_2 \left(\frac{a_{t-1}}{a_t}\right)^2 \bar{v}_{t-1} + (1 - \beta_2) \left(\frac{g_t}{a_t}\right)^2$$

$$\Delta_t = \frac{\bar{m}_t / (1 - \beta_1^t)}{\sqrt{\bar{v}_t / (1 - \beta_2^t)} + \epsilon / a_t}$$

In exact arithmetic, $a_t$ cancels out **identically**—including both bias corrections and $\epsilon$. Choosing $a_t$ as powers of 2 ($2^k$) ensures $a_t^2 = 4^k$ is also an exact power of 2 with zero mantissa rounding error during rescaling.

---

## 2. Honest Limits & Failure Modes

- **Quantization noise remains:** Gauge transport makes *rescaling* algebraically exact, not the low-bit rounding inside FP8/INT8/FP4. At 4-bit (`FP4 E2M1`), coarse mantissa steps still introduce quantization error—especially on $v_t$ if gradients vary by huge factors within the same block/row.
- **Simulated storage in PyTorch:** This reference implementation uses `torch.float8_e4m3fn` / simulated INT8 / simulated FP4 cast-dequant inside standard PyTorch ops to verify math and convergence. True wall-clock speedup and real VRAM reduction require fused custom CUDA/Triton kernels that store packed `uint8`/`int8`/`fp4` tensors directly.
- **Mild-regime tie:** When gradient magnitudes stay well within normal FP8 range without sharp scale jumps, standard dynamic block scaling already tracks closely; gauge transport shines specifically on wide dynamic-range swings, tiny $\epsilon$, and sudden spikes.
