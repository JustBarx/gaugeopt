"""Gauge-Transported Low-Precision Optimizer States (GaugeOpt).

Exact scale-transported EMA recurrences for AdamW and Muon so low-bit states
(FP8, INT8, simulated FP4) can dynamically rescale per-block/matrix without
breaking the underlying optimizer recurrence or Adam's epsilon term.
"""

from __future__ import annotations

import math
from typing import Iterable, Literal

import torch
from torch.optim import Optimizer

PrecisionMode = Literal["fp32", "fp8", "int8", "fp4"]

# FP4 E2M1 positive representable magnitudes (max = 6.0)
_FP4_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _quant_max(precision: PrecisionMode) -> float:
    if precision == "fp8":
        return 448.0  # IEEE/OCP E4M3 max normal
    if precision == "int8":
        return 127.0
    if precision == "fp4":
        return 6.0  # E2M1 max
    return 1.0


def _quant_min_pos(precision: PrecisionMode) -> float:
    """Smallest positive representable magnitude for low-bit formats (prevents 0-division in Adam r_bar)."""
    if precision == "fp8":
        return 2.0**-9  # E4M3FN smallest subnormal
    if precision == "int8":
        return 1.0
    if precision == "fp4":
        return 0.5  # E2M1 smallest positive
    return 0.0


def quantize_dequantize(x: torch.Tensor, precision: PrecisionMode, positive_floor: bool = False) -> torch.Tensor:
    """Simulate/apply low-precision storage on already-normalized state tensor x."""
    if precision == "fp32":
        return x
    if precision == "int8":
        q = torch.clamp(torch.round(x), -127.0, 127.0).to(x.dtype)
    elif precision == "fp8":
        if hasattr(torch, "float8_e4m3fn"):
            clamped = torch.clamp(x, -448.0, 448.0)
            q = clamped.to(torch.float8_e4m3fn).to(x.dtype)
        else:
            q = torch.clamp(x, -448.0, 448.0)
    elif precision == "fp4":
        sign = torch.sign(x)
        ax = torch.abs(x).clamp(max=6.0)
        levels = torch.tensor(_FP4_MAGS, device=x.device, dtype=x.dtype)
        idx = torch.argmin(torch.abs(ax.unsqueeze(-1) - levels), dim=-1)
        q = sign * levels[idx]
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    if positive_floor:
        qmin = _quant_min_pos(precision)
        q = torch.where(x > 0, torch.clamp(q, min=qmin), q)
    return q


def state_bytes_per_elem(precision: PrecisionMode) -> float:
    if precision == "fp32":
        return 4.0
    if precision in ("fp8", "int8"):
        return 1.0
    if precision == "fp4":
        return 0.5
    raise ValueError(f"Unsupported precision: {precision}")


def _next_pow2_scale(
    abs_max: torch.Tensor,
    prev_scale: torch.Tensor,
    target_max: float,
    min_scale: float = 2.0**-40,
    max_scale: float = 2.0**40,
) -> torch.Tensor:
    """Choose a power-of-2 gauge scale keeping normalized values near 0.75 * target_max."""
    desired = abs_max / max(target_max * 0.75, 1e-12)
    nonzero = abs_max > 0
    safe_desired = torch.where(nonzero, desired.clamp(min=min_scale, max=max_scale), prev_scale)
    exp = torch.ceil(torch.log2(safe_desired))
    new_scale = torch.pow(2.0, exp).clamp(min=min_scale, max=max_scale)
    return torch.where(nonzero, new_scale, prev_scale)


def newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration approximating Polar(G) = U V^T."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    if G.dtype == torch.float64:
        X = G
    elif G.is_cuda:
        X = G.bfloat16()
    else:
        X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    norm = X.norm()
    if norm <= 1e-30:
        return torch.zeros_like(G)
    X = X / norm
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class GaugeAdamW(Optimizer):
    """AdamW with exact gauge-transported low-precision momentum & RMS states.

    Stores m_bar_t = m_t / a_t and r_bar_t = sqrt(v_t) / b_t per row (or tensor)
    so both m and sqrt(v) use the linear dynamic range of FP8/INT8/FP4 instead of
    squaring gradients into v_t. Scales Adam's recurrence and epsilon exactly.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        precision: PrecisionMode = "fp8",
        transport: bool = True,
        per_row: bool = True,
        scale_dtype: torch.dtype = torch.float32,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            precision=precision,
            transport=transport,
            per_row=per_row,
            scale_dtype=scale_dtype,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None, custom_scales: dict[int, torch.Tensor | tuple[torch.Tensor, torch.Tensor]] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            precision: PrecisionMode = group["precision"]
            transport: bool = group["transport"]
            per_row: bool = group["per_row"]
            scale_dtype: torch.dtype = group["scale_dtype"]
            qmax = _quant_max(precision)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                st = self.state[p]
                use_row = per_row and p.ndim >= 2
                scale_shape = (p.shape[0],) + (1,) * (p.ndim - 1) if use_row else (1,) * p.ndim

                if len(st) == 0:
                    st["step"] = 0
                    st["m_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                    st["r_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                    st["a"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)
                    st["b"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)

                st["step"] += 1
                t = st["step"]
                a_prev, b_prev = st["a"], st["b"]
                m_prev, r_prev = st["m_bar"], st["r_bar"]
                g_work = g.to(scale_dtype)

                if custom_scales is not None and id(p) in custom_scales:
                    cs = custom_scales[id(p)]
                    if isinstance(cs, tuple):
                        a_t = cs[0].to(device=p.device, dtype=scale_dtype).reshape(scale_shape)
                        b_t = cs[1].to(device=p.device, dtype=scale_dtype).reshape(scale_shape)
                    else:
                        a_t = cs.to(device=p.device, dtype=scale_dtype).reshape(scale_shape)
                        b_t = a_t
                elif precision == "fp32":
                    a_t, b_t = a_prev, b_prev
                else:
                    g_abs = torch.abs(g_work)
                    m_cand = torch.maximum(beta1 * torch.abs(m_prev * a_prev), (1.0 - beta1) * g_abs)
                    r_cand = torch.sqrt(
                        beta2 * (r_prev * b_prev) ** 2 + (1.0 - beta2) * (g_abs ** 2)
                    )
                    if use_row:
                        m_max = m_cand.amax(dim=tuple(range(1, p.ndim)), keepdim=True)
                        r_max = r_cand.amax(dim=tuple(range(1, p.ndim)), keepdim=True)
                    else:
                        m_max = m_cand.amax().reshape(scale_shape)
                        r_max = r_cand.amax().reshape(scale_shape)
                    a_t = _next_pow2_scale(m_max, a_prev, qmax)
                    b_t = _next_pow2_scale(r_max, b_prev, qmax)

                if transport:
                    ra = a_prev / a_t
                    rb = b_prev / b_t
                    m_bar = beta1 * ra * m_prev + (1.0 - beta1) * (g_work / a_t)
                    r_sq = beta2 * (rb * r_prev) ** 2 + (1.0 - beta2) * ((g_work / b_t) ** 2)
                    r_bar = torch.sqrt(torch.clamp(r_sq, min=0.0))
                else:
                    m_bar = beta1 * m_prev + (1.0 - beta1) * (g_work / a_t)
                    r_sq = beta2 * (r_prev ** 2) + (1.0 - beta2) * ((g_work / b_t) ** 2)
                    r_bar = torch.sqrt(torch.clamp(r_sq, min=0.0))

                m_bar = quantize_dequantize(m_bar, precision)
                r_bar = quantize_dequantize(r_bar, precision, positive_floor=True).clamp(min=0.0)

                st["m_bar"] = m_bar
                st["r_bar"] = r_bar
                st["a"] = a_t
                st["b"] = b_t

                m_true = (m_bar * a_t) / (1.0 - beta1**t)
                r_true = (r_bar * b_t) / math.sqrt(1.0 - beta2**t)
                denom = r_true + (eps if transport else eps * b_t)
                upd = m_true / denom
                p.add_(upd.to(p.dtype), alpha=-lr)

        return loss


class GaugeMuon(Optimizer):
    """Muon optimizer with exact gauge-transported low-precision momentum states.

    For 2D parameters: uses momentum + Newton-Schulz polar orthogonalization.
    When block_mode='matrix' (one scalar a_t per matrix), Polar(m_bar_t) == Polar(m_t)
    without multiplying back by a_t. When block_mode='row', per-row transported
    m_bar_t is rescaled by a_t before Newton-Schulz.
    1D/scalar parameters fall back to bundled GaugeAdamW updates.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
        precision: PrecisionMode = "fp8",
        transport: bool = True,
        block_mode: Literal["matrix", "row"] = "matrix",
        adamw_lr: float = 1e-3,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
        scale_dtype: torch.dtype = torch.float32,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            precision=precision,
            transport=transport,
            block_mode=block_mode,
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
            scale_dtype=scale_dtype,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None, custom_scales: dict[int, torch.Tensor] | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            precision: PrecisionMode = group["precision"]
            transport: bool = group["transport"]
            block_mode = group["block_mode"]
            adamw_lr = group["adamw_lr"]
            beta1, beta2 = group["adamw_betas"]
            eps = group["adamw_eps"]
            scale_dtype: torch.dtype = group["scale_dtype"]
            qmax = _quant_max(precision)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]

                if p.ndim == 2 and group.get("use_muon", True):
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    use_row = block_mode == "row"
                    scale_shape = (p.shape[0], 1) if use_row else (1, 1)
                    if len(st) == 0:
                        st["m_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                        st["a"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)

                    a_prev = st["a"]
                    m_prev = st["m_bar"]
                    g_work = g.to(scale_dtype)

                    if custom_scales is not None and id(p) in custom_scales:
                        a_t = custom_scales[id(p)].to(device=p.device, dtype=scale_dtype).reshape(scale_shape)
                    elif precision == "fp32":
                        a_t = a_prev
                    else:
                        cand = torch.maximum(beta * torch.abs(m_prev * a_prev), (1.0 - beta) * torch.abs(g_work))
                        abs_max = cand.amax(dim=1, keepdim=True) if use_row else cand.amax().reshape(1, 1)
                        a_t = _next_pow2_scale(abs_max, a_prev, qmax)

                    if transport:
                        ratio = a_prev / a_t
                        m_bar = beta * ratio * m_prev + (1.0 - beta) * (g_work / a_t)
                    else:
                        m_bar = beta * m_prev + (1.0 - beta) * (g_work / a_t)

                    m_bar = quantize_dequantize(m_bar, precision)
                    st["m_bar"] = m_bar
                    st["a"] = a_t

                    if use_row:
                        m_true = m_bar * a_t
                        orth_in = (1.0 - beta) * g_work + beta * m_true if nesterov else m_true
                    else:
                        # Scalar gauge a_t > 0 leaves Polar(orth_in) invariant
                        orth_in = (1.0 - beta) * (g_work / a_t) + beta * m_bar if nesterov else m_bar

                    upd = newton_schulz_5(orth_in, steps=ns_steps)
                    scale_aspect = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                    p.add_(upd.to(p.dtype), alpha=-lr * scale_aspect)
                else:
                    # 1D / embedding fallback via GaugeAdamW rule
                    if wd != 0.0:
                        p.mul_(1.0 - adamw_lr * wd)
                    scale_shape = (1,) * p.ndim
                    if len(st) == 0:
                        st["step"] = 0
                        st["m_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                        st["r_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                        st["a"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)
                        st["b"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)
                    st["step"] += 1
                    t = st["step"]
                    a_prev, b_prev = st["a"], st["b"]
                    m_prev, r_prev = st["m_bar"], st["r_bar"]
                    g_work = g.to(scale_dtype)
                    if precision == "fp32":
                        a_t, b_t = a_prev, b_prev
                    else:
                        g_abs = torch.abs(g_work)
                        m_cand = torch.maximum(beta1 * torch.abs(m_prev * a_prev), (1.0 - beta1) * g_abs)
                        r_cand = torch.sqrt(beta2 * (r_prev * b_prev) ** 2 + (1.0 - beta2) * (g_abs ** 2))
                        a_t = _next_pow2_scale(m_cand.amax().reshape(scale_shape), a_prev, qmax)
                        b_t = _next_pow2_scale(r_cand.amax().reshape(scale_shape), b_prev, qmax)
                    if transport:
                        ra, rb = a_prev / a_t, b_prev / b_t
                        m_bar = beta1 * ra * m_prev + (1.0 - beta1) * (g_work / a_t)
                        r_bar = torch.sqrt(torch.clamp(beta2 * (rb * r_prev) ** 2 + (1.0 - beta2) * ((g_work / b_t) ** 2), min=0.0))
                    else:
                        m_bar = beta1 * m_prev + (1.0 - beta1) * (g_work / a_t)
                        r_bar = torch.sqrt(torch.clamp(beta2 * (r_prev ** 2) + (1.0 - beta2) * ((g_work / b_t) ** 2), min=0.0))
                    m_bar = quantize_dequantize(m_bar, precision)
                    r_bar = quantize_dequantize(r_bar, precision, positive_floor=True).clamp(min=0.0)
                    st["m_bar"], st["r_bar"], st["a"], st["b"] = m_bar, r_bar, a_t, b_t
                    m_true = (m_bar * a_t) / (1.0 - beta1**t)
                    r_true = (r_bar * b_t) / math.sqrt(1.0 - beta2**t)
                    upd = m_true / (r_true + (eps if transport else eps * b_t))
                    p.add_(upd.to(p.dtype), alpha=-adamw_lr)

        return loss


def optimizer_state_bytes(opt: Optimizer, precision: PrecisionMode) -> int:
    """Estimate optimizer state bytes (quantized buffers + FP32 scale tensors)."""
    bpe = state_bytes_per_elem(precision)
    total = 0.0
    for st in opt.state.values():
        if "m_bar" in st:
            total += st["m_bar"].numel() * bpe
        if "r_bar" in st:
            total += st["r_bar"].numel() * bpe
        if "a" in st:
            total += st["a"].numel() * 4.0
        if "b" in st:
            total += st["b"].numel() * 4.0
    return int(total)
