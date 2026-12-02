"""Gauge-Transported Low-Precision Optimizer States (GaugeOpt).

Exact scale-transported EMA recurrences for AdamW and Muon so low-bit states
(FP8, INT8, simulated FP4) can dynamically rescale per-block/matrix without
breaking the underlying optimizer recurrence or Adam's epsilon term.

Includes fused Triton CUDA kernels storing true 1-byte `torch.float8_e4m3fn`
states on GPU when Triton + CUDA are available, with an exact pure-PyTorch
fallback for CPU and simulated INT8/FP4 formats.
"""

from __future__ import annotations

import math
from typing import Iterable, Literal

import torch
from torch.optim import Optimizer

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = hasattr(torch, "float8_e4m3fn")
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

PrecisionMode = Literal["fp32", "fp8", "int8", "fp4"]

# FP4 E2M1 positive representable magnitudes (max = 6.0)
_FP4_MAGS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def has_triton_fp8() -> bool:
    return bool(_HAS_TRITON and torch.cuda.is_available())


if _HAS_TRITON:

    @triton.jit
    def _gauge_adamw_fp8_row_kernel(
        p_ptr,
        g_ptr,
        m_ptr,
        r_ptr,
        a_ptr,
        b_ptr,
        stride_row,
        n_cols,
        lr,
        beta1,
        beta2,
        eps,
        wd,
        bc1,
        sqrt_bc2,
        qmax,
        qmin_pos,
        min_scale,
        max_scale,
        transport: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_off = row * stride_row
        a_prev = tl.load(a_ptr + row).to(tl.float32)
        b_prev = tl.load(b_ptr + row).to(tl.float32)

        m_max = 0.0
        r_max = 0.0
        for c0 in range(0, n_cols, BLOCK_C):
            offs = c0 + tl.arange(0, BLOCK_C)
            mask = offs < n_cols
            idx = row_off + offs
            g = tl.where(mask, tl.load(g_ptr + idx, mask=mask).to(tl.float32), 0.0)
            m_prev = tl.where(mask, tl.load(m_ptr + idx, mask=mask).to(tl.float32), 0.0)
            r_prev = tl.where(mask, tl.load(r_ptr + idx, mask=mask).to(tl.float32), 0.0)
            g_abs = tl.abs(g)
            m_cand = tl.maximum(beta1 * tl.abs(m_prev * a_prev), (1.0 - beta1) * g_abs)
            r_cand = tl.sqrt(beta2 * (r_prev * b_prev) * (r_prev * b_prev) + (1.0 - beta2) * (g_abs * g_abs))
            m_max = tl.maximum(m_max, tl.max(tl.where(mask, m_cand, 0.0), axis=0))
            r_max = tl.maximum(r_max, tl.max(tl.where(mask, r_cand, 0.0), axis=0))

        target = qmax * 0.75
        dm = tl.maximum(tl.minimum(tl.where(m_max > 0.0, m_max / target, a_prev), max_scale), min_scale)
        a_cand = tl.maximum(tl.minimum(tl.exp2(tl.ceil(tl.log2(dm))), max_scale), min_scale)
        a_t = tl.where(m_max > 0.0, a_cand, a_prev)

        dr = tl.maximum(tl.minimum(tl.where(r_max > 0.0, r_max / target, b_prev), max_scale), min_scale)
        b_cand = tl.maximum(tl.minimum(tl.exp2(tl.ceil(tl.log2(dr))), max_scale), min_scale)
        b_t = tl.where(r_max > 0.0, b_cand, b_prev)

        ra = a_prev / a_t
        rb = b_prev / b_t
        eps_eff = eps if transport else eps * b_t

        for c0 in range(0, n_cols, BLOCK_C):
            offs = c0 + tl.arange(0, BLOCK_C)
            mask = offs < n_cols
            idx = row_off + offs
            p = tl.where(mask, tl.load(p_ptr + idx, mask=mask).to(tl.float32), 0.0)
            g = tl.where(mask, tl.load(g_ptr + idx, mask=mask).to(tl.float32), 0.0)
            m_prev = tl.where(mask, tl.load(m_ptr + idx, mask=mask).to(tl.float32), 0.0)
            r_prev = tl.where(mask, tl.load(r_ptr + idx, mask=mask).to(tl.float32), 0.0)

            if wd != 0.0:
                p = p * (1.0 - lr * wd)

            if transport:
                m_bar = beta1 * ra * m_prev + (1.0 - beta1) * (g / a_t)
                r_sq = beta2 * (rb * r_prev) * (rb * r_prev) + (1.0 - beta2) * ((g / b_t) * (g / b_t))
            else:
                m_bar = beta1 * m_prev + (1.0 - beta1) * (g / a_t)
                r_sq = beta2 * (r_prev * r_prev) + (1.0 - beta2) * ((g / b_t) * (g / b_t))
            r_bar = tl.sqrt(tl.maximum(r_sq, 0.0))

            m_clamped = tl.maximum(tl.minimum(m_bar, qmax), -qmax)
            r_clamped = tl.maximum(tl.minimum(r_bar, qmax), 0.0)
            r_pos = tl.where(r_bar > 0.0, tl.maximum(r_clamped, qmin_pos), 0.0)
            m_q = m_clamped.to(m_ptr.dtype.element_ty)
            r_q = r_pos.to(r_ptr.dtype.element_ty)

            m_true = (m_clamped * a_t) / bc1
            r_true = (r_pos * b_t) / sqrt_bc2
            p_new = p - lr * (m_true / (r_true + eps_eff))

            tl.store(p_ptr + idx, p_new.to(p_ptr.dtype.element_ty), mask=mask)
            tl.store(m_ptr + idx, m_q, mask=mask)
            tl.store(r_ptr + idx, r_q, mask=mask)

        tl.store(a_ptr + row, a_t)
        tl.store(b_ptr + row, b_t)

    @triton.jit
    def _gauge_muon_fp8_row_kernel(
        g_ptr,
        m_ptr,
        a_ptr,
        orth_ptr,
        stride_row,
        n_cols,
        beta,
        qmax,
        min_scale,
        max_scale,
        nesterov: tl.constexpr,
        transport: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_off = row * stride_row
        a_prev = tl.load(a_ptr + row).to(tl.float32)

        m_max = 0.0
        for c0 in range(0, n_cols, BLOCK_C):
            offs = c0 + tl.arange(0, BLOCK_C)
            mask = offs < n_cols
            idx = row_off + offs
            g = tl.where(mask, tl.load(g_ptr + idx, mask=mask).to(tl.float32), 0.0)
            m_prev = tl.where(mask, tl.load(m_ptr + idx, mask=mask).to(tl.float32), 0.0)
            m_cand = tl.maximum(beta * tl.abs(m_prev * a_prev), (1.0 - beta) * tl.abs(g))
            m_max = tl.maximum(m_max, tl.max(tl.where(mask, m_cand, 0.0), axis=0))

        target = qmax * 0.75
        dm = tl.maximum(tl.minimum(tl.where(m_max > 0.0, m_max / target, a_prev), max_scale), min_scale)
        a_cand = tl.maximum(tl.minimum(tl.exp2(tl.ceil(tl.log2(dm))), max_scale), min_scale)
        a_t = tl.where(m_max > 0.0, a_cand, a_prev)
        ra = a_prev / a_t

        for c0 in range(0, n_cols, BLOCK_C):
            offs = c0 + tl.arange(0, BLOCK_C)
            mask = offs < n_cols
            idx = row_off + offs
            g = tl.where(mask, tl.load(g_ptr + idx, mask=mask).to(tl.float32), 0.0)
            m_prev = tl.where(mask, tl.load(m_ptr + idx, mask=mask).to(tl.float32), 0.0)
            if transport:
                m_bar = beta * ra * m_prev + (1.0 - beta) * (g / a_t)
            else:
                m_bar = beta * m_prev + (1.0 - beta) * (g / a_t)
            m_clamped = tl.maximum(tl.minimum(m_bar, qmax), -qmax)
            m_q = m_clamped.to(m_ptr.dtype.element_ty)
            orth_in = (1.0 - beta) * g + beta * (m_clamped * a_t) if nesterov else (m_clamped * a_t)
            tl.store(m_ptr + idx, m_q, mask=mask)
            tl.store(orth_ptr + idx, orth_in.to(orth_ptr.dtype.element_ty), mask=mask)

        tl.store(a_ptr + row, a_t)


def _quant_max(precision: PrecisionMode) -> float:
    if precision == "fp8":
        return 448.0
    if precision == "int8":
        return 127.0
    if precision == "fp4":
        return 6.0
    return 1.0


def _quant_min_pos(precision: PrecisionMode) -> float:
    if precision == "fp8":
        return 2.0**-9
    if precision == "int8":
        return 1.0
    if precision == "fp4":
        return 0.5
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
        ax = x.abs().clamp(max=6.0)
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


def newton_schulz_5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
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

    Stores m_bar_t = m_t / a_t and r_bar_t = sqrt(v_t) / b_t per row (or tensor).
    When CUDA + Triton + precision='fp8' + use_triton=True, stores m_bar and r_bar
    natively as 1-byte `torch.float8_e4m3fn` tensors and runs a fused Triton kernel.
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
        use_triton: bool = True,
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
            use_triton=use_triton,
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
            use_triton: bool = group["use_triton"]
            qmax = _quant_max(precision)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                use_row = per_row and p.ndim >= 2
                scale_shape = (p.shape[0],) + (1,) * (p.ndim - 1) if use_row else (1,) * p.ndim

                n_rows = p.shape[0] if use_row else 1
                n_cols = p.numel() // n_rows
                can_triton = (
                    use_triton
                    and _HAS_TRITON
                    and p.is_cuda
                    and precision == "fp8"
                    and custom_scales is None
                    and scale_dtype == torch.float32
                    and p.is_contiguous()
                    and g.is_contiguous()
                )

                if can_triton:
                    if len(st) == 0:
                        st["step"] = 0
                        st["m_bar"] = torch.zeros_like(p, dtype=torch.float8_e4m3fn)
                        st["r_bar"] = torch.zeros_like(p, dtype=torch.float8_e4m3fn)
                        st["a"] = torch.ones(scale_shape, device=p.device, dtype=torch.float32)
                        st["b"] = torch.ones(scale_shape, device=p.device, dtype=torch.float32)
                    st["step"] += 1
                    t = st["step"]
                    bc1 = 1.0 - beta1**t
                    sqrt_bc2 = math.sqrt(1.0 - beta2**t)
                    block_c = min(256, triton.next_power_of_2(max(n_cols, 16)))
                    _gauge_adamw_fp8_row_kernel[(n_rows,)](
                        p.view(-1),
                        g.view(-1),
                        st["m_bar"].view(-1),
                        st["r_bar"].view(-1),
                        st["a"].view(-1),
                        st["b"].view(-1),
                        n_cols,
                        n_cols,
                        lr,
                        beta1,
                        beta2,
                        eps,
                        wd,
                        bc1,
                        sqrt_bc2,
                        448.0,
                        2.0**-9,
                        2.0**-40,
                        2.0**40,
                        transport=transport,
                        BLOCK_C=block_c,
                    )
                    continue

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                if len(st) == 0:
                    st["step"] = 0
                    st["m_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                    st["r_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                    st["a"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)
                    st["b"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)

                st["step"] += 1
                t = st["step"]
                a_prev, b_prev = st["a"], st["b"]
                m_prev, r_prev = st["m_bar"].to(scale_dtype), st["r_bar"].to(scale_dtype)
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
                    r_cand = torch.sqrt(beta2 * (r_prev * b_prev) ** 2 + (1.0 - beta2) * (g_abs ** 2))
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

    Uses fused Triton FP8 CUDA kernels storing native 1-byte `torch.float8_e4m3fn`
    states on GPU when available (`precision='fp8'`, `use_triton=True`).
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
        use_triton: bool = True,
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
            use_triton=use_triton,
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
            use_triton: bool = group["use_triton"]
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

                    n_rows, n_cols = p.shape
                    can_triton = (
                        use_triton
                        and _HAS_TRITON
                        and p.is_cuda
                        and precision == "fp8"
                        and use_row
                        and custom_scales is None
                        and scale_dtype == torch.float32
                        and p.is_contiguous()
                        and g.is_contiguous()
                    )

                    if can_triton:
                        if len(st) == 0:
                            st["m_bar"] = torch.zeros_like(p, dtype=torch.float8_e4m3fn)
                            st["a"] = torch.ones(scale_shape, device=p.device, dtype=torch.float32)
                        orth_in = torch.empty_like(p, dtype=torch.bfloat16)
                        block_c = min(256, triton.next_power_of_2(max(n_cols, 16)))
                        _gauge_muon_fp8_row_kernel[(n_rows,)](
                            g.view(-1),
                            st["m_bar"].view(-1),
                            st["a"].view(-1),
                            orth_in.view(-1),
                            n_cols,
                            n_cols,
                            beta,
                            448.0,
                            2.0**-40,
                            2.0**40,
                            nesterov=nesterov,
                            transport=transport,
                            BLOCK_C=block_c,
                        )
                        upd = newton_schulz_5(orth_in, steps=ns_steps)
                        scale_aspect = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                        p.add_(upd.to(p.dtype), alpha=-lr * scale_aspect)
                        continue

                    if len(st) == 0:
                        st["m_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                        st["a"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)

                    a_prev = st["a"]
                    m_prev = st["m_bar"].to(scale_dtype)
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
                        orth_in = (1.0 - beta) * (g_work / a_t) + beta * m_bar if nesterov else m_bar

                    upd = newton_schulz_5(orth_in, steps=ns_steps)
                    scale_aspect = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                    p.add_(upd.to(p.dtype), alpha=-lr * scale_aspect)
                else:
                    use_row = p.ndim >= 2
                    scale_shape = (p.shape[0],) + (1,) * (p.ndim - 1) if use_row else (1,) * p.ndim
                    n_rows = p.shape[0] if use_row else 1
                    n_cols = p.numel() // n_rows
                    can_triton = (
                        use_triton
                        and _HAS_TRITON
                        and p.is_cuda
                        and precision == "fp8"
                        and custom_scales is None
                        and scale_dtype == torch.float32
                        and p.is_contiguous()
                        and g.is_contiguous()
                    )
                    if can_triton:
                        if len(st) == 0:
                            st["step"] = 0
                            st["m_bar"] = torch.zeros_like(p, dtype=torch.float8_e4m3fn)
                            st["r_bar"] = torch.zeros_like(p, dtype=torch.float8_e4m3fn)
                            st["a"] = torch.ones(scale_shape, device=p.device, dtype=torch.float32)
                            st["b"] = torch.ones(scale_shape, device=p.device, dtype=torch.float32)
                        st["step"] += 1
                        t = st["step"]
                        block_c = min(256, triton.next_power_of_2(max(n_cols, 16)))
                        _gauge_adamw_fp8_row_kernel[(n_rows,)](
                            p.view(-1),
                            g.view(-1),
                            st["m_bar"].view(-1),
                            st["r_bar"].view(-1),
                            st["a"].view(-1),
                            st["b"].view(-1),
                            n_cols,
                            n_cols,
                            adamw_lr,
                            beta1,
                            beta2,
                            eps,
                            wd,
                            1.0 - beta1**t,
                            math.sqrt(1.0 - beta2**t),
                            448.0,
                            2.0**-9,
                            2.0**-40,
                            2.0**40,
                            transport=transport,
                            BLOCK_C=block_c,
                        )
                        continue

                    if wd != 0.0:
                        p.mul_(1.0 - adamw_lr * wd)
                    if len(st) == 0:
                        st["step"] = 0
                        st["m_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                        st["r_bar"] = torch.zeros_like(p, dtype=scale_dtype)
                        st["a"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)
                        st["b"] = torch.ones(scale_shape, device=p.device, dtype=scale_dtype)
                    st["step"] += 1
                    t = st["step"]
                    a_prev, b_prev = st["a"], st["b"]
                    m_prev, r_prev = st["m_bar"].to(scale_dtype), st["r_bar"].to(scale_dtype)
                    g_work = g.to(scale_dtype)
                    if precision == "fp32":
                        a_t, b_t = a_prev, b_prev
                    else:
                        g_abs = torch.abs(g_work)
                        m_cand = torch.maximum(beta1 * torch.abs(m_prev * a_prev), (1.0 - beta1) * g_abs)
                        r_cand = torch.sqrt(beta2 * (r_prev * b_prev) ** 2 + (1.0 - beta2) * (g_abs ** 2))
                        if use_row:
                            m_max = m_cand.amax(dim=tuple(range(1, p.ndim)), keepdim=True)
                            r_max = r_cand.amax(dim=tuple(range(1, p.ndim)), keepdim=True)
                        else:
                            m_max = m_cand.amax().reshape(scale_shape)
                            r_max = r_cand.amax().reshape(scale_shape)
                        a_t = _next_pow2_scale(m_max, a_prev, qmax)
                        b_t = _next_pow2_scale(r_max, b_prev, qmax)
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
    """Estimate/measure optimizer state bytes (uses actual tensor element_size if quantized natively)."""
    bpe = state_bytes_per_elem(precision)
    total = 0.0
    for st in opt.state.values():
        if "m_bar" in st:
            t = st["m_bar"]
            total += t.numel() * (t.element_size() if t.element_size() == 1 else bpe)
        if "r_bar" in st:
            t = st["r_bar"]
            total += t.numel() * (t.element_size() if t.element_size() == 1 else bpe)
        if "a" in st:
            total += st["a"].numel() * st["a"].element_size()
        if "b" in st:
            total += st["b"].numel() * st["b"].element_size()
    return int(total)
