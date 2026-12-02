"""Reproducible synthetic + NanoGPT-124M benchmark for GaugeOpt."""

from __future__ import annotations

import math
import os
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

from gaugeopt import GaugeAdamW, GaugeMuon, optimizer_state_bytes


def run_synthetic_stress() -> None:
    print("## 1. Synthetic Wide-Dynamic-Range Stress Test (200 steps, 1e-5 -> 1e4 -> 1e-6)")
    print()
    print("| Optimizer | Precision | Transport | Cosine vs FP32 | Rel L2 Err vs FP32 |")
    print("|---|---|---|---:|---:|")

    configs = [
        ("GaugeAdamW", "fp8", True),
        ("GaugeAdamW", "fp8", False),
        ("GaugeAdamW", "int8", True),
        ("GaugeAdamW", "int8", False),
        ("GaugeAdamW", "fp4", True),
        ("GaugeAdamW", "fp4", False),
        ("GaugeMuon", "fp8", True),
        ("GaugeMuon", "fp8", False),
    ]

    for cls_name, prec, transport in configs:
        torch.manual_seed(7)
        p_ref = nn.Parameter(torch.randn(64, 64))
        p_test = nn.Parameter(p_ref.detach().clone())

        if cls_name == "GaugeAdamW":
            opt_ref = GaugeAdamW([p_ref], lr=1e-3, eps=1e-6, precision="fp32", transport=True)
            opt_test = GaugeAdamW([p_test], lr=1e-3, eps=1e-6, precision=prec, transport=transport)
        else:
            opt_ref = GaugeMuon([p_ref], lr=1e-2, precision="fp32", transport=True)
            opt_test = GaugeMuon([p_test], lr=1e-2, precision=prec, transport=transport)

        cos_list, err_list = [], []
        for step in range(200):
            if step < 60:
                mag = 1e-5
            elif step < 120:
                mag = 1e4
            else:
                mag = 1e-6
            g = torch.randn(64, 64) * mag
            p_ref.grad = g.clone()
            p_test.grad = g.clone()

            r0 = p_ref.detach().clone()
            t0 = p_test.detach().clone()
            opt_ref.step()
            opt_test.step()
            du_ref = r0 - p_ref.detach()
            du_test = t0 - p_test.detach()

            cos = float((du_ref * du_test).sum() / (du_ref.norm() * du_test.norm() + 1e-12))
            rel = float((du_ref - du_test).norm() / (du_ref.norm() + 1e-12))
            cos_list.append(cos)
            err_list.append(rel)

        print(f"| {cls_name} | {prec.upper()} | {transport} | {sum(cos_list)/len(cos_list):.4f} | {sum(err_list)/len(err_list):.4f} |")
    print()


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.c_attn(x).view(B, T, 3, self.n_head, C // self.n_head)
        q, k, v = qkv.unbind(dim=2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.ln_1 = nn.RMSNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln_2 = nn.RMSNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=False),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class NanoGPT124M(nn.Module):
    def __init__(self, vocab_size: int = 50304, n_layer: int = 12, n_head: int = 12, n_embd: int = 768, block_size: int = 256):
        super().__init__()
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for b in self.blocks:
            x = b(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def load_token_stream() -> tuple[torch.Tensor, torch.Tensor]:
    cache = "/tmp/tinyshakespeare_gpt2.pt"
    if os.path.exists(cache):
        data = torch.load(cache, weights_only=True)
        n = int(0.9 * len(data))
        return data[:n], data[n:]

    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    txt_path = "/tmp/tinyshakespeare.txt"
    if not os.path.exists(txt_path):
        urllib.request.urlretrieve(url, txt_path)
    with open(txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        ids = enc.encode_ordinary(text)
    except Exception:
        # Fallback byte-level tokens if tiktoken not installed
        ids = list(text.encode("utf-8"))
    data = torch.tensor(ids, dtype=torch.long)
    torch.save(data, cache)
    n = int(0.9 * len(data))
    return data[:n], data[n:]


def get_batch(stream: torch.Tensor, batch_size: int, seq_len: int, device: str, step_seed: int):
    g = torch.Generator().manual_seed(step_seed)
    ix = torch.randint(len(stream) - seq_len - 1, (batch_size,), generator=g)
    x = torch.stack([stream[i : i + seq_len] for i in ix]).to(device)
    y = torch.stack([stream[i + 1 : i + 1 + seq_len] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def eval_val_loss(model: nn.Module, val_stream: torch.Tensor, batch_size: int, seq_len: int, device: str) -> float:
    model.eval()
    losses = []
    for k in range(8):
        x, y = get_batch(val_stream, batch_size, seq_len, device, 9000 + k)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def run_nanogpt_benchmark() -> None:
    if not torch.cuda.is_available():
        print("## 2. NanoGPT-124M Benchmark")
        print("CUDA not available on this host; skipping GPU NanoGPT-124M run.")
        return

    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    train_stream, val_stream = load_token_stream()
    steps = 120
    batch_size = 8
    seq_len = 256

    probe = NanoGPT124M()
    n_params = sum(p.numel() for p in probe.parameters())
    del probe

    runs = [
        ("AdamW (PyTorch fused=True)", "torch_fp32", True, 6e-4),
        ("GaugeAdamW (Triton FP8)", "fp8", True, 6e-4),
        ("GaugeAdamW (Triton FP8, no-transport)", "fp8", False, 6e-4),
        ("GaugeAdamW (PyTorch INT8)", "int8", True, 6e-4),
        ("GaugeAdamW (PyTorch FP4)", "fp4", True, 6e-4),
        ("GaugeMuon (FP32)", "muon_fp32", True, 2e-3),
        ("GaugeMuon (Triton FP8 row)", "muon_fp8", True, 2e-3),
        ("GaugeMuon (Triton FP8 row, no-transport)", "muon_fp8", False, 2e-3),
    ]

    print(f"## 2. NanoGPT-124M Streaming Benchmark ({gpu_name}, {n_params / 1e6:.2f}M params, {steps} steps x {batch_size*seq_len} tok)")
    print()
    print("| Variant | Transport | Real State VRAM (MB) | Step Time (ms) | Val Loss (start -> end) |")
    print("|---|---|---:|---:|---|")

    for label, kind, transport, lr in runs:
        torch.manual_seed(123)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = NanoGPT124M().to(device=device, dtype=torch.bfloat16)
        if kind == "torch_fp32":
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
            prec = "fp32"
        elif kind.startswith("muon_"):
            prec = kind.split("_")[1]
            embed_ids = {id(model.wte.weight), id(model.wpe.weight)}
            muon_p = [p for p in model.parameters() if id(p) not in embed_ids]
            adam_p = [p for p in model.parameters() if id(p) in embed_ids]
            opt = GaugeMuon(
                [{"params": muon_p, "use_muon": True}, {"params": adam_p, "use_muon": False}],
                lr=lr,
                adamw_lr=6e-4,
                weight_decay=0.01,
                precision=prec,
                block_mode="row",
                transport=transport,
            )
        else:
            prec = kind
            opt = GaugeAdamW(model.parameters(), lr=lr, weight_decay=0.01, precision=prec, transport=transport)

        val_start = eval_val_loss(model, val_stream, batch_size, seq_len, device)
        # Warmup 1 step so optimizer state tensors are allocated on CUDA before measuring memory
        xw, yw = get_batch(train_stream, batch_size, seq_len, device, 99)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, lw = model(xw, yw)
        lw.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        mem_before = torch.cuda.memory_allocated()
        opt.step()
        torch.cuda.synchronize()
        real_state_mb = (torch.cuda.memory_allocated() - mem_before) / (1024.0 * 1024.0)
        if real_state_mb <= 0:
            real_state_mb = sum(
                sum(t.numel() * t.element_size() for t in st.values() if isinstance(t, torch.Tensor))
                for st in opt.state.values()
            ) / (1024.0 * 1024.0)

        t0 = time.perf_counter()
        for s in range(steps):
            x, y = get_batch(train_stream, batch_size, seq_len, device, 100 + s)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize()
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / steps
        val_end = eval_val_loss(model, val_stream, batch_size, seq_len, device)
        print(f"| {label} | {transport} | {real_state_mb:.1f} | {ms_per_step:.1f} | {val_start:.3f} -> {val_end:.3f} |")
        del model, opt


def run_bitsandbytes_spiky_benchmark() -> None:
    if not torch.cuda.is_available():
        return
    try:
        import bitsandbytes as bnb
    except Exception:
        print("## 3. Spiky-Gradient NanoGPT-124M vs bitsandbytes (`Adam8bit`)")
        print("bitsandbytes not installed; skipping.")
        return

    device = "cuda"
    train_stream, val_stream = load_token_stream()
    steps = 120
    batch_size = 8
    seq_len = 256
    spike_steps = {20, 50, 80}

    runs = [
        ("AdamW (PyTorch fused=True)", "fp32", 1e-3),
        ("bitsandbytes Adam8bit", "bnb", 1e-3),
        ("GaugeAdamW FP8 (Triton, transport=True)", "gauge_fp8", 1e-3),
        ("GaugeAdamW FP8 (Triton, transport=False)", "naive_fp8", 1e-3),
    ]

    print("## 3. Spiky-Gradient Warmup-Free NanoGPT-124M vs bitsandbytes (120 steps, 50x spikes at steps 20/50/80)")
    print()
    print("| Variant | Real State VRAM (MB) | Step Time (ms) | Val Loss (start -> end) |")
    print("|---|---:|---:|---|")

    for label, kind, lr in runs:
        torch.manual_seed(123)
        torch.cuda.empty_cache()
        model = NanoGPT124M().to(device=device, dtype=torch.bfloat16)
        if kind == "fp32":
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
        elif kind == "bnb":
            opt = bnb.optim.Adam8bit(model.parameters(), lr=lr, weight_decay=0.01)
        elif kind == "gauge_fp8":
            opt = GaugeAdamW(model.parameters(), lr=lr, weight_decay=0.01, precision="fp8", transport=True)
        else:
            opt = GaugeAdamW(model.parameters(), lr=lr, weight_decay=0.01, precision="fp8", transport=False)

        val_start = eval_val_loss(model, val_stream, batch_size, seq_len, device)
        xw, yw = get_batch(train_stream, batch_size, seq_len, device, 99)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, lw = model(xw, yw)
        lw.backward()
        mem_before = torch.cuda.memory_allocated()
        opt.step()
        torch.cuda.synchronize()
        state_mb = (torch.cuda.memory_allocated() - mem_before) / (1024.0 * 1024.0)

        t0 = time.perf_counter()
        for s in range(steps):
            x, y = get_batch(train_stream, batch_size, seq_len, device, 100 + s)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
            if s in spike_steps:
                (loss * 50.0).backward()
            else:
                loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ms_per_step = (time.perf_counter() - t0) * 1000.0 / steps
        val_end = eval_val_loss(model, val_stream, batch_size, seq_len, device)
        print(f"| {label} | {state_mb:.1f} | {ms_per_step:.1f} | {val_start:.3f} -> {val_end:.3f} |")
        del model, opt


if __name__ == "__main__":
    run_synthetic_stress()
    run_nanogpt_benchmark()
    run_bitsandbytes_spiky_benchmark()
