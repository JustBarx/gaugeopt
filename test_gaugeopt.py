"""Exact mathematical & invariant unit tests for GaugeOpt."""

import unittest

import torch

from gaugeopt import GaugeAdamW, GaugeMuon, newton_schulz_5


class TestGaugeOpt(unittest.TestCase):
    def test_fp64_adam_gauge_invariance_1000_steps(self):
        torch.manual_seed(0)
        p_ref = torch.nn.Parameter(torch.randn(16, 12, dtype=torch.float64))
        p_gauge = torch.nn.Parameter(p_ref.detach().clone())

        opt_ref = GaugeAdamW([p_ref], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, precision="fp32", transport=True, scale_dtype=torch.float64)
        opt_gauge = GaugeAdamW([p_gauge], lr=1e-2, betas=(0.9, 0.999), eps=1e-8, precision="fp32", transport=True, per_row=True, scale_dtype=torch.float64)

        max_rel_err = 0.0
        for step in range(1000):
            g = torch.randn(16, 12, dtype=torch.float64) * (10.0 ** ((step % 5) - 2))
            if step == 200:
                g.zero_()
            elif step == 400:
                g = g * 1e5
            elif step == 600:
                g = g * 1e-7

            p_ref.grad = g.clone()
            p_gauge.grad = g.clone()
            # Random positive power-of-2 scale jumps spanning 2^-20..2^20 (~1e-6..1e6)
            exps = torch.randint(-20, 21, (16, 1))
            scales = torch.pow(torch.tensor(2.0, dtype=torch.float64), exps.to(torch.float64))

            opt_ref.step()
            opt_gauge.step(custom_scales={id(p_gauge): scales})

            diff = (p_ref - p_gauge).abs().max().item()
            denom = max(p_ref.abs().max().item(), 1.0)
            max_rel_err = max(max_rel_err, diff / denom)

        self.assertLess(max_rel_err, 1e-12)

    def test_fp64_muon_gauge_invariance_1000_steps(self):
        torch.manual_seed(1)
        for block_mode in ("matrix", "row"):
            p_ref = torch.nn.Parameter(torch.randn(12, 8, dtype=torch.float64))
            p_gauge = torch.nn.Parameter(p_ref.detach().clone())

            opt_ref = GaugeMuon([p_ref], lr=1e-2, momentum=0.95, precision="fp32", transport=True, block_mode=block_mode, scale_dtype=torch.float64)
            opt_gauge = GaugeMuon([p_gauge], lr=1e-2, momentum=0.95, precision="fp32", transport=True, block_mode=block_mode, scale_dtype=torch.float64)

            max_rel_err = 0.0
            for step in range(1000):
                g = torch.randn(12, 8, dtype=torch.float64)
                if step == 150:
                    g.zero_()
                elif step == 350:
                    g = g * 1e5
                elif step == 550:
                    g = g * 1e-7

                p_ref.grad = g.clone()
                p_gauge.grad = g.clone()
                shape = (12, 1) if block_mode == "row" else (1, 1)
                exps = torch.randint(-20, 21, shape)
                scales = torch.pow(torch.tensor(2.0, dtype=torch.float64), exps.to(torch.float64))

                opt_ref.step()
                opt_gauge.step(custom_scales={id(p_gauge): scales})

                diff = (p_ref - p_gauge).abs().max().item()
                denom = max(p_ref.abs().max().item(), 1.0)
                max_rel_err = max(max_rel_err, diff / denom)

            self.assertLess(max_rel_err, 1e-12)

    def test_zero_grad_and_tiny_v_safety(self):
        p = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
        opt = GaugeAdamW([p], precision="fp8", transport=True)
        for _ in range(5):
            p.grad = torch.zeros_like(p)
            opt.step()
        self.assertTrue(torch.isfinite(p).all())
        p.grad = torch.full_like(p, 1e-7)
        opt.step()
        self.assertTrue(torch.isfinite(p).all())

    def test_naive_untransported_breaks_invariance(self):
        p_ref = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float64))
        p_naive = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float64))
        opt_ref = GaugeAdamW([p_ref], lr=1e-2, eps=1e-2, precision="fp32", transport=True, scale_dtype=torch.float64)
        opt_naive = GaugeAdamW([p_naive], lr=1e-2, eps=1e-2, precision="fp32", transport=False, scale_dtype=torch.float64)
        g = torch.ones(4, 4, dtype=torch.float64)
        for s in (1.0, 1024.0):
            p_ref.grad = g.clone()
            p_naive.grad = g.clone()
            opt_ref.step()
            opt_naive.step(custom_scales={id(p_naive): torch.full((4, 1), s, dtype=torch.float64)})
        self.assertGreater((p_ref - p_naive).abs().max().item(), 1e-4)


if __name__ == "__main__":
    unittest.main()
