"""Unit tests for v2.0 GatedCrossAttention.

Validates the zero-initialisation contract that lets us load a v1.3 checkpoint
into a v2.0 model without changing its first-step behaviour.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rfd3.model.text_conditioning.cross_attn import (
    GatedCrossAttention,
    build_cross_attn_blocks,
)


def test_zero_init_output_is_identity():
    """At init: gate=0, o_proj zero -> module output equals input residual."""
    torch.manual_seed(0)
    mod = GatedCrossAttention(c_s=64, c_text_hidden=64, n_heads=4)
    q = torch.randn(2, 16, 64)
    kv = torch.randn(2, 8, 64)
    out = mod(q, kv)
    assert torch.allclose(out, q, atol=1e-6), (out - q).abs().max().item()


def test_shape_matches_q_residual():
    mod = GatedCrossAttention(c_s=128, c_text_hidden=64, n_heads=8)
    q = torch.randn(3, 20, 128)
    kv = torch.randn(3, 12, 64)
    out = mod(q, kv)
    assert out.shape == q.shape


def test_text_mask_blocks_invalid_positions():
    """When text_mask True only on first 3 of 8 positions, attention can only weight those.
    We approximate by taking the gradient of the output w.r.t. masked positions
    and asserting it is zero (no information flow)."""
    torch.manual_seed(1)
    mod = GatedCrossAttention(c_s=32, c_text_hidden=32, n_heads=4)
    # Lift gate so the output actually depends on kv.
    with torch.no_grad():
        mod.gate.fill_(1.0)
        nn.init.normal_(mod.o_proj.weight, std=0.02)
    q = torch.randn(1, 4, 32)
    kv = torch.randn(1, 8, 32, requires_grad=True)
    text_mask = torch.tensor([[True, True, True, False, False, False, False, False]])
    out = mod(q, kv, text_mask=text_mask)
    # Aggregate output and backward.
    loss = out.sum()
    loss.backward()
    grad = kv.grad
    # Masked positions should have zero gradient.
    assert torch.allclose(grad[0, 3:], torch.zeros_like(grad[0, 3:]), atol=1e-6), (
        f"masked gradient nonzero: max={grad[0, 3:].abs().max().item()}"
    )
    # Unmasked positions should have nonzero gradient.
    assert grad[0, :3].abs().max().item() > 1e-6


def test_gate_is_trainable_and_o_proj_grad_flows():
    """After one optimiser step, gate moves, o_proj weights move, and residual changes."""
    torch.manual_seed(2)
    mod = GatedCrossAttention(c_s=32, c_text_hidden=32, n_heads=4)
    opt = torch.optim.SGD(mod.parameters(), lr=0.1)
    q = torch.randn(2, 4, 32, requires_grad=False)
    kv = torch.randn(2, 6, 32)
    out0 = mod(q, kv)
    opt.zero_grad()
    out = mod(q, kv)
    loss = ((out - q - 1.0) ** 2).mean()
    loss.backward()
    assert mod.gate.grad is not None
    assert mod.o_proj.weight.grad is not None
    opt.step()
    out1 = mod(q, kv)
    assert not torch.allclose(out0, out1)


def test_build_cross_attn_blocks_layout():
    """For n_blocks=12, every_k=4 -> cross-attn at positions 3, 7, 11 (0-indexed)."""
    mods = build_cross_attn_blocks(n_blocks=12, every_k=4, c_s=32, c_text_hidden=32, n_heads=4)
    assert len(mods) == 12
    for i, m in enumerate(mods):
        is_real = (i + 1) % 4 == 0
        if is_real:
            assert isinstance(m, GatedCrossAttention), f"i={i}"
        else:
            assert isinstance(m, nn.Identity), f"i={i}"


def test_build_cross_attn_blocks_n_real():
    mods = build_cross_attn_blocks(n_blocks=18, every_k=6, c_s=32, c_text_hidden=32, n_heads=4)
    assert sum(isinstance(m, GatedCrossAttention) for m in mods) == 3  # 6, 12, 18


def test_dtype_consistency():
    """SDPA path must work for fp32 and bf16 (autocast common in training)."""
    if not torch.cuda.is_available():
        return
    mod = GatedCrossAttention(c_s=64, c_text_hidden=64, n_heads=4).cuda()
    q = torch.randn(2, 16, 64, device="cuda")
    kv = torch.randn(2, 8, 64, device="cuda")
    out_fp32 = mod(q, kv)
    assert out_fp32.dtype == torch.float32
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out_bf = mod(q.to(torch.bfloat16), kv.to(torch.bfloat16))
    assert out_bf.dtype in (torch.bfloat16, torch.float32)


def test_empty_mask_falls_back_to_zero_output_at_init():
    """If a row has no valid text tokens (CFG unconditional), zero-init keeps output == q."""
    mod = GatedCrossAttention(c_s=32, c_text_hidden=32, n_heads=4)
    q = torch.randn(2, 4, 32)
    kv = torch.zeros(2, 6, 32)  # zeroed by strip_f for CFG uncond
    text_mask = torch.zeros(2, 6, dtype=torch.bool)  # all-False
    out = mod(q, kv, text_mask=text_mask)
    # Even with the mask fallback, gate=0 + o_proj=0 -> out == q.
    assert torch.allclose(out, q, atol=1e-6)
