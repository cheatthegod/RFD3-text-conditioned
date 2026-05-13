"""Unit tests for text_conditioning modules (v1 minimal)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# Make rfd3 importable when running from repo root without installing.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_text_projection_zero_init():
    """TextProjection must output zeros for any input at init time."""
    from rfd3.model.text_conditioning import TextProjection

    proj = TextProjection(c_text=768, c_s=384)
    # Several random inputs, different batch sizes
    for b in [1, 3, 17]:
        x = torch.randn(b, 768)
        y = proj(x)
        assert y.shape == (b, 384)
        assert torch.all(y == 0.0), "TextProjection output must be zero at init"


def test_text_projection_trainable():
    """After a manual gradient step, output must become non-zero."""
    from rfd3.model.text_conditioning import TextProjection

    proj = TextProjection(c_text=768, c_s=384)
    x = torch.randn(4, 768)
    target = torch.randn(4, 384)
    opt = torch.optim.SGD(proj.parameters(), lr=1.0)
    opt.zero_grad()
    loss = torch.nn.functional.mse_loss(proj(x), target)
    loss.backward()
    # Gradients should be non-zero since target is non-zero.
    assert proj.proj.weight.grad.abs().sum() > 0
    opt.step()
    y_after = proj(x)
    assert y_after.abs().sum() > 0


def test_text_projection_dims():
    from rfd3.model.text_conditioning import TextProjection

    p = TextProjection(c_text=128, c_s=64)
    x = torch.randn(2, 128)
    y = p(x)
    assert y.shape == (2, 64)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="BiomedBERT test requires CUDA + transformers",
)
def test_biomed_bert_forward_shape():
    """Encoder forward must produce [B, 768] fp32 on CUDA."""
    try:
        from rfd3.model.text_conditioning import FrozenBiomedBERT
    except ImportError as e:
        pytest.skip(f"transformers not installed: {e}")

    enc = FrozenBiomedBERT(max_length=32).cuda()
    texts = [
        "NADP-dependent D-xylose dehydrogenase.",
        "Catalyzes the hydrolysis of ATP to ADP.",
        "Transfers a methyl group from S-adenosyl-L-methionine.",
    ]
    out = enc(texts, device="cuda")
    assert out.shape == (3, 768)
    assert out.dtype == torch.float32
    # Should be frozen: no parameters require grad
    assert not any(p.requires_grad for p in enc.encoder.parameters())


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA + transformers",
)
def test_end_to_end_shape():
    """Encoder + Projection pipeline: text -> [B, c_s]."""
    try:
        from rfd3.model.text_conditioning import FrozenBiomedBERT, TextProjection
    except ImportError as e:
        pytest.skip(f"transformers not installed: {e}")

    enc = FrozenBiomedBERT(max_length=32).cuda()
    proj = TextProjection(c_text=enc.hidden_dim, c_s=384).cuda()
    pool = enc(["ATP hydrolase catalysing ADP formation."], device="cuda")
    bias = proj(pool)
    assert bias.shape == (1, 384)
    # At init, bias must be identically zero regardless of text
    assert torch.all(bias == 0.0)
