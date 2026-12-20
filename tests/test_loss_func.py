"""Unit tests for HingeLoss, NCELoss, and InBatchNCELoss."""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from torch_rechub.basic.loss_func import HingeLoss, InBatchNCELoss, NCELoss


def test_hinge_loss_with_num_items_and_gradients():
    pos = torch.tensor([0.5, 0.2], requires_grad=True)
    neg = torch.tensor([[0.8, 0.1], [0.1, 0.3]], requires_grad=True)

    loss_fn = HingeLoss(margin=1.0, num_items=100)
    loss = loss_fn(pos, neg)

    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()
    assert pos.grad is not None and torch.isfinite(pos.grad).all()
    assert neg.grad is not None and torch.isfinite(neg.grad).all()


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_nce_loss_matches_cross_entropy_and_handles_ignore_index(reduction):
    torch.manual_seed(0)
    logits = torch.randn(4, 10, requires_grad=True)
    targets = torch.tensor([1, -100, 3, -100])

    nce = NCELoss(temperature=0.5, ignore_index=-100, reduction=reduction)
    out = nce(logits, targets)
    expected = F.cross_entropy(logits / 0.5, targets, ignore_index=-100, reduction=reduction)

    assert out.shape == expected.shape
    assert torch.allclose(out, expected, atol=1e-6)


def test_nce_loss_all_ignored_returns_zero_with_grad():
    logits = torch.randn(4, 10, requires_grad=True)
    targets = torch.zeros(4, dtype=torch.long)

    for reduction in ("mean", "sum"):
        nce = NCELoss(temperature=0.1, ignore_index=0, reduction=reduction)
        loss = nce(logits, targets)
        assert loss.item() == 0.0
        loss.backward()
        assert logits.grad is not None
        assert torch.all(logits.grad == 0)
        logits.grad.zero_()

    nce_none = NCELoss(temperature=0.1, ignore_index=0, reduction="none")
    per_sample = nce_none(logits, targets)
    assert per_sample.shape == (4,)
    assert torch.all(per_sample == 0)


def test_inbatch_nce_loss_ignore_index_and_all_ignored():
    torch.manual_seed(0)
    user_emb = torch.randn(4, 8, requires_grad=True)
    item_emb = torch.randn(10, 8, requires_grad=True)

    # Out-of-range ignore_index (-100)
    targets = torch.tensor([2, -100, 5, -100])
    loss_fn = InBatchNCELoss(temperature=0.2, ignore_index=-100, reduction="mean")
    out = loss_fn(user_emb, item_emb, targets)
    expected = F.cross_entropy((user_emb @ item_emb.t()) / 0.2, targets, ignore_index=-100, reduction="mean")
    assert torch.allclose(out, expected, atol=1e-6)

    # All-ignored batch
    all_pad = torch.zeros(4, dtype=torch.long)
    loss_pad = InBatchNCELoss(temperature=0.2, ignore_index=0, reduction="mean")(user_emb, item_emb, all_pad)
    assert loss_pad.item() == 0.0
    loss_pad.backward()
    assert user_emb.grad is not None and torch.all(user_emb.grad == 0)
