import pytest
import torch

from torch_rechub.basic.features import DenseFeature, SequenceFeature, SparseFeature
from torch_rechub.basic.layers import EmbeddingLayer


@pytest.mark.parametrize("pooling", ["mean", "sum"])
def test_flatten_mixed_widths_preserves_order_masks_and_shared_gradients(pooling):
    user = SparseFeature("user", 16, embed_dim=4)
    item = SparseFeature("item", 81, embed_dim=8, padding_idx=0)
    history = SequenceFeature("history", 81, embed_dim=8, shared_with="item", pooling=pooling, padding_idx=0)
    features = [DenseFeature("age"), user, history, item, DenseFeature("stats", 2)]
    layer = EmbeddingLayer(features)
    x = {
        "user": torch.tensor([1,
                              2]),
        "item": torch.tensor([3,
                              4]),
        "history": torch.tensor([[5,
                                  6,
                                  0],
                                 [0,
                                  0,
                                  0]]),
        "age": torch.tensor([23,
                             37]),
        "stats": torch.tensor([[0.5,
                                0.7],
                               [0.1,
                                0.2]]),
    }

    result = layer(x, features, squeeze_dim=True)
    assert result.shape == (2, 4 + 8 + 8 + 1 + 2)
    table = layer.embed_dict["item"].weight
    pooled = getattr(table[5:7], pooling)(dim=0)
    expected_history = torch.stack([pooled, torch.zeros_like(pooled)])
    expected = torch.cat([layer.embed_dict["user"](x["user"]), expected_history, table[x["item"]], x["age"][:, None], x["stats"]], dim=1)
    torch.testing.assert_close(result, expected)
    result.sum().backward()
    torch.testing.assert_close(table.grad[0], torch.zeros_like(table[0]))
    torch.testing.assert_close(table.grad[5], torch.full_like(table[5], 0.5 if pooling == "mean" else 1.0))
    with pytest.raises(ValueError, match="squeeze_dim=True"):
        layer(x, [user, item])


@pytest.mark.parametrize("squeeze_dim", [True, False])
@pytest.mark.parametrize("other", [SparseFeature("item", 8, 4), SequenceFeature("tags", 8, 4), DenseFeature("age")])
def test_concat_sequences_require_separate_lookup(other, squeeze_dim):
    history = SequenceFeature("history", 8, 4, pooling="concat")
    features = [other, history]
    x = {"item": torch.tensor([1]), "age": torch.tensor([25]), "tags": torch.tensor([[1, 2]]), "history": torch.tensor([[2, 3]])}
    with pytest.raises(ValueError, match="pooling='concat'.*separately"):
        EmbeddingLayer(features)(x, features, squeeze_dim=squeeze_dim)


def test_concat_sequences_preserve_feature_and_time_axes():
    features = [SequenceFeature(name, 8, 4, pooling="concat") for name in ("a", "b")]
    layer = EmbeddingLayer(features)
    x = {"a": torch.tensor([[1, 2, 3]]), "b": torch.tensor([[4, 5, 6]])}
    stacked = layer(x, features)
    assert stacked.shape == (1, 2, 3, 4)
    torch.testing.assert_close(stacked[:, 1], layer.embed_dict["b"](x["b"]))
    torch.testing.assert_close(layer(x, features, squeeze_dim=True), stacked.flatten(1))
    with pytest.raises(ValueError, match="sequence length"):
        layer({**x, "b": x["b"][:, :2]}, features)
