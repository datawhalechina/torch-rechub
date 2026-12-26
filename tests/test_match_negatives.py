import numpy as np
import pandas as pd
import pytest

from torch_rechub.utils.match import generate_seq_feature_match


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("method", [0, 1, 2])
def test_match_negatives_exclude_current_target(mode, method):
    # With two IDs there is only one valid negative per target, even for repeated clicks.
    items = [10, 90] * 6
    data = pd.DataFrame({"user": 1, "item": items, "time": range(len(items))})
    train, test = generate_seq_feature_match(data, "user", "item", "time", mode=mode, sample_method=method, neg_ratio=3)

    assert test["item"].tolist() == [items[-1]]
    assert len(train) == (len(items) - 2) * (4 if mode == 0 else 1)
    for length, group in train.groupby("histlen_item"):
        target = items[length]
        if mode == 0:
            assert group.loc[group.label == 1, "item"].tolist() == [target]
            negatives = group.loc[group.label == 0, "item"].tolist()
        else:
            assert group["item"].tolist() == [target]
            negatives = np.atleast_1d(group["neg_items"].iloc[0]).tolist()
        assert negatives == [items[length - 1]] * (1 if mode == 1 else 3)


def test_match_negatives_preserve_popularity_weights(monkeypatch):
    # Excluding target 30 leaves counts 16 and 1, hence an 8:1 weight ratio.
    data = pd.DataFrame({"user": [1, 1, 1] + list(range(2, 18)), "item": [10, 30, 30] + [20] * 16, "time": range(19)})
    monkeypatch.setattr(np.random, "random", lambda size: np.broadcast_to((np.arange(9) + 0.5) / 9, size))
    train, _ = generate_seq_feature_match(data, "user", "item", "time", mode=2, sample_method=1, neg_ratio=9)
    assert sorted(train["neg_items"].iloc[0]) == [10] + [20] * 8


def test_match_negatives_without_replacement_per_target(monkeypatch):
    data = pd.DataFrame({"user": 1, "item": ["a", "b", "c", "a"], "time": range(4)})
    monkeypatch.setattr(np.random, "random", np.zeros)  # Force repeated first draws.
    train, _ = generate_seq_feature_match(data, "user", "item", "time", mode=2, sample_method=3, neg_ratio=2)
    assert len(train) == 2
    for row in train.itertuples():
        assert set(row.neg_items) == {"a", "b", "c"} - {row.item}
    with pytest.raises(ValueError, match="negative"):
        generate_seq_feature_match(data, "user", "item", "time", mode=2, sample_method=3, neg_ratio=3)


def test_match_negatives_require_an_alternative_only_for_offline_sampling():
    data = pd.DataFrame({"user": 1, "item": [42, 42, 42], "time": range(3)})
    with pytest.raises(ValueError, match="negative"):
        generate_seq_feature_match(data, "user", "item", "time", mode=1)
    train, _ = generate_seq_feature_match(data, "user", "item", "time", mode=1, in_batch_neg=True)
    assert train["label"].tolist() == [1]
