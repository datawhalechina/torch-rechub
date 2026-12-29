import pandas as pd
import pytest

from torch_rechub.utils.match import generate_seq_feature_match


@pytest.mark.parametrize("mode, in_batch_neg, target", [(0, False, "label"), (1, False, "neg_items"), (2, False, "neg_items"), (2, True, "label")])
def test_two_interactions_produce_only_a_test_row(mode, in_batch_neg, target):
    data = pd.DataFrame({"user": [1, 1], "item": [20, 10], "time": [2, 1], "category": [4, 3]})
    train, test = generate_seq_feature_match(data, "user", "item", "time", item_attribute_cols=["category"], mode=mode, neg_ratio=2, in_batch_neg=in_batch_neg)

    assert train.empty
    assert list(train.columns) == list(test.columns) == ["user", "item", "hist_item", "histlen_item", "hist_category", target]
    assert test.values.tolist() == [[1, 20, [10], 1, [3], 1]]


def test_filtering_all_users_preserves_columns():
    data = pd.DataFrame({"user": [1, 1, 1], "item": [10, 20, 30], "time": [1, 2, 3]})
    train, test = generate_seq_feature_match(data, "user", "item", "time", min_item=4)

    assert train.empty and test.empty
    assert list(train.columns) == list(test.columns) == ["user", "item", "hist_item", "histlen_item", "label"]


def test_empty_input_skips_popularity_sampling():
    data = pd.DataFrame(columns=["user", "item", "time"])
    train, test = generate_seq_feature_match(data, "user", "item", "time", sample_method=1, mode=1)

    assert train.empty and test.empty
    assert list(train.columns) == list(test.columns) == ["user", "item", "hist_item", "histlen_item", "neg_items"]
