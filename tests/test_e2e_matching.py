import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from torch_rechub.basic.features import SequenceFeature, SparseFeature
from torch_rechub.models import matching as mt
from torch_rechub.trainers import MatchTrainer
from torch_rechub.utils.data import MatchDataGenerator, df_to_dict
from torch_rechub.utils.match import gen_model_input, generate_seq_feature_match

matching_models = [mt.DSSM, mt.FaceBookDSSM, mt.YoutubeDNN]


def create_data_for_mode(n_users, n_items, n_samples, mode, neg_ratio=3):
    """Create data for specific training mode."""
    # Raw data
    data = pd.DataFrame({"user_id": np.random.randint(0, n_users, n_samples), "item_id": np.random.randint(0, n_items, n_samples), "time": np.arange(n_samples)})

    # User and item profiles
    user_profile = pd.DataFrame({"user_id": np.arange(n_users)})
    item_profile = pd.DataFrame({"item_id": np.arange(n_items)})

    # Generate sequence features and train/test splits
    train_data, test_data = generate_seq_feature_match(data, "user_id", "item_id", "time", mode=mode, neg_ratio=neg_ratio)

    # Define features
    user_features = [SparseFeature("user_id", n_users, 16), SequenceFeature("hist_item_id", n_items, 16, pooling="mean", shared_with="item_id")]
    item_features = [SparseFeature("item_id", n_items, 16)]

    # Process data for model input
    train_x = gen_model_input(train_data, user_profile, "user_id", item_profile, "item_id", seq_max_len=10)

    if mode == 0:  # point-wise
        train_y = train_data["label"].values
    elif mode == 1:  # pair-wise
        train_y = np.ones(len(train_data))  # dummy labels
    elif mode == 2:  # list-wise
        train_y = np.zeros(len(train_data))  # all labels are 0 for list-wise

    test_user_x = gen_model_input(test_data, user_profile, "user_id", item_profile, "item_id", seq_max_len=10)

    # DataGenerator for training
    dg = MatchDataGenerator(x=train_x, y=train_y)
    train_dl, val_dl, item_dl = dg.generate_dataloader(test_user_x, df_to_dict(item_profile), batch_size=128, num_workers=0)

    return {"user_features": user_features, "item_features": item_features, "train_dl": train_dl, "val_dl": val_dl, "item_dl": item_dl, "test_user_x": test_user_x, "item_profile": item_profile, "train_data": train_data}


@pytest.fixture(scope="module")
def matching_data():
    """Create a dataset fixture for all matching model tests."""
    np.random.seed(2022)
    n_users, n_items = 8, 32
    n_samples = 96

    # Create data for different modes
    data_dict = {
        0: create_data_for_mode(n_users, n_items, n_samples, mode=0),  # point-wise
        1: create_data_for_mode(n_users, n_items, n_samples, mode=1),  # pair-wise
        2: create_data_for_mode(n_users, n_items, n_samples, mode=2),  # list-wise
    }

    return data_dict


@pytest.mark.parametrize("model_class", matching_models)
def test_matching_e2e(model_class, matching_data, tmp_path):
    """End-to-end test for matching models."""
    model_name = model_class.__name__

    # Determine the training mode based on model type
    if model_name == "FaceBookDSSM":
        mode = 1  # pair-wise
    elif model_name == "YoutubeDNN":
        mode = 2  # list-wise
    else:
        mode = 0  # point-wise (default)

    # Get data for the specific mode
    data = matching_data[mode]
    user_features = data["user_features"]
    item_features = data["item_features"]

    params = {}

    # Handle different model architectures
    if model_name == "DSSM":
        params = {"user_features": user_features, "item_features": item_features, "user_params": {"dims": [32]}, "item_params": {"dims": [32]}}
    elif model_name == "YoutubeDNN":
        # YoutubeDNN needs neg_item_feature for list-wise training
        # Make sure user_tower output dimension matches item embedding dimension
        neg_item_feature = [SequenceFeature('neg_items', vocab_size=item_features[0].vocab_size, embed_dim=16, pooling="concat", shared_with="item_id")]
        params = {"user_features": user_features, "item_features": item_features, "neg_item_feature": neg_item_feature, "user_params": {"dims": [16]}}
    elif model_name == "FaceBookDSSM":
        neg_item_features = [SparseFeature("neg_items", vocab_size=item_features[0].vocab_size, embed_dim=16, shared_with="item_id")]
        params = {"user_features": user_features, "pos_item_features": item_features, "neg_item_features": neg_item_features, "user_params": {"dims": [32]}, "item_params": {"dims": [32]}}
    model = model_class(**params)
    if model_name == "FaceBookDSSM":
        item_weights = model.embedding.embed_dict["item_id"].weight
        before = item_weights.detach().clone()

    trainer = MatchTrainer(model, mode=mode, optimizer_params={"lr": 0.01}, n_epoch=1, device='cpu', model_path=str(tmp_path))

    # Note: val_dl from MatchDataGenerator is for inference, not validation
    # So we only use train_dl for training without validation
    trainer.fit(data["train_dl"], val_dataloader=None)
    if model_name == "FaceBookDSSM":
        # Comparing an item to itself gives constant BPR loss and no update.
        assert not torch.equal(item_weights, before)

    # Test inference
    user_embedding = trainer.inference_embedding(model, "user", data["val_dl"], str(tmp_path))
    item_embedding = trainer.inference_embedding(model, "item", data["item_dl"], str(tmp_path))

    assert user_embedding.shape[0] > 0
    assert item_embedding.shape[0] > 0
    assert user_embedding.shape[1] == item_embedding.shape[1]


def test_facebook_dssm_movielens_shares_item_embeddings(tmp_path, monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples" / "matching"
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(examples))
    script = runpy.run_path(str(examples / "run_ml_facebook_dssm.py"))
    users, items, negatives, x, *_ = script["get_movielens_data"](examples / "data/ml-1m/ml-1m_sample.csv")
    model = mt.FaceBookDSSM(users, items, negatives, user_params={"dims": [32]}, item_params={"dims": [32]})

    # The same movie and category must use the catalog tables even in the negative branch.
    batch = {key: torch.as_tensor(x[key]) for key in ("neg_items", "neg_cate")}
    catalog = {"movie_id": batch["neg_items"], "cate_id": batch["neg_cate"]}
    embedded = model.embedding(batch, negatives)
    torch.testing.assert_close(embedded, model.embedding(catalog, items))
    embedded.sum().backward()
    for key, ids in catalog.items():
        grad = model.embedding.embed_dict[key].weight.grad
        assert grad is not None
        assert torch.equal(grad.abs().sum(dim=1).nonzero().flatten(), ids.unique())
