"""
References:
    paper: (KDD'2018) xDeepFM: Combining Explicit and Implicit Feature Interactions for Recommender Systems
    url: https://arxiv.org/abs/1803.05170
    code: https://github.com/shenweichen/DeepCTR-Torch/blob/master/deepctr_torch/models/xdeepfm.py
"""

import torch
import torch.nn as nn

from ...basic.features import DenseFeature, SequenceFeature
from ...basic.layers import CIN, MLP, EmbeddingLayer, FeatureLinear


class xDeepFM(nn.Module):
    """eXtreme Deep Factorization Machine Model.

    Args:
        sparse_features (list[Feature Class]): categorical features with the same `embed_dim`.
        dense_features (list[Feature Class]): numeric `DenseFeature` fields (pass `[]` for sparse-only inputs).
        mlp_params (dict): the params of the last MLP module, keys include:`{"dims":list, "activation":str, "dropout":float, "output_layer":bool`}.
        cin_size (list or tuple): output channel widths for CIN layers, default to `(16, 16)`.
        split_half (bool): whether to split non-final CIN channels in half, default to `True`.
    """

    def __init__(self, sparse_features, dense_features, mlp_params, cin_size=(16, 16), split_half=True):
        super().__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features if dense_features is not None else []
        if any(isinstance(fea, DenseFeature) or (isinstance(fea, SequenceFeature) and fea.pooling == "concat") for fea in self.sparse_features):
            raise ValueError("xDeepFM sparse_features only supports SparseFeature and mean- or sum-pooled SequenceFeature.")
        if not self.sparse_features or len({fea.embed_dim for fea in self.sparse_features}) != 1:
            raise ValueError("xDeepFM requires at least one sparse feature and uniform embed_dim.")
        if any(not isinstance(fea, DenseFeature) for fea in self.dense_features):
            raise ValueError("xDeepFM dense_features only supports DenseFeature.")
        if not cin_size or (split_half and any(size < 2 for size in cin_size[:-1])):
            raise ValueError("cin_size must be non-empty, and non-final widths must be >= 2 when split_half=True.")

        features = self.sparse_features + self.dense_features
        self.dims = sum([fea.embed_dim for fea in features])

        self.embedding = EmbeddingLayer(features)
        self.linear = FeatureLinear(features)  # 1st-order linear part
        self.cin = CIN(len(self.sparse_features), cin_size, split_half=split_half)  # Explicit vector-wise CIN
        self.mlp = MLP(self.dims, **mlp_params)  # Implicit bit-wise DNN

    def forward(self, x):
        sparse_emb = self.embedding(x, self.sparse_features, squeeze_dim=False)  # [batch_size, num_fields, embed_dim]
        deep_in = sparse_emb.flatten(start_dim=1)
        if self.dense_features:
            dense_x = self.embedding(x, self.dense_features, squeeze_dim=True)
            deep_in = torch.cat([deep_in, dense_x], dim=1)

        y_linear = self.linear(x)
        y_cin = self.cin(sparse_emb)
        y_deep = self.mlp(deep_in)
        y = y_linear + y_cin + y_deep
        return torch.sigmoid(y.squeeze(1))
