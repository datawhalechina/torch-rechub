"""
References:
    paper: (ICDM'2016) Product-based Neural Networks for User Response Prediction
    url: https://arxiv.org/abs/1611.00144
    code: https://github.com/shenweichen/DeepCTR-Torch/blob/master/deepctr_torch/models/pnn.py
"""

import torch
import torch.nn as nn

from ...basic.features import DenseFeature, SequenceFeature
from ...basic.layers import MLP, EmbeddingLayer


class PNN(nn.Module):
    """Inner-product based Neural Network (IPNN) Model.

    Args:
        sparse_features (list[Feature Class]): categorical features with the same `embed_dim` (at least 2 fields).
        dense_features (list[Feature Class]): numeric `DenseFeature` fields (pass `[]` for sparse-only inputs).
        mlp_params (dict): the params of the last MLP module, keys include:`{"dims":list, "activation":str, "dropout":float, "output_layer":bool`}.
    """

    def __init__(self, sparse_features, dense_features, mlp_params):
        super().__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features if dense_features is not None else []
        if any(isinstance(fea, DenseFeature) or (isinstance(fea, SequenceFeature) and fea.pooling == "concat") for fea in self.sparse_features):
            raise ValueError("PNN sparse_features only supports SparseFeature and mean- or sum-pooled SequenceFeature.")
        if len(self.sparse_features) < 2 or len({fea.embed_dim for fea in self.sparse_features}) != 1:
            raise ValueError("PNN requires at least two sparse features with the same embed_dim.")
        if any(not isinstance(fea, DenseFeature) for fea in self.dense_features):
            raise ValueError("PNN dense_features only supports DenseFeature.")

        features = self.sparse_features + self.dense_features
        self.num_fields = len(self.sparse_features)
        self.embedding = EmbeddingLayer(features)
        self.register_buffer("field_pairs", torch.triu_indices(self.num_fields, self.num_fields, offset=1), persistent=False)
        self.dims = sum([fea.embed_dim for fea in features]) + self.field_pairs.shape[1]
        self.mlp = MLP(self.dims, **mlp_params)

    def forward(self, x):
        sparse_emb = self.embedding(x, self.sparse_features, squeeze_dim=False)  # [batch_size, num_fields, embed_dim]

        # Linear signal l_z and pairwise inner-product signal l_p
        linear_signal = sparse_emb.flatten(start_dim=1)  # [batch_size, num_fields * embed_dim]
        inner_products = torch.bmm(sparse_emb, sparse_emb.transpose(1, 2))  # [batch_size, num_fields, num_fields]
        product_signal = inner_products[:, self.field_pairs[0], self.field_pairs[1]]  # [batch_size, num_pairs]

        deep_in = torch.cat([linear_signal, product_signal], dim=1)
        if self.dense_features:
            dense_x = self.embedding(x, self.dense_features, squeeze_dim=True)
            deep_in = torch.cat([deep_in, dense_x], dim=1)

        y = self.mlp(deep_in)
        return torch.sigmoid(y.squeeze(1))
