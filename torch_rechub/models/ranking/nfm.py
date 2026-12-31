"""
References:
    paper: (SIGIR'2017) Neural Factorization Machines for Sparse Predictive Analytics
    url: https://arxiv.org/abs/1708.05027
    code: https://github.com/shenweichen/DeepCTR-Torch/blob/master/deepctr_torch/models/nfm.py
"""

import torch
import torch.nn as nn

from ...basic.features import DenseFeature, SequenceFeature
from ...basic.layers import FM, MLP, EmbeddingLayer, FeatureLinear


class NFM(nn.Module):
    """Neural Factorization Machine Model.

    Args:
        sparse_features (list[Feature Class]): categorical features with the same `embed_dim` (at least 2 fields).
        dense_features (list[Feature Class]): numeric `DenseFeature` fields (pass `[]` for sparse-only inputs).
        mlp_params (dict): the params of the last MLP module, keys include:`{"dims":list, "activation":str, "dropout":float, "output_layer":bool`}.
        bi_dropout (float): dropout rate after the Bi-Interaction pooling layer, default to 0.0.
    """

    def __init__(self, sparse_features, dense_features, mlp_params, bi_dropout=0.0):
        super().__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features if dense_features is not None else []
        if any(isinstance(fea, DenseFeature) or (isinstance(fea, SequenceFeature) and fea.pooling == "concat") for fea in self.sparse_features):
            raise ValueError("NFM sparse_features only supports SparseFeature and mean- or sum-pooled SequenceFeature.")
        if len(self.sparse_features) < 2 or len({fea.embed_dim for fea in self.sparse_features}) != 1:
            raise ValueError("NFM requires at least two sparse features with the same embed_dim.")
        if any(not isinstance(fea, DenseFeature) for fea in self.dense_features):
            raise ValueError("NFM dense_features only supports DenseFeature.")

        self.embed_dim = self.sparse_features[0].embed_dim
        self.dense_dims = sum([fea.embed_dim for fea in self.dense_features])
        features = self.sparse_features + self.dense_features

        self.embedding = EmbeddingLayer(features)
        self.linear = FeatureLinear(features)  # 1st-order linear part
        self.fm = FM(reduce_sum=False)  # 2nd-order Bi-Interaction pooling
        self.bi_bn = nn.BatchNorm1d(self.embed_dim) if mlp_params.get("batchnorm", True) else nn.Identity()
        self.bi_dropout = nn.Dropout(bi_dropout)
        self.mlp = MLP(self.embed_dim + self.dense_dims, **mlp_params)  # High-order nonlinear MLP

    def forward(self, x):
        sparse_emb = self.embedding(x, self.sparse_features, squeeze_dim=False)  # [batch_size, num_fields, embed_dim]
        bi_out = self.fm(sparse_emb)  # [batch_size, embed_dim]
        bi_out = self.bi_dropout(self.bi_bn(bi_out))

        if self.dense_features:
            dense_x = self.embedding(x, self.dense_features, squeeze_dim=True)
            deep_in = torch.cat([bi_out, dense_x], dim=1)
        else:
            deep_in = bi_out

        y_linear = self.linear(x)
        y_deep = self.mlp(deep_in)
        y = y_linear + y_deep
        return torch.sigmoid(y.squeeze(1))
