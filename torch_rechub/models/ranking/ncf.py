"""
References:
    paper: (WWW'2017) Neural Collaborative Filtering
    url: https://arxiv.org/abs/1708.05031
    code: https://github.com/hexiangnan/neural_collaborative_filtering/blob/master/NeuMF.py
"""

from copy import copy

import torch
import torch.nn as nn

from ...basic.features import SequenceFeature
from ...basic.layers import LR, MLP, EmbeddingLayer


class NCF(nn.Module):
    """Neural Collaborative Filtering (NeuMF) Model.

    Args:
        user_features (list[Feature Class]): user-side features, typically `user_id`.
        item_features (list[Feature Class]): item-side features, typically `item_id` (same total embed_dim as `user_features`).
        mlp_params (dict): the params of the MLP tower, keys include:`{"dims":list, "activation":str, "dropout":float`}.
    """

    def __init__(self, user_features, item_features, mlp_params):
        super().__init__()
        self.user_features = user_features
        self.item_features = item_features
        self.user_dims = sum([fea.embed_dim for fea in user_features])
        self.item_dims = sum([fea.embed_dim for fea in item_features])
        if not user_features or not item_features or self.user_dims != self.item_dims:
            raise ValueError("NCF requires non-empty user and item features with the same total embed_dim.")
        if any(isinstance(fea, SequenceFeature) and fea.pooling == "concat" for fea in user_features + item_features):
            raise ValueError("NCF only supports mean- or sum-pooled SequenceFeature.")

        # GMF and MLP learn separate embedding tables without mutating caller features.
        features = user_features + item_features
        gmf_features = [copy(fea) for fea in features]
        mlp_features = [copy(fea) for fea in features]
        for fea in gmf_features + mlp_features:
            if hasattr(fea, "embed"):
                del fea.embed
        self.gmf_embedding = EmbeddingLayer(gmf_features)
        self.mlp_embedding = EmbeddingLayer(mlp_features)

        self.dims = self.user_dims + self.item_dims
        self.mlp = MLP(self.dims, **{**mlp_params, "output_layer": False})
        hidden_dims = mlp_params.get("dims") or [self.dims]
        self.linear = LR(self.user_dims + hidden_dims[-1])  # NeuMF fusion layer

    def forward(self, x):
        # 1. GMF branch: element-wise product
        user_gmf = self.gmf_embedding(x, self.user_features, squeeze_dim=True)  # [batch_size, user_dims]
        item_gmf = self.gmf_embedding(x, self.item_features, squeeze_dim=True)  # [batch_size, item_dims]
        gmf_out = torch.mul(user_gmf, item_gmf)

        # 2. MLP branch: concatenation + nonlinear hidden layers
        user_mlp = self.mlp_embedding(x, self.user_features, squeeze_dim=True)  # [batch_size, user_dims]
        item_mlp = self.mlp_embedding(x, self.item_features, squeeze_dim=True)  # [batch_size, item_dims]
        mlp_out = self.mlp(torch.cat([user_mlp, item_mlp], dim=1))

        # 3. NeuMF output layer
        x_stack = torch.cat([gmf_out, mlp_out], dim=1)
        y = self.linear(x_stack)
        return torch.sigmoid(y.squeeze(1))
