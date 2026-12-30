"""
References:
    paper: (ECIR'2016) Deep Learning over Multi-field Categorical Data: A Case Study on User Response Prediction
    url: https://arxiv.org/abs/1601.02376
"""

import torch
import torch.nn as nn

from ...basic.features import SequenceFeature
from ...basic.layers import MLP, EmbeddingLayer


class FNN(nn.Module):
    """Factorization-machine supported Neural Network.

    Args:
        features (list[Feature Class]): input features fed through the embedding layer into the MLP.
            To warm-start from a trained FM, pass `Pretrained(..., freeze=False)` on sparse features.
        mlp_params (dict): the params of the MLP module, keys include:`{"dims":list, "activation":str, "dropout":float, "output_layer":bool`}.
            `activation` defaults to `"tanh"` following the original paper.
    """

    def __init__(self, features, mlp_params):
        super().__init__()
        self.features = features
        if not features:
            raise ValueError("FNN requires at least one feature.")
        if any(isinstance(fea, SequenceFeature) and fea.pooling == "concat" for fea in features):
            raise ValueError("FNN only supports SparseFeature, DenseFeature, and mean- or sum-pooled SequenceFeature.")

        self.dims = sum([fea.embed_dim for fea in features])
        self.embedding = EmbeddingLayer(features)
        self.mlp = MLP(self.dims, **{"activation": "tanh", **mlp_params})

    def forward(self, x):
        # Flatten and concatenate all field embeddings (and dense values): [batch_size, dims]
        embed_x = self.embedding(x, self.features, squeeze_dim=True)
        y = self.mlp(embed_x)  # [batch_size, 1]
        return torch.sigmoid(y.squeeze(1))
