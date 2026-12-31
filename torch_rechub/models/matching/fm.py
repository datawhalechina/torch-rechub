"""
References:
    paper: (ICDM'2010) Factorization Machines
    url: https://ieeexplore.ieee.org/document/5694074
    code: https://github.com/shenweichen/DeepMatch/blob/master/deepmatch/models/fm.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...basic.features import DenseFeature, SequenceFeature
from ...basic.layers import EmbeddingLayer


class FM(nn.Module):
    """Two-tower FM model for retrieval (DeepMatch variant).

    Each tower sums its field embeddings and applies L2 normalization, scoring
    user-item pairs by cosine similarity.

    Args:
        user_features (list[Feature Class]): training by the user tower module.
        item_features (list[Feature Class]): training by the item tower module.
        temperature (float): positive temperature for MatchTrainer's full-batch
            in-batch cross entropy, default to 0.05. The point-wise forward path
            returns sigmoid(cosine_similarity) without temperature scaling.
    """

    def __init__(self, user_features, item_features, temperature=0.05):
        super().__init__()
        self.user_features = user_features
        self.item_features = item_features
        self.temperature = temperature

        features = user_features + item_features
        if not user_features or not item_features:
            raise ValueError("FM requires at least one feature per tower.")
        for fea in features:
            if isinstance(fea, DenseFeature) or (isinstance(fea, SequenceFeature) and fea.pooling == "concat"):
                raise ValueError("FM supports sparse features and mean- or sum-pooled sequences.")
        if len({fea.embed_dim for fea in features}) != 1:
            raise ValueError("FM requires all user and item features to share the same embed_dim.")
        if not 0 < temperature < float("inf"):
            raise ValueError("temperature must be finite and greater than zero.")

        self.embedding = EmbeddingLayer(features)
        self.mode = None

    def forward(self, x):
        user_embedding = self.user_tower(x)
        item_embedding = self.item_tower(x)
        if self.mode == "user":
            return user_embedding
        if self.mode == "item":
            return item_embedding
        if self.mode == "in_batch":
            return user_embedding, item_embedding

        # Cosine similarity
        y = torch.mul(user_embedding, item_embedding).sum(dim=1)
        return torch.sigmoid(y)

    def user_tower(self, x):
        if self.mode == "item":
            return None
        user_emb = self.embedding(x, self.user_features, squeeze_dim=False)  # [batch_size, num_features, embed_dim]
        user_embedding = user_emb.sum(dim=1)  # [batch_size, embed_dim]
        return F.normalize(user_embedding, p=2, dim=1)

    def item_tower(self, x):
        if self.mode == "user":
            return None
        item_emb = self.embedding(x, self.item_features, squeeze_dim=False)  # [batch_size, num_features, embed_dim]
        item_embedding = item_emb.sum(dim=1)  # [batch_size, embed_dim]
        return F.normalize(item_embedding, p=2, dim=1)
