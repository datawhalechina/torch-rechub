"""
Date: create on 23/04/2024
References:
    paper: (IJCAI'2017) Attentional Factorization Machines：Learning the Weight of Feature Interactions via Attention Networks
    url: https://arxiv.org/abs/1708.04617
Authors: Tao Fan, thisisevy@foxmail.com
"""

import torch
from torch import nn
from torch.nn import Parameter, init

from ...basic.layers import LR, EmbeddingLayer


class AFM(nn.Module):
    """Attentional Factorization Machine Model

    Args:
        fm_features (list): the list of `Feature Class`, training by the fm part module.
        embed_dim (int): the dimension of input embedding.
        t (int): the size of the hidden layer in the attention network.
    """

    def __init__(self, fm_features, embed_dim, t=64):
        super(AFM, self).__init__()
        self.fm_features = fm_features
        self.embed_dim = embed_dim
        self.fm_dims = sum([fea.embed_dim for fea in fm_features])
        self.linear = LR(self.fm_dims)  # 1-odrder interaction
        self.register_buffer("pair_indices", torch.triu_indices(len(fm_features), len(fm_features), offset=1), persistent=False)
        self.embedding = EmbeddingLayer(fm_features)

        # 注意力计算中的线性层
        self.attention_liner = nn.Linear(self.embed_dim, t)
        # AFM公式中的h
        self.h = init.xavier_uniform_(Parameter(torch.empty(t, 1)))
        # AFM公式中的p
        self.p = init.xavier_uniform_(Parameter(torch.empty(self.embed_dim, 1)))

    def attention(self, y_fm):
        # Normalize over field pairs within each sample.
        hidden = torch.relu(self.attention_liner(y_fm))
        return torch.softmax(torch.matmul(hidden, self.h), dim=1)

    def forward(self, x):
        input_fm = self.embedding(x, self.fm_features, squeeze_dim=False)
        y_linear = self.linear(input_fm.flatten(start_dim=1))

        row, col = self.pair_indices
        interactions = input_fm[:, row] * input_fm[:, col]  # [batch_size, num_pairs, embed_dim]
        pooled = (self.attention(interactions) * interactions).sum(dim=1)
        y = y_linear + torch.matmul(pooled, self.p)
        return torch.sigmoid(y.squeeze(1))
