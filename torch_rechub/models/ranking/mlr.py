"""
References:
    paper: (arXiv'2017) Learning Piece-wise Linear Models from Large Scale Data for Ad Click Prediction
    url: https://arxiv.org/abs/1704.05194
    code: https://github.com/shenweichen/DeepCTR/blob/master/deepctr/models/mlr.py
"""

import torch
import torch.nn as nn

from ...basic.layers import FeatureLinear


class MLR(nn.Module):
    """Mixed Logistic Regression Model (LS-PLM).

    Args:
        features (list[Feature Class]): training by the region gate and linear experts.
        region_num (int): number of piece-wise linear regions, default to 4.
    """

    def __init__(self, features, region_num=4):
        super().__init__()
        self.features = features
        self.region_num = region_num
        if region_num < 1:
            raise ValueError("region_num must be at least 1.")

        self.region = FeatureLinear(features, output_dim=region_num)  # Softmax region gate: u_i^T x
        self.expert = FeatureLinear(features, output_dim=region_num)  # Logistic experts: w_i^T x

    def forward(self, x):
        region_weights = torch.softmax(self.region(x), dim=1)  # [batch_size, region_num]
        expert_scores = torch.sigmoid(self.expert(x))  # [batch_size, region_num]
        y = torch.mul(region_weights, expert_scores).sum(dim=1)
        return y.clamp(0.0, 1.0)
