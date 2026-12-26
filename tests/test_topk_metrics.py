import numpy as np
import torch

from torch_rechub.basic.metric import topk_metrics


def test_repeated_recommendation_scores_only_once():
    scores = topk_metrics({'u': [42]}, {'u': np.array([42, 42])}, topKs=[2])

    assert scores['Recall'] == ['Recall@2: 1.0']
    assert scores['Hit'] == ['Hit@2: 1.0']
    assert scores['NDCG'] == ['NDCG@2: 1.0']
    assert scores['Precision'] == ['Precision@2: 0.5']
    assert scores['MRR'] == ['MRR@2: 1.0']


def test_duplicate_keeps_its_rank_and_does_not_move_a_later_hit_into_top_k():
    scores = topk_metrics({'u': [1, 2]}, {'u': [1, 1, 2]}, topKs=(2, 3))

    assert scores['Recall'] == ['Recall@2: 0.5', 'Recall@3: 1.0']
    assert scores['Precision'] == ['Precision@2: 0.5', 'Precision@3: 0.6667']
    # At K=3 the second distinct hit gets rank 3's discount, not rank 2's.
    assert scores['NDCG'] == ['NDCG@2: 0.6131', 'NDCG@3: 0.9197']


def test_tensor_item_ids_are_compared_by_value_for_each_user():
    truth = {'a': [7], 'b': [7]}
    predictions = {'a': torch.tensor([7, 7]), 'b': torch.tensor([3, 7])}
    scores = topk_metrics(truth, predictions, topKs=[2])

    assert scores['Recall'] == ['Recall@2: 1.0']
    assert scores['MRR'] == ['MRR@2: 0.75']
