from pathlib import Path

import pytest
import torch

from torch_rechub.basic.metric import topk_metrics


@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_session_metrics_match_single_pass(monkeypatch, batch_size):
    # run_sbr imports data.session_based relative to the example directory.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "matching"))
    from examples.matching.run_sbr import evaluate

    class Scores(torch.nn.Module):

        def forward(self, inputs):
            return inputs["scores"]

    # The final example misses. With batch_size=2 it has a batch to itself.
    scores = torch.tensor([[3., 2., 1.], [3., 2., 1.], [3., 2., 1.]])
    targets = torch.tensor([0, 1, 2])
    batches = [({"scores": x}, y) for x, y in zip(scores.split(batch_size), targets.split(batch_size))]
    actual = evaluate(Scores(), batches, "cpu", top_k=2)

    expected = topk_metrics({0: [0], 1: [1], 2: [2]}, {0: [0, 1], 1: [0, 1], 2: [0, 1]}, topKs=[2])
    assert actual == {f"{name}@2": float(values[0].split(":")[1]) for name, values in expected.items()}
