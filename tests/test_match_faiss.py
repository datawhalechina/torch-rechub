import numpy as np
import pytest

from torch_rechub.utils.match import Faiss


@pytest.mark.parametrize("index_type", ["flat", "ivf", "hnsw"])
@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_faiss_metric_before_and_after_reload(tmp_path, index_type, metric):
    pytest.importorskip("faiss")
    # The largest inner products and the closest L2 neighbors are at opposite ends.
    items = np.arange(1, 41, dtype=np.float32).reshape(-1, 1)
    query = np.array([1.0], dtype=np.float32)
    expected_ids, expected_scores = ([39, 38], [40.0, 39.0]) if metric == "ip" else ([0, 1], [0.0, 1.0])

    # Use one IVF list and a search window covering this small HNSW graph.
    index = Faiss(dim=1, index_type=index_type, metric=metric, nlist=1)
    index.set_query_arguments(efSearch=len(items))
    index.fit(items)
    path = str(tmp_path / "items.index")
    index.save_index(path)
    restored = Faiss(dim=1, index_type=index_type, metric=metric, nlist=1)
    restored.load_index(path)

    for engine in (index, restored):
        ids, scores = engine.query(query, n=2)
        assert ids == [expected_ids]
        np.testing.assert_allclose(scores, [expected_scores])
