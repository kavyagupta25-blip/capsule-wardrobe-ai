from services.evaluation import (
    intra_list_diversity,
    ndcg_at_k,
    precision_at_k,
    run_synthetic_benchmark,
)


def test_metrics_bounds():
    recs = [frozenset({1, 2, 3}), frozenset({4, 5, 6})]
    rel = {frozenset({1, 2, 3})}
    assert precision_at_k(recs, rel, 2) == 0.5
    assert 0.99 <= ndcg_at_k(recs, rel, 2) <= 1.0
    assert intra_list_diversity(recs) == 1.0


def test_synthetic_benchmark_structure():
    report = run_synthetic_benchmark(k=3)
    assert report["data_source"] == "synthetic_heuristic_labels"
    assert "random_baseline" in report["results"]
    assert "semantic_only_baseline" in report["results"]
    assert "hybrid_recommender" in report["results"]