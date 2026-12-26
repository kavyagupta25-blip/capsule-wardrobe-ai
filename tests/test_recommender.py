from services.recommender import (
    generate_candidate_outfits,
    rank_outfits,
    score_color,
    score_fit,
    score_occasion,
)


def _sample_pool():
    return {
        "top": [
            {"id": 1, "item_name": "White Shirt", "category": "top", "color_family": "white", "fit": "regular", "formality": "formal", "aesthetic_tags": ["classic"]},
            {"id": 2, "item_name": "Neon Hoodie", "category": "top", "color_family": "black", "fit": "oversized", "formality": "casual", "aesthetic_tags": ["streetwear"]},
        ],
        "bottom": [
            {"id": 3, "item_name": "Charcoal Trousers", "category": "bottom", "color_family": "charcoal", "fit": "slim", "formality": "formal", "aesthetic_tags": ["classic"]},
        ],
        "shoes": [
            {"id": 4, "item_name": "Black Derbies", "category": "shoes", "color_family": "black", "fit": "regular", "formality": "formal", "aesthetic_tags": ["classic"]},
        ],
    }


def test_occasion_scoring_prefers_formal():
    formal_items = [{"formality": "formal"}, {"formality": "formal"}]
    casual_items = [{"formality": "casual"}, {"formality": "gym"}]
    assert score_occasion(formal_items, "formal office interview") > score_occasion(casual_items, "formal office interview")


def test_color_scoring_rewards_neutrals():
    neutral = [{"color_family": "white"}, {"color_family": "black"}, {"color_family": "beige"}]
    assert score_color(neutral) >= 0.9


def test_fit_scoring_balances_silhouette():
    balanced = [{"category": "top", "fit": "oversized"}, {"category": "bottom", "fit": "slim"}]
    boxy = [{"category": "top", "fit": "oversized"}, {"category": "bottom", "fit": "oversized"}]
    assert score_fit(balanced) > score_fit(boxy)


def test_generate_candidates_enforces_locked_items():
    pool = _sample_pool()
    locked = [pool["top"][0]]
    combos = generate_candidate_outfits(pool, locked_items=locked)
    assert combos
    for c in combos:
        assert 1 in {i["id"] for i in c}


def test_rank_outfits_returns_breakdown():
    pool = _sample_pool()
    ranked = rank_outfits(pool, query="formal presentation", formality="formal", top_k=2)
    assert len(ranked) >= 1
    assert set(ranked[0]["score_breakdown"].keys()) == {"occasion", "color", "aesthetic", "fit", "preference"}