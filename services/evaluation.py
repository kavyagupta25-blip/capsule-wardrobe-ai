import math
import random
from itertools import combinations
from typing import Any, Dict, List, Optional, Set
import numpy as np

from services.recommender import generate_candidate_outfits, rank_outfits, score_outfit


def precision_at_k(recommended_keys: List[frozenset], relevant_keys: Set[frozenset], k: int) -> float:
    if k <= 0 or not recommended_keys:
        return 0.0
    top_k = recommended_keys[:k]
    hits = sum(1 for key in top_k if key in relevant_keys)
    return round(hits / len(top_k), 4)


def ndcg_at_k(recommended_keys: List[frozenset], relevant_keys: Set[frozenset], k: int) -> float:
    if k <= 0 or not recommended_keys or not relevant_keys:
        return 0.0
    top_k = recommended_keys[:k]
    dcg = 0.0
    for idx, key in enumerate(top_k):
        rel = 1.0 if key in relevant_keys else 0.0
        if rel > 0:
            dcg += rel / math.log2(idx + 2)
    ideal_hits = min(len(relevant_keys), len(top_k))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return round(dcg / idcg, 4) if idcg > 0 else 0.0


def intra_list_diversity(recommended_keys: List[frozenset]) -> float:
    """1 - average pairwise Jaccard similarity across recommended outfits."""
    if len(recommended_keys) < 2:
        return 1.0
    jaccards = []
    for a, b in combinations(recommended_keys, 2):
        union = len(a | b)
        inter = len(a & b)
        jaccards.append(inter / union if union else 0.0)
    return round(1.0 - float(np.mean(jaccards)), 4)


def _rank_random(by_category: Dict[str, List[dict]], top_k: int, seed: int = 42) -> List[frozenset]:
    combos = generate_candidate_outfits(by_category)
    rng = random.Random(seed)
    rng.shuffle(combos)
    return [frozenset(i["id"] for i in c) for c in combos[:top_k]]


def _rank_semantic_only(by_category: Dict[str, List[dict]], top_k: int) -> List[frozenset]:
    combos = generate_candidate_outfits(by_category)
    scored = []
    for c in combos:
        mean_sim = float(np.mean([float(i.get("similarity_score", 0.5)) for i in c]))
        scored.append((mean_sim, frozenset(i["id"] for i in c)))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [k for _, k in scored[:top_k]]


def _build_synthetic_wardrobe() -> Dict[str, List[dict]]:
    """Clearly labeled synthetic wardrobe for reproducible unit/benchmark testing."""
    return {
        "top": [
            {"id": 1, "item_name": "White Oxford Shirt", "category": "top", "color_family": "white", "fit": "regular", "formality": "formal", "aesthetic_tags": ["classic", "minimal"], "similarity_score": 0.88},
            {"id": 2, "item_name": "Black Oversized Hoodie", "category": "top", "color_family": "black", "fit": "oversized", "formality": "casual", "aesthetic_tags": ["streetwear", "minimal"], "similarity_score": 0.62},
            {"id": 3, "item_name": "Light Blue Linen Shirt", "category": "top", "color_family": "blue", "fit": "relaxed", "formality": "smart-casual", "aesthetic_tags": ["minimal", "coastal"], "similarity_score": 0.79},
        ],
        "bottom": [
            {"id": 4, "item_name": "Charcoal Tailored Trousers", "category": "bottom", "color_family": "charcoal", "fit": "slim", "formality": "formal", "aesthetic_tags": ["classic", "minimal"], "similarity_score": 0.86},
            {"id": 5, "item_name": "Olive Cargo Pants", "category": "bottom", "color_family": "olive", "fit": "relaxed", "formality": "casual", "aesthetic_tags": ["streetwear"], "similarity_score": 0.55},
            {"id": 6, "item_name": "Beige Chinos", "category": "bottom", "color_family": "beige", "fit": "regular", "formality": "smart-casual", "aesthetic_tags": ["classic", "minimal"], "similarity_score": 0.80},
        ],
        "shoes": [
            {"id": 7, "item_name": "Black Leather Derbies", "category": "shoes", "color_family": "black", "fit": "regular", "formality": "formal", "aesthetic_tags": ["classic"], "similarity_score": 0.87},
            {"id": 8, "item_name": "White Minimal Sneakers", "category": "shoes", "color_family": "white", "fit": "regular", "formality": "casual", "aesthetic_tags": ["minimal", "streetwear"], "similarity_score": 0.66},
        ],
        "outerwear": [
            {"id": 9, "item_name": "Navy Structured Blazer", "category": "outerwear", "color_family": "navy", "fit": "regular", "formality": "formal", "aesthetic_tags": ["classic", "minimal"], "similarity_score": 0.90},
        ],
    }


def run_synthetic_benchmark(k: int = 3, query: str = "formal college presentation") -> Dict[str, Any]:
    """
    Compare Random vs. Semantic-Only vs. Hybrid on the same synthetic candidate pool.
    Clearly labeled as synthetic data (NOT real user evaluation).
    """
    by_category = _build_synthetic_wardrobe()
    combos = generate_candidate_outfits(by_category)

    # Define ground-truth relevant outfits for the synthetic formal query (top 25% by formal compatibility)
    relevant_keys: Set[frozenset] = set()
    for c in combos:
        formal_count = sum(1 for i in c if i["formality"] in ("formal", "smart-casual"))
        if formal_count == len(c):
            relevant_keys.add(frozenset(i["id"] for i in c))

    rand_recs = _rank_random(by_category, top_k=k, seed=42)
    sem_recs = _rank_semantic_only(by_category, top_k=k)
    hybrid_ranked = rank_outfits(by_category, query=query, formality="formal", top_k=k)
    hyb_recs = [frozenset(r["item_ids"]) for r in hybrid_ranked]

    def summarize(recs: List[frozenset]) -> Dict[str, float]:
        return {
            f"precision@{k}": precision_at_k(recs, relevant_keys, k),
            f"ndcg@{k}": ndcg_at_k(recs, relevant_keys, k),
            "diversity": intra_list_diversity(recs),
        }

    return {
        "data_source": "synthetic_heuristic_labels",
        "note": "Synthetic benchmark for algorithm verification. Do not report as real user study metrics.",
        "query": query,
        "k": k,
        "candidate_pool_size": len(combos),
        "relevant_pool_size": len(relevant_keys),
        "results": {
            "random_baseline": summarize(rand_recs),
            "semantic_only_baseline": summarize(sem_recs),
            "hybrid_recommender": summarize(hyb_recs),
        },
    }


def compute_real_feedback_stats(conn, user_id: Optional[int] = None) -> Dict[str, Any]:
    """Compute real acceptance rate from logged outfit_feedback rows."""
    if user_id is None:
        rows = conn.execute(
            "SELECT action FROM outfit_feedback WHERE user_id IS NULL"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT action FROM outfit_feedback WHERE user_id = %s",
            (user_id,),
        ).fetchall()

    total = len(rows)
    if total == 0:
        return {
            "data_source": "real_user_feedback",
            "total_feedback_events": 0,
            "acceptance_rate": None,
            "action_counts": {},
        }

    counts: Dict[str, int] = {}
    positive = 0
    for r in rows:
        a = r["action"]
        counts[a] = counts.get(a, 0) + 1
        if a in ("like", "save", "worn"):
            positive += 1

    return {
        "data_source": "real_user_feedback",
        "total_feedback_events": total,
        "acceptance_rate": round(positive / total, 4),
        "action_counts": counts,
    }