from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

# Configurable initial heuristic weights (sum to 1.0)
DEFAULT_WEIGHTS: Dict[str, float] = {
    "occasion": 0.30,
    "color": 0.25,
    "aesthetic": 0.20,
    "fit": 0.15,
    "preference": 0.10,
}

# Formality compatibility map: requested -> {item_formality: score}
FORMALITY_MATRIX: Dict[str, Dict[str, float]] = {
    "casual": {"casual": 1.0, "smart-casual": 0.75, "gym": 0.55, "formal": 0.25, "ethnic": 0.3},
    "smart-casual": {"smart-casual": 1.0, "casual": 0.75, "formal": 0.75, "ethnic": 0.4, "gym": 0.1},
    "formal": {"formal": 1.0, "smart-casual": 0.75, "casual": 0.2, "ethnic": 0.35, "gym": 0.0},
    "ethnic": {"ethnic": 1.0, "smart-casual": 0.45, "formal": 0.45, "casual": 0.25, "gym": 0.0},
    "gym": {"gym": 1.0, "casual": 0.6, "smart-casual": 0.1, "formal": 0.0, "ethnic": 0.0},
}

NEUTRALS: Set[str] = {
    "black", "white", "grey", "gray", "beige", "cream", "ivory",
    "charcoal", "navy", "taupe", "tan", "khaki", "brown", "off-white",
    "silver", "gold", "denim", "stone", "sand",
}

# Pairs of non-neutral color families that work well together
COMPLEMENTARY_OR_ANALOGOUS: Set[frozenset] = {
    frozenset({"olive", "burgundy"}),
    frozenset({"olive", "rust"}),
    frozenset({"olive", "brown"}),
    frozenset({"olive", "camel"}),
    frozenset({"blue", "orange"}),
    frozenset({"blue", "rust"}),
    frozenset({"blue", "pink"}),
    frozenset({"blue", "teal"}),
    frozenset({"green", "brown"}),
    frozenset({"green", "yellow"}),
    frozenset({"pink", "burgundy"}),
    frozenset({"pink", "red"}),
    frozenset({"maroon", "gold"}),
    frozenset({"purple", "yellow"}),
    frozenset({"lavender", "sage"}),
    frozenset({"coral", "teal"}),
}

# Silhouette rules: (top_fit, bottom_fit) -> score
FIT_PAIR_SCORES: Dict[Tuple[str, str], float] = {
    ("oversized", "slim"): 1.0,
    ("oversized", "regular"): 0.9,
    ("oversized", "relaxed"): 0.72,
    ("oversized", "oversized"): 0.6,
    ("slim", "relaxed"): 1.0,
    ("slim", "oversized"): 0.95,
    ("slim", "regular"): 0.9,
    ("slim", "slim"): 0.8,
    ("regular", "regular"): 0.95,
    ("regular", "slim"): 0.95,
    ("regular", "relaxed"): 0.9,
    ("regular", "oversized"): 0.85,
    ("relaxed", "slim"): 0.95,
    ("relaxed", "regular"): 0.9,
    ("relaxed", "relaxed"): 0.78,
    ("relaxed", "oversized"): 0.65,
}


def _norm(val: Optional[str]) -> str:
    return (val or "").strip().lower()


def _infer_formality_from_query(query: str, explicit_formality: Optional[str] = None) -> Optional[str]:
    if explicit_formality:
        return _norm(explicit_formality)
    q = _norm(query)
    if any(k in q for k in ("formal", "interview", "presentation", "office", "meeting", "boardroom", "suit")):
        return "formal"
    if any(k in q for k in ("smart-casual", "smart casual", "brunch", "dinner", "date", "semi-formal")):
        return "smart-casual"
    if any(k in q for k in ("ethnic", "saree", "kurta", "lehenga", "wedding", "festive", "diwali", "puja")):
        return "ethnic"
    if any(k in q for k in ("gym", "workout", "run", "training", "athletic", "sport")):
        return "gym"
    if any(k in q for k in ("casual", "coffee", "college", "streetwear", "weekend", "everyday", "cozy")):
        return "casual"
    return None


def score_occasion(items: List[dict], query: str, formality: Optional[str] = None) -> float:
    target = _infer_formality_from_query(query, formality)
    if not target or not items:
        return 0.75
    table = FORMALITY_MATRIX.get(target, {})
    scores = [table.get(_norm(i.get("formality")), 0.5) for i in items]
    return float(np.mean(scores))


def _color_pair_score(c1: str, c2: str) -> float:
    if not c1 or not c2:
        return 0.7
    if c1 == c2:
        return 0.88  # monochromatic harmony
    if c1 in NEUTRALS or c2 in NEUTRALS:
        return 0.96  # neutral anchors pair effortlessly
    if frozenset({c1, c2}) in COMPLEMENTARY_OR_ANALOGOUS:
        return 0.92
    return 0.58


def score_color(items: List[dict]) -> float:
    colors = [_norm(i.get("color_family")) for i in items if i.get("color_family")]
    if len(colors) < 2:
        return 0.8
    pairs = []
    for i in range(len(colors)):
        for j in range(i + 1, len(colors)):
            pairs.append(_color_pair_score(colors[i], colors[j]))
    return float(np.mean(pairs)) if pairs else 0.8


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def score_aesthetic(items: List[dict]) -> float:
    if len(items) < 2:
        return 0.75

    # 1. Tag Jaccard overlap across items
    tag_sets = [set(_norm(t) for t in (i.get("aesthetic_tags") or []) if t) for i in items]
    non_empty = [s for s in tag_sets if s]
    tag_score = 0.7
    if len(non_empty) >= 2:
        overlaps = []
        for i in range(len(non_empty)):
            for j in range(i + 1, len(non_empty)):
                union = len(non_empty[i] | non_empty[j])
                inter = len(non_empty[i] & non_empty[j])
                overlaps.append(inter / union if union else 0.0)
        tag_score = 0.5 + 0.5 * float(np.mean(overlaps))

    # 2. Embedding cohesion (if raw vectors provided) OR query similarity average
    emb_score = None
    vecs = [i.get("embedding") for i in items if isinstance(i.get("embedding"), (list, tuple, np.ndarray))]
    if len(vecs) >= 2:
        cos_vals = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                cos_vals.append(max(0.0, min(1.0, _cosine(vecs[i], vecs[j]))))
        emb_score = float(np.mean(cos_vals))
    else:
        sims = [float(i["similarity_score"]) for i in items if i.get("similarity_score") is not None]
        if sims:
            emb_score = float(np.clip(np.mean(sims), 0.0, 1.0))

    if emb_score is None:
        return float(np.clip(tag_score, 0.0, 1.0))
    return float(np.clip(0.45 * tag_score + 0.55 * emb_score, 0.0, 1.0))


def score_fit(items: List[dict]) -> float:
    tops = [i for i in items if _norm(i.get("category")) == "top"]
    bottoms = [i for i in items if _norm(i.get("category")) == "bottom"]
    if not tops or not bottoms:
        return 0.85
    tf = _norm(tops[0].get("fit")) or "regular"
    bf = _norm(bottoms[0].get("fit")) or "regular"
    return FIT_PAIR_SCORES.get((tf, bf), 0.8)


def score_preference(
    items: List[dict],
    dislikes: Optional[List[str]] = None,
    preference_profile: Optional[Dict[str, Any]] = None,
) -> float:
    score = 0.75

    # Explicit dislike penalties (cold-start & ongoing safety net)
    dislike_terms = [_norm(d) for d in (dislikes or []) if d and d.strip()]
    if dislike_terms:
        for item in items:
            haystack = " ".join([
                _norm(item.get("item_name")),
                _norm(item.get("color_family")),
                _norm(item.get("fit")),
                _norm(item.get("fabric")),
                " ".join(_norm(t) for t in (item.get("aesthetic_tags") or [])),
            ])
            if any(term in haystack for term in dislike_terms):
                score -= 0.35

    # Lightweight learned attribute weights (plugged in by Phase 3)
    if preference_profile and preference_profile.get("feedback_count", 0) > 0:
        color_w = preference_profile.get("color_weights") or {}
        tag_w = preference_profile.get("tag_weights") or {}
        fit_w = preference_profile.get("fit_weights") or {}
        deltas = []
        for item in items:
            c = _norm(item.get("color_family"))
            f = _norm(item.get("fit"))
            if c in color_w:
                deltas.append(float(color_w[c]) * 0.12)
            if f in fit_w:
                deltas.append(float(fit_w[f]) * 0.08)
            for t in (item.get("aesthetic_tags") or []):
                tn = _norm(t)
                if tn in tag_w:
                    deltas.append(float(tag_w[tn]) * 0.10)
        if deltas:
            score += float(np.clip(np.mean(deltas), -0.35, 0.25))

    return float(np.clip(score, 0.0, 1.0))


def score_outfit(
    items: List[dict],
    query: str,
    formality: Optional[str] = None,
    dislikes: Optional[List[str]] = None,
    preference_profile: Optional[Dict[str, Any]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    w = weights or DEFAULT_WEIGHTS
    breakdown = {
        "occasion": round(score_occasion(items, query, formality), 4),
        "color": round(score_color(items), 4),
        "aesthetic": round(score_aesthetic(items), 4),
        "fit": round(score_fit(items), 4),
        "preference": round(score_preference(items, dislikes, preference_profile), 4),
    }
    total_weight = sum(w.values()) or 1.0
    total = sum(breakdown[k] * w.get(k, 0.0) for k in breakdown) / total_weight
    return {
        "total_score": round(float(total), 4),
        "score_breakdown": breakdown,
    }


def generate_candidate_outfits(
    by_category: Dict[str, List[dict]],
    locked_items: Optional[List[dict]] = None,
    max_candidates: int = 80,
) -> List[List[dict]]:
    """
    Build valid outfit combinations from category-grouped candidates:
      - top + bottom + shoes
      - top + bottom + outerwear + shoes
    Enforces locked_items if provided.
    """
    locked = locked_items or []
    locked_by_cat: Dict[str, dict] = {}
    for item in locked:
        cat = _norm(item.get("category"))
        locked_by_cat[cat] = item

    def pool_for(cat: str, optional: bool = False) -> List[Optional[dict]]:
        if cat in locked_by_cat:
            return [locked_by_cat[cat]]
        items = by_category.get(cat) or []
        if not items:
            return [None]
        return ([None] + items[:2]) if optional else items[:4]

    tops = pool_for("top")
    bottoms = pool_for("bottom")
    shoes = pool_for("shoes")
    outerwears = pool_for("outerwear", optional=True)

    combos: List[List[dict]] = []
    seen: Set[frozenset] = set()

    for t, b, o, s in product(tops, bottoms, outerwears, shoes):
        pieces = [p for p in (t, b, o, s) if p is not None]
        if len(pieces) < 2:
            continue

        # Ensure every locked item is present
        ids = {p["id"] for p in pieces}
        if locked and not all(li["id"] in ids for li in locked):
            continue

        key = frozenset(ids)
        if key in seen:
            continue
        seen.add(key)
        combos.append(pieces)
        if len(combos) >= max_candidates:
            break

    return combos


def _build_explanation(items: List[dict], breakdown: Dict[str, float], query: str) -> str:
    colors = ", ".join(dict.fromkeys(i.get("color_family", "") for i in items if i.get("color_family")))
    best_factor = max(breakdown, key=breakdown.get)
    return (
        f"Strongest match for '{query}' on {best_factor} ({round(breakdown[best_factor] * 100)}%). "
        f"Balanced palette ({colors or 'neutral'}) with overall compatibility {round(sum(breakdown.values()) / len(breakdown) * 100)}%."
    )


def rank_outfits(
    by_category: Dict[str, List[dict]],
    query: str,
    formality: Optional[str] = None,
    locked_items: Optional[List[dict]] = None,
    dislikes: Optional[List[str]] = None,
    preference_profile: Optional[Dict[str, Any]] = None,
    weights: Optional[Dict[str, float]] = None,
    top_k: int = 3,
    diversity_penalty: float = 0.15,
) -> List[Dict[str, Any]]:
    """
    Generate, score, and greedily select diverse top-K outfits using MMR-style penalty
    for repeated garment IDs across already-selected outfits.
    """
    candidates = generate_candidate_outfits(by_category, locked_items=locked_items)
    if not candidates:
        return []

    scored = []
    for combo in candidates:
        res = score_outfit(
            items=combo,
            query=query,
            formality=formality,
            dislikes=dislikes,
            preference_profile=preference_profile,
            weights=weights,
        )
        scored.append({
            "items": combo,
            "item_ids": [i["id"] for i in combo],
            "total_score": res["total_score"],
            "score_breakdown": res["score_breakdown"],
            "reasoning": _build_explanation(combo, res["score_breakdown"], query),
        })

    # Greedy MMR-style selection for diversity
    selected: List[Dict[str, Any]] = []
    remaining = sorted(scored, key=lambda x: x["total_score"], reverse=True)
    used_ids: Set[int] = set()
    locked_ids = {i["id"] for i in (locked_items or [])}

    while remaining and len(selected) < top_k:
        best_idx = 0
        best_adj = -1e9
        for idx, cand in enumerate(remaining):
            non_locked = [iid for iid in cand["item_ids"] if iid not in locked_ids]
            overlap = sum(1 for iid in non_locked if iid in used_ids)
            overlap_ratio = overlap / max(1, len(non_locked))
            adj_score = cand["total_score"] - diversity_penalty * overlap_ratio
            if adj_score > best_adj:
                best_adj = adj_score
                best_idx = idx

        chosen = remaining.pop(best_idx)
        chosen["outfit_name"] = f"Curated Look #{len(selected) + 1}"
        selected.append(chosen)
        used_ids.update(iid for iid in chosen["item_ids"] if iid not in locked_ids)

    return selected