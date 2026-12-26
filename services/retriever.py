from typing import Dict, List, Optional, Sequence
from services.embedder import embed_text

DEFAULT_CATEGORY_LIMITS: Dict[str, int] = {
    "top": 4,
    "bottom": 4,
    "outerwear": 2,
    "shoes": 3,
    "accessory": 2,
}


def _vector_to_pg_str(vec: Sequence[float]) -> str:
    return "[" + ",".join(str(x) for x in vec) + "]"


def retrieve_by_category(
    conn,
    query: str,
    category_limits: Optional[Dict[str, int]] = None,
    formality: Optional[str] = None,
    color_family: Optional[str] = None,
    season: Optional[str] = None,
    exclude_ids: Optional[List[int]] = None,
    user_id: Optional[int] = None,
    min_items_fallback: bool = True,
) -> Dict[str, List[dict]]:
    """
    Retrieve top-K wardrobe items SEPARATELY per category using pgvector cosine
    similarity + structured attribute filters.

    Returns a dict mapping category -> list of item dicts (with similarity_score).
    """
    limits = category_limits or DEFAULT_CATEGORY_LIMITS
    query_vec = embed_text(query or "everyday versatile outfit")
    vector_str = _vector_to_pg_str(query_vec)

    results: Dict[str, List[dict]] = {}
    excluded = list(set(exclude_ids or []))

    for category, limit in limits.items():
        if limit <= 0:
            continue

        sql = """
            SELECT
                id, item_name, category, color_family, fit, fabric, formality,
                aesthetic_tags, image_url, COALESCE(season, '{}') AS season,
                ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS similarity_score
            FROM wardrobe_items
            WHERE embedding IS NOT NULL
              AND category = %s
        """
        params: list = [vector_str, category]

        if user_id is not None:
            sql += " AND user_id = %s"
            params.append(user_id)

        if formality:
            sql += " AND formality = %s"
            params.append(formality)

        if color_family:
            sql += " AND LOWER(color_family) = LOWER(%s)"
            params.append(color_family)

        if season:
            sql += " AND (season IS NULL OR cardinality(season) = 0 OR %s = ANY(season))"
            params.append(season.lower())

        if excluded:
            sql += " AND NOT (id = ANY(%s))"
            params.append(excluded)

        sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([vector_str, limit])

        rows = conn.execute(sql, params).fetchall()
        results[category] = [dict(r) for r in rows]

    # Graceful fallback: if strict filters returned too few items, relax formality/color/season
    total_found = sum(len(v) for v in results.values())
    if min_items_fallback and total_found < 3 and (formality or color_family or season):
        relaxed = retrieve_by_category(
            conn=conn,
            query=query,
            category_limits=limits,
            formality=None,
            color_family=None,
            season=None,
            exclude_ids=excluded,
            user_id=user_id,
            min_items_fallback=False,
        )
        for cat, items in relaxed.items():
            existing_ids = {i["id"] for i in results.get(cat, [])}
            for item in items:
                if item["id"] not in existing_ids and len(results.get(cat, [])) < limits.get(cat, 2):
                    results.setdefault(cat, []).append(item)
                    existing_ids.add(item["id"])

    return results


def flatten_retrieved(by_category: Dict[str, List[dict]]) -> List[dict]:
    """Flatten a category -> items dict into a single deduplicated list sorted by similarity."""
    seen = set()
    flat: List[dict] = []
    for items in by_category.values():
        for item in items:
            if item["id"] not in seen:
                seen.add(item["id"])
                flat.append(item)
    flat.sort(key=lambda x: x.get("similarity_score", 0.0), reverse=True)
    return flat