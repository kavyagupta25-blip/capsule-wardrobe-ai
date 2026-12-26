import json
from typing import Any, Dict, List, Optional
import numpy as np

# How strongly each feedback action nudges the preference profile
ACTION_WEIGHTS: Dict[str, float] = {
    "worn": 1.5,     # strongest implicit positive signal
    "like": 1.0,     # explicit positive signal
    "save": 0.8,     # strong intent signal
    "replace": -0.5, # mild negative signal (only for the replaced item if provided)
    "dislike": -1.0, # explicit negative signal
}


def _norm(val: Optional[str]) -> str:
    return (val or "").strip().lower()


def _parse_pg_vector(raw: Any) -> Optional[np.ndarray]:
    """Parse a pgvector column returned as string '[0.1,0.2,...]' or list into float32 numpy array."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple, np.ndarray)):
        return np.asarray(raw, dtype=np.float32)
    if isinstance(raw, str):
        s = raw.strip().strip("[]")
        if not s:
            return None
        return np.fromstring(s, sep=",", dtype=np.float32)
    return None


def _vector_to_pg_str(vec: Optional[np.ndarray]) -> Optional[str]:
    if vec is None:
        return None
    return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"


def _normalize_weight_dict(raw_scores: Dict[str, float]) -> Dict[str, float]:
    """Squash accumulated attribute scores smoothly into [-1.0, 1.0] using tanh."""
    return {k: round(float(np.tanh(v / 3.0)), 4) for k, v in raw_scores.items() if abs(v) > 1e-6}


def recompute_preference_profile(conn, user_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Recompute the user's lightweight preference profile from all rows in `outfit_feedback`.
    Updates `user_preference_profiles` and returns the profile dict.
    """
    if user_id is None:
        feedback_rows = conn.execute(
            """
            SELECT garment_ids, action, replaced_item_id
            FROM outfit_feedback
            WHERE user_id IS NULL
            ORDER BY created_at ASC
            """
        ).fetchall()
    else:
        feedback_rows = conn.execute(
            """
            SELECT garment_ids, action, replaced_item_id
            FROM outfit_feedback
            WHERE user_id = %s
            ORDER BY created_at ASC
            """,
            (user_id,),
        ).fetchall()

    if not feedback_rows:
        return {
            "user_id": user_id,
            "color_weights": {},
            "tag_weights": {},
            "fit_weights": {},
            "positive_centroid": None,
            "negative_centroid": None,
            "feedback_count": 0,
        }

    # Gather all referenced garment IDs in one query
    all_ids = set()
    for row in feedback_rows:
        for gid in (row["garment_ids"] or []):
            all_ids.add(gid)
        if row["replaced_item_id"] is not None:
            all_ids.add(row["replaced_item_id"])

    items_by_id: Dict[int, dict] = {}
    if all_ids:
        item_rows = conn.execute(
            """
            SELECT id, color_family, fit, aesthetic_tags, embedding::text AS embedding_text
            FROM wardrobe_items
            WHERE id = ANY(%s)
            """,
            (list(all_ids),),
        ).fetchall()
        for ir in item_rows:
            items_by_id[ir["id"]] = dict(ir)

    color_raw: Dict[str, float] = {}
    tag_raw: Dict[str, float] = {}
    fit_raw: Dict[str, float] = {}
    pos_vecs: List[np.ndarray] = []
    neg_vecs: List[np.ndarray] = []

    for row in feedback_rows:
        action = _norm(row["action"])
        weight = ACTION_WEIGHTS.get(action, 0.0)
        if weight == 0.0:
            continue

        # For 'replace', penalize only the replaced garment if specified
        target_ids = (
            [row["replaced_item_id"]]
            if action == "replace" and row["replaced_item_id"] is not None
            else (row["garment_ids"] or [])
        )

        for gid in target_ids:
            item = items_by_id.get(gid)
            if not item:
                continue

            c = _norm(item.get("color_family"))
            if c:
                color_raw[c] = color_raw.get(c, 0.0) + weight

            f = _norm(item.get("fit"))
            if f:
                fit_raw[f] = fit_raw.get(f, 0.0) + weight

            for t in (item.get("aesthetic_tags") or []):
                tn = _norm(t)
                if tn:
                    tag_raw[tn] = tag_raw.get(tn, 0.0) + weight

            vec = _parse_pg_vector(item.get("embedding_text"))
            if vec is not None and vec.shape[0] == 384:
                if weight > 0:
                    pos_vecs.append(vec * weight)
                else:
                    neg_vecs.append(vec * abs(weight))

    color_weights = _normalize_weight_dict(color_raw)
    tag_weights = _normalize_weight_dict(tag_raw)
    fit_weights = _normalize_weight_dict(fit_raw)

    pos_centroid = np.mean(pos_vecs, axis=0) if pos_vecs else None
    neg_centroid = np.mean(neg_vecs, axis=0) if neg_vecs else None

    pos_str = _vector_to_pg_str(pos_centroid)
    neg_str = _vector_to_pg_str(neg_centroid)
    feedback_count = len(feedback_rows)

    # Upsert into user_preference_profiles (handles user_id IS NULL cleanly)
    if user_id is None:
        existing = conn.execute(
            "SELECT id FROM user_preference_profiles WHERE user_id IS NULL LIMIT 1"
        ).fetchone()
    else:
        existing = conn.execute(
            "SELECT id FROM user_preference_profiles WHERE user_id = %s LIMIT 1",
            (user_id,),
        ).fetchone()

    if existing:
        conn.execute(
            """
            UPDATE user_preference_profiles
            SET color_weights = %s::jsonb,
                tag_weights = %s::jsonb,
                fit_weights = %s::jsonb,
                positive_centroid = %s::vector,
                negative_centroid = %s::vector,
                feedback_count = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = %s
            """,
            (
                json.dumps(color_weights),
                json.dumps(tag_weights),
                json.dumps(fit_weights),
                pos_str,
                neg_str,
                feedback_count,
                existing["id"],
            ),
        )
    else:
        conn.execute(
            """
            INSERT INTO user_preference_profiles
                (user_id, color_weights, tag_weights, fit_weights,
                 positive_centroid, negative_centroid, feedback_count)
            VALUES (%s, %s::jsonb, %s::jsonb, %s::jsonb, %s::vector, %s::vector, %s)
            """,
            (
                user_id,
                json.dumps(color_weights),
                json.dumps(tag_weights),
                json.dumps(fit_weights),
                pos_str,
                neg_str,
                feedback_count,
            ),
        )

    return {
        "user_id": user_id,
        "color_weights": color_weights,
        "tag_weights": tag_weights,
        "fit_weights": fit_weights,
        "feedback_count": feedback_count,
    }


def get_preference_profile(conn, user_id: Optional[int] = None) -> Dict[str, Any]:
    """Load the user's learned preference profile, returning an empty cold-start dict if none exists."""
    if user_id is None:
        row = conn.execute(
            """
            SELECT user_id, color_weights, tag_weights, fit_weights, feedback_count, updated_at
            FROM user_preference_profiles
            WHERE user_id IS NULL
            LIMIT 1
            """
        ).fetchone()
    else:
        row = conn.execute(
            """
            SELECT user_id, color_weights, tag_weights, fit_weights, feedback_count, updated_at
            FROM user_preference_profiles
            WHERE user_id = %s
            LIMIT 1
            """,
            (user_id,),
        ).fetchone()

    if not row:
        return {
            "user_id": user_id,
            "color_weights": {},
            "tag_weights": {},
            "fit_weights": {},
            "feedback_count": 0,
            "updated_at": None,
        }

    return {
        "user_id": row["user_id"],
        "color_weights": row["color_weights"] or {},
        "tag_weights": row["tag_weights"] or {},
        "fit_weights": row["fit_weights"] or {},
        "feedback_count": row["feedback_count"] or 0,
        "updated_at": str(row["updated_at"]) if row["updated_at"] else None,
    }


def log_feedback(
    conn,
    garment_ids: List[int],
    action: str,
    context_query: str = "",
    outfit_id: Optional[int] = None,
    replaced_item_id: Optional[int] = None,
    user_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Insert a feedback event and immediately update the learned preference profile."""
    row = conn.execute(
        """
        INSERT INTO outfit_feedback
            (user_id, outfit_id, garment_ids, action, context_query, replaced_item_id)
        VALUES (%s, %s, %s, %s, %s, %s)
        RETURNING id, user_id, outfit_id, garment_ids, action, context_query, replaced_item_id, created_at
        """,
        (user_id, outfit_id, garment_ids, _norm(action), context_query or "", replaced_item_id),
    ).fetchone()

    updated_profile = recompute_preference_profile(conn, user_id=user_id)
    conn.commit()

    return {
        "feedback": {
            "id": row["id"],
            "user_id": row["user_id"],
            "outfit_id": row["outfit_id"],
            "garment_ids": row["garment_ids"],
            "action": row["action"],
            "context_query": row["context_query"],
            "replaced_item_id": row["replaced_item_id"],
            "created_at": str(row["created_at"]),
        },
        "preference_profile": updated_profile,
    }