import json
import os
from typing import Any, Dict, List, Optional

from groq import Groq
from pydantic import BaseModel, Field

from services.groq_retry import call_with_groq_retry

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b")
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")


class GapItem(BaseModel):
    item_name: str
    category: str
    why_needed: str
    priority: str = Field(..., description="high, medium, or low")
    suggested_budget_tier: str = Field(..., description="cheap, fair, or expensive")


class GapAnalysisResult(BaseModel):
    board_name: str
    coverage_score: int = Field(..., ge=0, le=100)
    summary: str
    missing_gaps: List[GapItem] = Field(default_factory=list)


class BuyCheckResult(BaseModel):
    verdict: str = Field(..., description="buy, think_twice, or skip")
    dna_match_score: int = Field(..., ge=0, le=100)
    outfits_unlocked: int = Field(..., ge=0)
    reasoning: str
    warnings: List[str] = Field(default_factory=list)


def compute_price_tier(price_inr: Optional[int], profile: Optional[Dict[str, Any]]) -> str:
    if price_inr is None:
        return "unpriced"
    cheap_max = (profile or {}).get("cheap_max") or 500
    fair_max = (profile or {}).get("fair_max") or 1000
    if price_inr <= cheap_max:
        return "cheap"
    if price_inr <= fair_max:
        return "fair"
    return "expensive"


def extract_vision_pieces(image_url: str) -> List[Dict[str, str]]:
    """Lightweight extractor: returns key pieces + vibe from a vision board screenshot."""
    system_prompt = (
        "Identify the key clothing and accessory pieces in this outfit inspiration image "
        "and the overall vibe of each piece. Keep it concise (no brand guesses). "
        "Return ONLY valid JSON:\n"
        '{"pieces": [{"piece": "white minimalist leather sneakers", "vibe": "clean, casual, versatile"}]}'
    )
    completion = call_with_groq_retry(
        lambda: client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "List the key pieces and their vibe."},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                },
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
    )
    data = json.loads(completion.choices[0].message.content)
    return data.get("pieces", [])


def analyze_closet_gaps(
    board_name: str,
    occasion_tag: Optional[str],
    style_dna: Optional[Dict[str, Any]],
    closet_items: List[Dict[str, Any]],
    profile: Optional[Dict[str, Any]] = None,
) -> GapAnalysisResult:
    compact_closet = [
        {
            "name": i["item_name"],
            "category": i["category"],
            "color": i["color_family"],
            "fit": i.get("fit"),
            "formality": i.get("formality"),
        }
        for i in closet_items
    ]
    clean_dna = {k: v for k, v in (style_dna or {}).items() if k != "dislikes"}
    has_dna = bool(clean_dna)

    board_context = (
        f"Vision Board: {board_name} (occasion_tag: {occasion_tag or 'any'})\n"
        f"Style DNA: {json.dumps(clean_dna)}"
        if has_dna
        else "Vision Board: None set (General Everyday Capsule Wardrobe fallback — evaluate balance of tops, bottoms, outerwear/layering, shoes, neutrals, and versatility)."
    )

    prompt = f"""
{board_context}
Budget Profile (INR): {json.dumps({
    "cheap_max": (profile or {}).get("cheap_max", 500),
    "fair_max": (profile or {}).get("fair_max", 1000),
    "expensive_min": (profile or {}).get("expensive_min", 1500),
    "dislikes": (profile or {}).get("dislikes", []),
})}
Existing Closet Items ({len(compact_closet)}): {json.dumps(compact_closet)}
""".strip()

    system_prompt = (
        "You are a brutally honest capsule wardrobe stylist. "
        "Identify the TOP 3 to 5 missing pieces that would unlock the most outfits. "
        "If a Vision Board & Style DNA are provided, compare against that vibe. "
        "If no Vision Board/Style DNA is provided, evaluate purely against a balanced, versatile everyday capsule wardrobe (neutrals, layering, bottom/top balance, shoes). "
        "Do NOT invent or assume any dislikes—only respect the explicit `dislikes` list in Budget Profile (if empty, ignore dislikes). "
        "Return ONLY valid JSON matching:\n"
        "{\n"
        '  "board_name": "name",\n'
        '  "coverage_score": 0-100,\n'
        '  "summary": "1-2 crisp sentences on how well their closet is balanced or matches this vibe",\n'
        '  "missing_gaps": [\n'
        '    {"item_name": "...", "category": "top|bottom|outerwear|shoes|accessory", "why_needed": "...", "priority": "high|medium|low", "suggested_budget_tier": "cheap|fair|expensive"}\n'
        "  ]\n"
        "}"
    )

    completion = call_with_groq_retry(
        lambda: client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
    )
    data = json.loads(completion.choices[0].message.content)
    if not has_dna:
        data["board_name"] = board_name or "General Everyday Capsule"
    return GapAnalysisResult(**data)


def evaluate_purchase(
    candidate: Dict[str, Any],
    price_tier: str,
    similar_closet_items: List[Dict[str, Any]],
    vision_boards: List[Dict[str, Any]],
    profile: Optional[Dict[str, Any]] = None,
    regret_items: Optional[List[Dict[str, Any]]] = None,
) -> BuyCheckResult:
    compact_boards = [
        {
            "name": b["name"],
            "occasion_tag": b.get("occasion_tag"),
            "style_dna": {
                k: v for k, v in (b.get("style_dna") or {}).items()
                if k != "dislikes"
            },
            "vision_notes_and_links": [
                v["note"] or v["source_url"]
                for v in b.get("vision_items", [])
                if v.get("note") or v.get("source_url")
            ],
            "vision_screenshot_pieces": [
                p
                for v in b.get("vision_items", [])
                for p in (v.get("detected_pieces") or [])
            ],
        }
        for b in vision_boards
    ]

    has_vision = any(
        b["style_dna"] or b["vision_notes_and_links"] or b["vision_screenshot_pieces"]
        for b in compact_boards
    )

    vision_section = (
        f"User Vision Boards (Style DNA + notes/links + screenshot pieces): {json.dumps(compact_boards)}"
        if has_vision
        else "User Vision Boards: NONE SET (evaluate purely by duplicate check, closet versatility, budget fit, and explicit dislikes)."
    )

    regret_section = (
        f"Regret / Never-Worn Items (the user bought these impulsively and never wears them): {json.dumps(regret_items)}"
        if regret_items
        else "Regret / Never-Worn Items: None marked yet."
    )

    prompt = f"""
Candidate Purchase: {json.dumps(candidate)}
Price Tier (INR): {price_tier}
User Budget Profile & Explicit Dislikes: {json.dumps({
    "cheap_max": (profile or {}).get("cheap_max", 500),
    "fair_max": (profile or {}).get("fair_max", 1000),
    "expensive_min": (profile or {}).get("expensive_min", 1500),
    "monthly_budget_cap": (profile or {}).get("monthly_budget_cap"),
    "dislikes": (profile or {}).get("dislikes", []),
})}
Closest Existing Closet Items (only >=0.85 similarity): {json.dumps(similar_closet_items)}
{regret_section}
{vision_section}
""".strip()

    system_prompt = (
        "You are a smart, personal wardrobe advisor. Decide whether the user should buy this item by checking:\n"
        "1. DO I ALREADY HAVE SOMETHING LIKE THAT? Never mark an item as a duplicate just for sharing a category. Only penalize as a duplicate if `similar_closet_items` has an item with similarity >= 0.85 AND matching color, silhouette, or style.\n"
        "2. VISION BOARD OR CLOSET FIT: If vision boards have items/style_dna, check `style_dna.key_pieces`, `vision_notes_and_links`, and `vision_screenshot_pieces`. If NO vision board is set, do NOT penalize the item or give a low `dna_match_score`—instead judge it on how well it mixes and matches with the user's closet versatility and briefly note that no vision board was set.\n"
        "3. IS IT IN MY BUDGET? Compare `price_inr` against `cheap_max`, `fair_max`, `expensive_min`, and `monthly_budget_cap`. A `cheap` or `fair` price for a useful non-duplicate piece is a strong `buy`. An `expensive` item is only worth it if it fills a clear gap and unlocks lots of outfits; otherwise lean `think_twice`.\n"
        "4. EXPLICIT USER DISLIKES ONLY: Only check against the `dislikes` list in `User Budget Profile & Explicit Dislikes`. If that list is empty, do NOT invent, infer, or assume any dislikes.\n"
        "5. REGRET / NEVER-WORN ITEMS: Check `Regret / Never-Worn Items`. If the candidate is similar in category, color, fit, fabric, or vibe to any item the user marked as never-worn/regret, explicitly call it out in `warnings` and `reasoning` (e.g., 'You already own [item] which you never wear, so be cautious before buying something similar') and lean toward `think_twice` or `skip`.\n"
        "Return ONLY valid JSON matching:\n"
        "{\n"
        '  "verdict": "buy|think_twice|skip",\n'
        '  "dna_match_score": 0-100,\n'
        '  "outfits_unlocked": integer estimate of new outfits with existing closet,\n'
        '  "reasoning": "2 crisp sentences covering duplicate status, vision-board/closet fit, budget fit, and any regret-item caution.",\n'
        '  "warnings": ["short warning 1", "short warning 2"]\n'
        "}"
    )

    completion = call_with_groq_retry(
        lambda: client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=0.25,
            response_format={"type": "json_object"},
        )
    )
    data = json.loads(completion.choices[0].message.content)
    return BuyCheckResult(**data)