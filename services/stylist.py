import os
from typing import Dict, List, Optional, Set
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from services.groq_retry import call_with_groq_retry

load_dotenv()


class OutfitSuggestion(BaseModel):
    outfit_name: str = Field(..., description="Short catchy name for the outfit")
    item_ids: List[int] = Field(
        ...,
        description="Exact database IDs of the wardrobe items used in this outfit",
    )
    reasoning: str = Field(
        ...,
        description="1-2 sentences explaining why these pieces work together for the prompt",
    )


class OutfitPlanResponse(BaseModel):
    query: str
    outfits: List[OutfitSuggestion] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="1 to 3 complete outfits built strictly from the provided closet items",
    )


class SuggestedBuy(BaseModel):
    item_name: str = Field(
        ...,
        description="Generic piece name to consider buying, e.g. 'Beige Tailored Trousers'",
    )
    category: str = Field(
        ...,
        description="e.g. top, bottom, outerwear, shoes, accessory",
    )
    reason: str = Field(
        ...,
        description="1 concise sentence explaining why this fills a gap for the locked item and Vision Board",
    )
    matches_vision_board: bool = Field(
        default=False,
        description="True if this piece aligns directly with the Vision Board's Style DNA or key pieces",
    )


class RemixPlanResponse(BaseModel):
    outfits: List[OutfitSuggestion] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="1 to 3 meaningfully distinct outfits using ONLY provided wardrobe IDs",
    )
    suggested_buys: List[SuggestedBuy] = Field(
        default_factory=list,
        max_length=3,
        description="0 to 3 text-only pieces the user could buy ONLY if the closet lacks strong matches for the occasion or Vision Board",
    )
    note: Optional[str] = Field(
        default=None,
        description="Brief note if fewer distinct outfits could be formed than requested",
    )


class ItemReplacementResponse(BaseModel):
    replacement_item_id: int = Field(
        ...,
        description="Exact database ID of the chosen replacement item from the candidate list",
    )
    reasoning: str = Field(
        ...,
        description="1 sentence explaining why this replacement works with the rest of the outfit",
    )


_llm = ChatGroq(
    model=os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b"),
    temperature=0.3,
    max_retries=0,  # retries handled by shared call_with_groq_retry helper
    api_key=os.getenv("GROQ_API_KEY"),
)

_structured_llm = _llm.with_structured_output(OutfitPlanResponse)
_remix_llm = _llm.with_structured_output(RemixPlanResponse)
_replace_llm = _llm.with_structured_output(ItemReplacementResponse)

_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert personal fashion stylist.
Your job is to assemble 1 to 3 cohesive, wearable outfits using ONLY the wardrobe items provided below.
Rules:
1. ONLY use item IDs that appear in the provided closet list. Never invent items or IDs.
2. Pair compatible categories (e.g., top + bottom + footwear, plus outerwear when relevant).
3. Match the requested occasion, vibe, weather, or formality as closely as possible.
4. Keep reasoning concise and practical.""",
        ),
        (
            "human",
            """User request: {query}

Available wardrobe items from the closet:
{wardrobe_context}

Build the best outfit combinations using strictly these items.""",
        ),
    ]
)

_remix_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert personal fashion stylist specializing in outfit remixing.
Build up to {num_outfits} meaningfully DIFFERENT, wearable outfits using ONLY the provided wardrobe items.

STRICT RULES:
1. ONLY use item IDs from the provided lists. Never invent items, brands, or IDs.
2. EVERY outfit MUST include ALL locked item IDs: {locked_ids}. Never drop or replace a locked item.
3. Never use duplicate item IDs inside the same outfit.
4. Each variation must be meaningfully different (swap major pieces like top/bottom/outerwear/shoes, not just one minor accessory).
5. Respect the user's explicit dislikes: {dislikes}.
6. Match the requested occasion, aesthetic, and instructions.
7. If the wardrobe cannot support {num_outfits} truly distinct outfits, return fewer valid outfits and explain why in `note`.
8. First build the best outfits strictly from the user's real closet. ONLY if the closet lacks strong options for the occasion, aesthetic, or Vision Board Style DNA (or cannot reach {num_outfits} distinct outfits), add 1 to 3 generic text-only items in `suggested_buys`. Never invent wardrobe IDs for them.""",
        ),
        (
            "human",
            """Occasion: {occasion}
Aesthetic: {aesthetic}
Custom instructions: {custom_instructions}
Vision Board Style DNA: {style_dna}

LOCKED items (MUST appear in EVERY outfit):
{locked_context}

Eligible wardrobe items you may pair with the locked items:
{wardrobe_context}

Return up to {num_outfits} distinct outfits.""",
        ),
    ]
)

_replace_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are a personal fashion stylist.
Pick the single BEST replacement item from the candidate list to swap into an existing outfit.
STRICT RULES:
1. Choose ONLY an exact ID from the candidate list.
2. Do NOT choose anything that clashes with the remaining outfit items or user dislikes.
3. Respect the occasion and aesthetic.
4. Keep reasoning to 1 concise sentence.""",
        ),
        (
            "human",
            """Occasion: {occasion}
Aesthetic: {aesthetic}
User dislikes: {dislikes}

Item being replaced (do NOT reuse):
{replaced_item_context}

Remaining items staying in the outfit:
{remaining_context}

Candidate replacement items (pick ONE ID):
{candidates_context}""",
        ),
    ]
)

stylist_chain = _prompt | _structured_llm
remix_chain = _remix_prompt | _remix_llm
replace_chain = _replace_prompt | _replace_llm


def format_wardrobe_context(items: List[dict]) -> str:
    """Turn retrieved DB rows into a clean text block for the LLM."""
    if not items:
        return "None"
    lines = []
    for item in items:
        tags = ", ".join(item.get("aesthetic_tags") or [])
        lines.append(
            f"- ID {item['id']}: {item['item_name']} | "
            f"category={item['category']} | color={item['color_family']} | "
            f"fit={item.get('fit') or 'regular'} | fabric={item.get('fabric') or 'unknown'} | "
            f"formality={item['formality']} | tags=[{tags}] | "
            f"similarity={item.get('similarity_score', 'n/a')}"
        )
    return "\n".join(lines)


def generate_outfits(query: str, candidate_items: List[dict]) -> OutfitPlanResponse:
    """Run the RAG stylist chain on retrieved pgvector items."""
    context = format_wardrobe_context(candidate_items)
    result = call_with_groq_retry(
        lambda: stylist_chain.invoke({"query": query, "wardrobe_context": context})
    )
    valid_ids = {item["id"] for item in candidate_items}
    for outfit in result.outfits:
        outfit.item_ids = list(dict.fromkeys(i for i in outfit.item_ids if i in valid_ids))
    result.query = query
    return result


def generate_remixed_outfits(
    locked_items: List[dict],
    candidate_items: List[dict],
    occasion: str = "everyday",
    aesthetic: str = "any",
    custom_instructions: str = "None",
    style_dna: Optional[dict] = None,
    dislikes: Optional[List[str]] = None,
    number_of_outfits: int = 3,
) -> RemixPlanResponse:
    """Generate 1-3 distinct outfits while strictly enforcing locked item IDs."""
    locked_ids = [item["id"] for item in locked_items]
    locked_id_set: Set[int] = set(locked_ids)
    eligible_pool: Dict[int, dict] = {item["id"]: item for item in candidate_items}
    for item in locked_items:
        eligible_pool[item["id"]] = item

    dna_text = "None"
    if style_dna:
        dna_text = (
            f"Aesthetic={style_dna.get('aesthetic', '')}, "
            f"Palette={style_dna.get('palette', [])}, "
            f"Fits={style_dna.get('fits', [])}, "
            f"Key pieces={style_dna.get('key_pieces', [])}"
        )

    result = call_with_groq_retry(
        lambda: remix_chain.invoke(
            {
                "num_outfits": number_of_outfits,
                "locked_ids": locked_ids,
                "dislikes": ", ".join(dislikes) if dislikes else "None",
                "occasion": occasion or "everyday",
                "aesthetic": aesthetic or "any",
                "custom_instructions": custom_instructions or "None",
                "style_dna": dna_text,
                "locked_context": format_wardrobe_context(locked_items),
                "wardrobe_context": format_wardrobe_context(candidate_items),
            }
        )
    )

    # Strict backend validation: keep valid IDs, enforce locked items, deduplicate outfits
    validated_outfits: List[OutfitSuggestion] = []
    seen_sets: Set[frozenset] = set()

    for outfit in result.outfits:
        cleaned_ids = []
        seen_in_outfit = set()

        # First guarantee every locked item is present
        for lid in locked_ids:
            if lid not in seen_in_outfit:
                cleaned_ids.append(lid)
                seen_in_outfit.add(lid)

        # Then add valid, non-duplicate suggested IDs
        for iid in outfit.item_ids:
            if iid in eligible_pool and iid not in seen_in_outfit:
                cleaned_ids.append(iid)
                seen_in_outfit.add(iid)

        combo_key = frozenset(cleaned_ids)
        if combo_key in seen_sets:
            continue
        # Must contain at least 1 non-locked item if candidates exist
        if candidate_items and len(combo_key - locked_id_set) == 0:
            continue

        seen_sets.add(combo_key)
        outfit.item_ids = cleaned_ids
        validated_outfits.append(outfit)

    note = result.note
    if len(validated_outfits) < number_of_outfits and not note:
        note = (
            f"Only {len(validated_outfits)} distinct valid outfit(s) could be created "
            "from your current eligible wardrobe items."
        )

    return RemixPlanResponse(
        outfits=validated_outfits[:number_of_outfits],
        suggested_buys=result.suggested_buys or [],
        note=note,
    )


def replace_outfit_item(
    replaced_item: dict,
    remaining_items: List[dict],
    candidates: List[dict],
    occasion: str = "everyday",
    aesthetic: str = "any",
    dislikes: Optional[List[str]] = None,
) -> ItemReplacementResponse:
    """Pick the single best compatible replacement item from pre-filtered candidates."""
    valid_ids = {c["id"] for c in candidates}

    result = call_with_groq_retry(
        lambda: replace_chain.invoke(
            {
                "occasion": occasion or "everyday",
                "aesthetic": aesthetic or "any",
                "dislikes": ", ".join(dislikes) if dislikes else "None",
                "replaced_item_context": format_wardrobe_context([replaced_item]),
                "remaining_context": format_wardrobe_context(remaining_items),
                "candidates_context": format_wardrobe_context(candidates),
            }
        )
    )

    if result.replacement_item_id not in valid_ids:
        # Safe deterministic fallback to top candidate if LLM returned an out-of-range ID
        result.replacement_item_id = candidates[0]["id"]

    return result