import os
from typing import List
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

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


_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3,
    max_retries=2,
    api_key=os.getenv("GROQ_API_KEY"),
)

_structured_llm = _llm.with_structured_output(OutfitPlanResponse)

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

stylist_chain = _prompt | _structured_llm


def format_wardrobe_context(items: List[dict]) -> str:
    """Turn retrieved DB rows into a clean text block for the LLM."""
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
    result = stylist_chain.invoke({"query": query, "wardrobe_context": context})
    # Safety check: keep only IDs that actually existed in candidate_items
    valid_ids = {item["id"] for item in candidate_items}
    for outfit in result.outfits:
        outfit.item_ids = [i for i in outfit.item_ids if i in valid_ids]
    result.query = query
    return result