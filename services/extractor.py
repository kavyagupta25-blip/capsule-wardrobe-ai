import os
from typing import List

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from app.schemas import ClothingItemCreate

load_dotenv()


# Video 5 concept: Wrapper Pydantic schema for batch extraction
class WardrobeBatchExtract(BaseModel):
    items: List[ClothingItemCreate] = Field(
        ...,
        description="List of distinct clothing items extracted from the user's text.",
    )


# Video 3 concept: Chat Model wrapper (Groq fast/cheap model for text extraction)
llm = ChatGroq(
    model=os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b"),
    temperature=0,
    max_retries=2,
)

# Video 5 concept: Bind Pydantic schema directly to the LLM
structured_llm = llm.with_structured_output(WardrobeBatchExtract)

# Video 4 concept: ChatPromptTemplate separating system rules from user input
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a fashion cataloging assistant. Extract every distinct clothing "
            "item from the user's closet description and tag each field accurately.\n"
            "- Infer reasonable defaults for missing attributes (e.g., fabric='cotton' "
            "for a standard hoodie, fit='regular' if unspecified).\n"
            "- Allowed categories: top, bottom, outerwear, shoes, accessory.\n"
            "- Allowed formality: casual, smart-casual, formal, ethnic, gym.\n"
            "- aesthetic_tags should be 1 to 3 concise lowercase style tags "
            "(e.g., ['streetwear', 'minimal']).",
        ),
        ("human", "Closet dump: {raw_text}"),
    ]
)

# Video 7 concept: LCEL Chain connecting Prompt -> Structured LLM
extraction_chain = prompt | structured_llm


def extract_wardrobe_items(raw_text: str) -> WardrobeBatchExtract:
    """Turn a messy closet sentence into a validated WardrobeBatchExtract object."""
    if not raw_text or not raw_text.strip():
        return WardrobeBatchExtract(items=[])

    try:
        return extraction_chain.invoke({"raw_text": raw_text.strip()})
    except Exception:
        return extraction_chain.invoke({"raw_text": raw_text.strip()})


if __name__ == "__main__":
    sample = "black oversized hoodie, olive cargos, white sneakers"
    result = extract_wardrobe_items(sample)
    print(result.model_dump_json(indent=2))