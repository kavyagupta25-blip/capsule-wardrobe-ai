import json
import os
from typing import List, Optional

from groq import Groq
from pydantic import BaseModel, Field

from services.groq_retry import call_with_groq_retry
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


class StyleDNAResult(BaseModel):
    aesthetic: str = Field(..., description="Core vibe/aesthetic in 2-5 words")
    palette: List[str] = Field(default_factory=list, description="Main color tones")
    fits: List[str] = Field(default_factory=list, description="Preferred silhouettes/fits")
    key_pieces: List[str] = Field(default_factory=list, description="Signature garments spotted")
    dislikes: List[str] = Field(default_factory=list, description="Always empty; only user-typed dislikes are used")
    summary: str = Field(..., description="1-2 sentence style DNA summary")


def summarize_style_dna(
    board_name: str,
    board_description: str,
    notes: List[str],
    links: List[str],
    image_urls: List[str],
    global_dislikes: Optional[List[str]] = None,
) -> StyleDNAResult:
    """Analyze a vision board's text notes, links, and inspo images into structured Style DNA."""
    text_context = f"""
Vision Board Name: {board_name}
Description: {board_description or "None"}
Notes: {notes if notes else "None"}
Reference Links: {links if links else "None"}
Number of Inspiration Images: {len(image_urls)}
""".strip()

    system_prompt = (
        "You are a concise, opinionated personal stylist. "
        "Analyze the user's occasion vision board and return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "aesthetic": "2-5 word core aesthetic",\n'
        '  "palette": ["color1", "color2", "color3"],\n'
        '  "fits": ["fit1", "fit2"],\n'
        '  "key_pieces": ["piece1", "piece2", "piece3"],\n'
        '  "summary": "1-2 crisp sentences describing the exact vibe for this occasion."\n'
        "}\n"
        "Do NOT infer, guess, or generate any dislikes. Only summarize the aesthetic, palette, fits, and key pieces present in the board. "
        "Do not wrap the JSON in markdown fences or extra text."
    )

    if image_urls:
        user_content = [{"type": "text", "text": text_context}]
        for url in image_urls[:3]:  # cap at 3 images (qwen3.8-27b per-request max)
            user_content.append({"type": "image_url", "image_url": {"url": url}})
        model_name = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
    else:
        user_content = text_context
        model_name = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b")

    completion = call_with_groq_retry(
        lambda: client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            temperature=0.3,
            response_format={"type": "json_object"},
        )
    )

    raw_json = completion.choices[0].message.content
    data = json.loads(raw_json)
    data["dislikes"] = []  # Never let AI invent dislikes
    return StyleDNAResult(**data)