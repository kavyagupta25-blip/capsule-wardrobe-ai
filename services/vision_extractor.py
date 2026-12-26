import os
import json
from typing import List
from groq import Groq
from app.schemas import ClothingItemCreate
from services.groq_retry import call_with_groq_retry

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")


def extract_clothing_from_image(image_url: str) -> List[ClothingItemCreate]:
    """Send a Cloudinary image URL to Groq Vision and extract ALL visible clothing items."""
    prompt = (
        "Analyze ALL visible clothing items, footwear, and accessories in this image "
        "(e.g., jumper/sweater, jacket, jeans, shoes, bag, etc.). "
        "Return ONLY a valid JSON object with a single key \"items\" containing a list of objects. "
        "Each object in \"items\" must have these exact keys:\n"
        "- item_name (short descriptive name, e.g. 'Black Oversized Hoodie')\n"
        "- category (must be EXACTLY one of: 'top', 'bottom', 'outerwear', 'shoes', 'accessory')\n"
        "- color_family (e.g. 'black', 'white', 'navy', 'olive', 'beige')\n"
        "- fit (must be EXACTLY one of: 'slim', 'regular', 'relaxed', 'oversized')\n"
        "- fabric (e.g. 'cotton', 'denim', 'linen', 'leather', 'polyester')\n"
        "- formality (must be EXACTLY one of: 'casual', 'smart-casual', 'formal', 'ethnic', 'gym')\n"
        "- aesthetic_tags (list of 2-4 lowercase tags like ['minimal', 'streetwear'])\n"
        "Use lowercase for category, fit, and formality. Do not include markdown code fences or extra text."
    )

    completion = call_with_groq_retry(
        lambda: client.chat.completions.create(
            model=VISION_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
    )

    raw_json = completion.choices[0].message.content
    data = json.loads(raw_json)
    raw_items = data if isinstance(data, list) else data.get("items", [])

    validated_items = []
    for item in raw_items:
        for key in ("category", "fit", "formality"):
            if key in item and isinstance(item[key], str):
                item[key] = item[key].strip().lower()
        validated_items.append(ClothingItemCreate(**item))

    return validated_items