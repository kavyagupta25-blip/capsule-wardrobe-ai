from langchain_huggingface import HuggingFaceEmbeddings

# Video 12 concept: Free local embedding model (384 dimensions)
_embeddings_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def item_to_text(item: dict) -> str:
    """Turn a wardrobe item dict into a rich descriptive string for embedding."""
    tags = ", ".join(item.get("aesthetic_tags") or [])
    parts = [
        item.get("item_name", ""),
        f"category: {item.get('category', '')}",
        f"color: {item.get('color_family', '')}",
        f"fit: {item.get('fit') or 'regular'}",
        f"fabric: {item.get('fabric') or 'unknown'}",
        f"formality: {item.get('formality', '')}",
        f"style tags: {tags}" if tags else "",
    ]
    return " | ".join(p for p in parts if p)


def embed_text(text: str) -> list[float]:
    """Generate a 384-dim vector embedding for any text query or item."""
    return _embeddings_model.embed_query(text)


def embed_item(item: dict) -> list[float]:
    """Convert a clothing item dictionary directly into its 384-dim vector."""
    return embed_text(item_to_text(item))


if __name__ == "__main__":
    sample = {
        "item_name": "Black Oversized Hoodie",
        "category": "top",
        "color_family": "black",
        "fit": "oversized",
        "fabric": "cotton",
        "formality": "casual",
        "aesthetic_tags": ["streetwear", "minimal"],
    }
    text = item_to_text(sample)
    vector = embed_item(sample)
    print("Text:", text)
    print("Vector length:", len(vector))
    print("First 5 values:", vector[:5])