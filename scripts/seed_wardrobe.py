from app.db import get_connection
from services.embedder import embed_item

SEED_ITEMS = [
    {
        "item_name": "Black Oversized Hoodie",
        "category": "top",
        "color_family": "black",
        "fit": "oversized",
        "fabric": "cotton",
        "formality": "casual",
        "aesthetic_tags": ["streetwear", "minimal"],
    },
    {
        "item_name": "Olive Cargo Pants",
        "category": "bottom",
        "color_family": "olive",
        "fit": "relaxed",
        "fabric": "cotton twill",
        "formality": "casual",
        "aesthetic_tags": ["streetwear", "utility"],
    },
    {
        "item_name": "White Leather Sneakers",
        "category": "footwear",
        "color_family": "white",
        "fit": "regular",
        "fabric": "leather",
        "formality": "casual",
        "aesthetic_tags": ["minimal", "clean"],
    },
    {
        "item_name": "Navy Slim Chinos",
        "category": "bottom",
        "color_family": "navy",
        "fit": "slim",
        "fabric": "cotton",
        "formality": "smart-casual",
        "aesthetic_tags": ["classic", "minimal"],
    },
    {
        "item_name": "Charcoal Tailored Blazer",
        "category": "outerwear",
        "color_family": "charcoal",
        "fit": "slim",
        "fabric": "wool",
        "formality": "formal",
        "aesthetic_tags": ["tailored", "office"],
    },
    {
        "item_name": "Black Derby Shoes",
        "category": "footwear",
        "color_family": "black",
        "fit": "regular",
        "fabric": "leather",
        "formality": "formal",
        "aesthetic_tags": ["classic", "office"],
    },
    {
        "item_name": "Ivory Embroidered Kurta",
        "category": "top",
        "color_family": "ivory",
        "fit": "regular",
        "fabric": "silk blend",
        "formality": "ethnic",
        "aesthetic_tags": ["festive", "traditional"],
    },
    {
        "item_name": "Grey Dry-Fit Joggers",
        "category": "bottom",
        "color_family": "grey",
        "fit": "slim",
        "fabric": "polyester",
        "formality": "gym",
        "aesthetic_tags": ["athleisure", "workout"],
    },
]


def clean_and_seed():
    with get_connection() as conn:
        # 1. Remove duplicate ID 2 (keeps your original Beige Linen Shirt as ID 1)
        removed = conn.execute(
            "DELETE FROM wardrobe_items WHERE id = 2 RETURNING id, item_name"
        ).fetchone()
        if removed:
            print(f"Removed duplicate: [{removed['id']}] {removed['item_name']}")

        # 2. Insert and auto-embed each new item
        sql = """
            INSERT INTO wardrobe_items
                (item_name, category, color_family, fit, fabric, formality, aesthetic_tags, embedding)
            VALUES
                (%s, %s, %s, %s, %s, %s, %s, %s::vector)
            RETURNING id, item_name
        """
        for item in SEED_ITEMS:
            vector = embed_item(item)
            vector_str = "[" + ",".join(str(x) for x in vector) + "]"
            row = conn.execute(
                sql,
                (
                    item["item_name"],
                    item["category"],
                    item["color_family"],
                    item["fit"],
                    item["fabric"],
                    item["formality"],
                    item["aesthetic_tags"],
                    vector_str,
                ),
            ).fetchone()
            print(f"Seeded & embedded [{row['id']}] {row['item_name']}")

        conn.commit()
        total = conn.execute("SELECT COUNT(*) AS total FROM wardrobe_items").fetchone()["total"]
        print(f"Done! Total wardrobe items in DB: {total}")


if __name__ == "__main__":
    clean_and_seed()