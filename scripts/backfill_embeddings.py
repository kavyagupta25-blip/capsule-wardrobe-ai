from app.db import get_connection
from services.embedder import embed_item


def backfill():
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags
            FROM wardrobe_items
            WHERE embedding IS NULL
            """
        ).fetchall()

        if not rows:
            print("All wardrobe items already have embeddings!")
            return

        for row in rows:
            vector = embed_item(dict(row))
            vector_str = "[" + ",".join(str(x) for x in vector) + "]"
            conn.execute(
                "UPDATE wardrobe_items SET embedding = %s::vector WHERE id = %s",
                (vector_str, row["id"]),
            )
            print(f"Embedded [{row['id']}] {row['item_name']}")

        conn.commit()
        print(f"Done! Updated {len(rows)} items.")


if __name__ == "__main__":
    backfill()