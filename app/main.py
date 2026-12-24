from dotenv import load_dotenv
load_dotenv(override=True)

from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import hashlib
import cloudinary.uploader

from app.schemas import ClothingItemCreate, ClothingItemResponse, Category, Formality
from app.db import get_connection
from services.extractor import WardrobeBatchExtract, extract_wardrobe_items
from services.embedder import embed_item, embed_text
from services.stylist import OutfitPlanResponse, generate_outfits
from services.vision_extractor import extract_clothing_from_image

app = FastAPI(title="AI Capsule Wardrobe API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_origin_regex=".*",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    with get_connection() as conn:
        count = conn.execute("SELECT COUNT(*) AS total FROM wardrobe_items").fetchone()["total"]
    return {"status": "ok", "items_count": count}


@app.get("/wardrobe", response_model=List[ClothingItemResponse])
def list_wardrobe(
    category: Optional[Category] = Query(default=None),
    formality: Optional[Formality] = Query(default=None),
):
    query = "SELECT id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags FROM wardrobe_items WHERE TRUE"
    params = []

    if category:
        query += " AND category = %s"
        params.append(category)
    if formality:
        query += " AND formality = %s"
        params.append(formality)

    query += " ORDER BY id DESC"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
    return rows


@app.post("/wardrobe", response_model=ClothingItemResponse, status_code=201)
def add_item(item: ClothingItemCreate):
    vector = embed_item(item.model_dump())
    vector_str = "[" + ",".join(str(x) for x in vector) + "]"

    sql = """
        INSERT INTO wardrobe_items
            (item_name, category, color_family, fit, fabric, formality, aesthetic_tags, embedding)
        VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s::vector)
        RETURNING id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags
    """
    with get_connection() as conn:
        new_item = conn.execute(
            sql,
            (
                item.item_name,
                item.category,
                item.color_family,
                item.fit,
                item.fabric,
                item.formality,
                item.aesthetic_tags,
                vector_str,
            ),
        ).fetchone()
    return new_item


@app.delete("/wardrobe/{item_id}")
def delete_item(item_id: int):
    with get_connection() as conn:
        removed = conn.execute(
            "DELETE FROM wardrobe_items WHERE id = %s RETURNING id, item_name",
            (item_id,),
        ).fetchone()
    if not removed:
        raise HTTPException(status_code=404, detail="Item not found in wardrobe")
    return {"deleted": removed["item_name"], "id": removed["id"]}


class WardrobeIngestRequest(BaseModel):
    raw_text: str = Field(
        ...,
        min_length=3,
        examples=["black oversized hoodie, olive cargos, white sneakers"],
    )


@app.post("/wardrobe/ingest", response_model=WardrobeBatchExtract)
def ingest_wardrobe(payload: WardrobeIngestRequest):
    """Extract clothing items from a raw sentence and return a preview list."""
    try:
        extracted = extract_wardrobe_items(payload.raw_text)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to extract wardrobe items: {exc}",
        )
    if not extracted.items:
        raise HTTPException(
            status_code=400,
            detail="No clothing items could be detected from that text.",
        )
    return extracted


class OutfitRecommendRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        examples=["minimal casual brunch outfit", "streetwear rainy day fit"],
    )
    limit: int = Field(default=5, ge=1, le=20)
    formality: Optional[Formality] = None


class WardrobeSearchMatch(ClothingItemResponse):
    similarity_score: float


@app.post("/outfits/recommend", response_model=List[WardrobeSearchMatch])
def recommend_outfits(payload: OutfitRecommendRequest):
    """Find the most semantically matching wardrobe items using pgvector cosine similarity."""
    query_vector = embed_text(payload.query)
    vector_str = "[" + ",".join(str(x) for x in query_vector) + "]"

    sql = """
        SELECT
            id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags,
            ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS similarity_score
        FROM wardrobe_items
        WHERE embedding IS NOT NULL
    """
    params = [vector_str]

    if payload.formality:
        sql += " AND formality = %s"
        params.append(payload.formality)

    sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
    params.extend([vector_str, payload.limit])

    with get_connection() as conn:
        matches = conn.execute(sql, params).fetchall()
    return matches


class OutfitStyleRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        examples=["casual streetwear coffee run", "smart-casual dinner date"],
    )
    top_k: int = Field(default=6, ge=2, le=15)
    formality: Optional[Formality] = None


@app.post("/outfits/style", response_model=OutfitPlanResponse)
def style_outfits(payload: OutfitStyleRequest):
    """RAG endpoint: retrieve top matching items via pgvector, then assemble outfits with Groq."""
    query_vector = embed_text(payload.query)
    vector_str = "[" + ",".join(str(x) for x in query_vector) + "]"

    sql = """
        SELECT
            id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags,
            ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS similarity_score
        FROM wardrobe_items
        WHERE embedding IS NOT NULL
    """
    params = [vector_str]

    if payload.formality:
        sql += " AND formality = %s"
        params.append(payload.formality)

    sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
    params.extend([vector_str, payload.top_k])

    with get_connection() as conn:
        candidates = conn.execute(sql, params).fetchall()

    if not candidates:
        raise HTTPException(
            status_code=404,
            detail="No matching wardrobe items found for that query.",
        )

    try:
        return generate_outfits(payload.query, [dict(c) for c in candidates])
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to generate outfits: {exc}",
        )


@app.post(
    "/wardrobe/ingest/save",
    response_model=List[ClothingItemResponse],
    status_code=201,
)
def save_ingested_wardrobe(payload: WardrobeBatchExtract):
    """Auto-embed and save an approved batch of clothing items in one request."""
    if not payload.items:
        raise HTTPException(
            status_code=400,
            detail="No clothing items provided to save.",
        )

    sql = """
        INSERT INTO wardrobe_items
            (item_name, category, color_family, fit, fabric, formality, aesthetic_tags, embedding)
        VALUES
            (%s, %s, %s, %s, %s, %s, %s, %s::vector)
        RETURNING id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags
    """

    saved_items = []
    with get_connection() as conn:
        for item in payload.items:
            vector = embed_item(item.model_dump())
            vector_str = "[" + ",".join(str(x) for x in vector) + "]"
            row = conn.execute(
                sql,
                (
                    item.item_name,
                    item.category,
                    item.color_family,
                    item.fit,
                    item.fabric,
                    item.formality,
                    item.aesthetic_tags,
                    vector_str,
                ),
            ).fetchone()
            saved_items.append(row)
        conn.commit()

    return saved_items


@app.put("/wardrobe/{item_id}", response_model=ClothingItemResponse)
def update_item(item_id: int, item: ClothingItemCreate):
    """Update a clothing item and automatically regenerate its 384-dim embedding."""
    vector = embed_item(item.model_dump())
    vector_str = "[" + ",".join(str(x) for x in vector) + "]"

    sql = """
        UPDATE wardrobe_items
        SET item_name = %s,
            category = %s,
            color_family = %s,
            fit = %s,
            fabric = %s,
            formality = %s,
            aesthetic_tags = %s,
            embedding = %s::vector
        WHERE id = %s
        RETURNING id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags
    """
    with get_connection() as conn:
        updated = conn.execute(
            sql,
            (
                item.item_name,
                item.category,
                item.color_family,
                item.fit,
                item.fabric,
                item.formality,
                item.aesthetic_tags,
                vector_str,
                item_id,
            ),
        ).fetchone()
        conn.commit()

    if not updated:
        raise HTTPException(status_code=404, detail="Item not found in wardrobe")
    return updated


class EnrichedOutfitSuggestion(BaseModel):
    outfit_name: str
    reasoning: str
    items: List[ClothingItemResponse]


class EnrichedOutfitPlanResponse(BaseModel):
    query: str
    outfits: List[EnrichedOutfitSuggestion]


@app.post("/outfits/style/enriched", response_model=EnrichedOutfitPlanResponse)
def style_outfits_enriched(payload: OutfitStyleRequest):
    """Same RAG stylist as /outfits/style, but returns full item objects for the UI."""
    query_vector = embed_text(payload.query)
    vector_str = "[" + ",".join(str(x) for x in query_vector) + "]"

    sql = """
        SELECT
            id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags,
            ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS similarity_score
        FROM wardrobe_items
        WHERE embedding IS NOT NULL
    """
    params = [vector_str]

    if payload.formality:
        sql += " AND formality = %s"
        params.append(payload.formality)

    sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
    params.extend([vector_str, payload.top_k])

    with get_connection() as conn:
        candidates = conn.execute(sql, params).fetchall()

    if not candidates:
        raise HTTPException(
            status_code=404,
            detail="No matching wardrobe items found for that query.",
        )

    candidate_dicts = [dict(c) for c in candidates]
    items_by_id = {item["id"]: item for item in candidate_dicts}

    try:
        plan = generate_outfits(payload.query, candidate_dicts)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to generate outfits: {exc}",
        )

    enriched_outfits = [
        EnrichedOutfitSuggestion(
            outfit_name=outfit.outfit_name,
            reasoning=outfit.reasoning,
            items=[items_by_id[i] for i in outfit.item_ids if i in items_by_id],
        )
        for outfit in plan.outfits
    ]

    return EnrichedOutfitPlanResponse(query=plan.query, outfits=enriched_outfits)


@app.post("/wardrobe/bulk-upload")
async def bulk_upload_wardrobe(files: List[UploadFile] = File(...)):
    """Upload multiple photos: check exact SHA-256 duplicates, upload to Cloudinary,
    extract items with Groq Vision, and flag near-duplicates >= 87% BEFORE saving."""
    results = []

    with get_connection() as conn:
        for file in files:
            # 1. Read raw image bytes
            file_bytes = await file.read()

            # 2. Compute SHA-256 hash
            image_hash = hashlib.sha256(file_bytes).hexdigest()

            # 3. Check PostgreSQL for exact duplicate photo
            existing = conn.execute(
                "SELECT id, item_name FROM wardrobe_items WHERE image_hash = %s",
                (image_hash,),
            ).fetchone()

            if existing:
                results.append({
                    "filename": file.filename,
                    "status": "skipped_exact_duplicate",
                    "existing_item": existing["item_name"],
                })
                continue

            # 4. Upload to Cloudinary
            try:
                upload_res = cloudinary.uploader.upload(
                    file_bytes,
                    folder="capsule_wardrobe",
                )
                image_url = upload_res["secure_url"]
            except Exception as exc:
                results.append({
                    "filename": file.filename,
                    "status": "upload_failed",
                    "detail": str(exc),
                })
                continue

            # 5. Extract all visible clothing items via Groq Vision
            try:
                extracted_items = extract_clothing_from_image(image_url)
            except Exception as exc:
                results.append({
                    "filename": file.filename,
                    "status": "vision_extraction_failed",
                    "image_url": image_url,
                    "detail": str(exc),
                })
                continue

            # 6. Check pgvector BEFORE saving; only flag if similarity >= 0.87 (87%)
            enriched_items = []
            for item in extracted_items:
                item_dict = item.model_dump()
                vector = embed_item(item_dict)
                vector_str = "[" + ",".join(str(x) for x in vector) + "]"

                dup = conn.execute(
                    """
                    SELECT id, item_name,
                           ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS similarity
                    FROM wardrobe_items
                    WHERE embedding IS NOT NULL
                      AND category = %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT 1
                    """,
                    (vector_str, item_dict["category"], vector_str),
                ).fetchone()

                if dup and dup["similarity"] >= 0.87:
                    item_dict["duplicate_match"] = {
                        "id": dup["id"],
                        "item_name": dup["item_name"],
                        "similarity": dup["similarity"],
                    }
                else:
                    item_dict["duplicate_match"] = None

                enriched_items.append(item_dict)

            results.append({
                "filename": file.filename,
                "status": "extracted",
                "image_url": image_url,
                "image_hash": image_hash,
                "items_count": len(enriched_items),
                "items": enriched_items,
            })

    return {"processed": len(results), "results": results}


class BulkSaveItem(ClothingItemCreate):
    image_url: Optional[str] = None
    image_hash: Optional[str] = None


class BulkSaveRequest(BaseModel):
    items: List[BulkSaveItem]


@app.post("/wardrobe/bulk-save", status_code=201)
def bulk_save_wardrobe(payload: BulkSaveRequest):
    """Save user-approved preview items to PostgreSQL."""
    if not payload.items:
        raise HTTPException(status_code=400, detail="No items provided to save.")

    saved = []

    with get_connection() as conn:
        for item in payload.items:
            vector = embed_item(item.model_dump())
            vector_str = "[" + ",".join(str(x) for x in vector) + "]"

            row = conn.execute(
                """
                INSERT INTO wardrobe_items
                    (item_name, category, color_family, fit, fabric, formality,
                     aesthetic_tags, embedding, image_url, image_hash)
                VALUES
                    (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s, %s)
                RETURNING id, item_name, category, color_family, fit, fabric, formality,
                          aesthetic_tags, image_url
                """,
                (
                    item.item_name,
                    item.category,
                    item.color_family,
                    item.fit,
                    item.fabric,
                    item.formality,
                    item.aesthetic_tags,
                    vector_str,
                    item.image_url,
                    item.image_hash,
                ),
            ).fetchone()
            saved.append(row)

        conn.commit()

    return {
        "saved_count": len(saved),
        "saved_items": saved,
    }


import json
from typing import Optional, List, Any
from pydantic import BaseModel

# ---------- 1. EDIT ITEM MODEL & ENDPOINT ----------
class WardrobeItemUpdate(BaseModel):
    item_name: Optional[str] = None
    category: Optional[str] = None
    color_family: Optional[str] = None
    fit: Optional[str] = None
    fabric: Optional[str] = None
    formality: Optional[str] = None

@app.patch("/wardrobe/{item_id}")
def update_wardrobe_item(item_id: int, payload: WardrobeItemUpdate):
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT item_name, category, color_family, fit, fabric, formality FROM wardrobe_items WHERE id = %s",
            (item_id,),
        )
        existing = cur.fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Item not found")

        updated_name = payload.item_name if payload.item_name is not None else existing[0]
        updated_cat = payload.category if payload.category is not None else existing[1]
        updated_color = payload.color_family if payload.color_family is not None else existing[2]
        updated_fit = payload.fit if payload.fit is not None else existing[3]
        updated_fabric = payload.fabric if payload.fabric is not None else existing[4]
        updated_formality = payload.formality if payload.formality is not None else existing[5]

        # Re-generate embedding so semantic search & styling stay accurate
        embed_text = f"{updated_name} {updated_cat} {updated_color} {updated_fit or ''} {updated_fabric or ''} {updated_formality}"
        new_embedding = get_embedding(embed_text)

        cur.execute(
            """
            UPDATE wardrobe_items
            SET item_name = %s,
                category = %s,
                color_family = %s,
                fit = %s,
                fabric = %s,
                formality = %s,
                embedding = %s
            WHERE id = %s
            RETURNING id, item_name, category, color_family, fit, fabric, formality, image_url
            """,
            (
                updated_name, updated_cat, updated_color, updated_fit,
                updated_fabric, updated_formality, new_embedding, item_id,
            ),
        )
        row = cur.fetchone()
        conn.commit()
        return {
            "id": row[0],
            "item_name": row[1],
            "category": row[2],
            "color_family": row[3],
            "fit": row[4],
            "fabric": row[5],
            "formality": row[6],
            "image_url": row[7],
        }
    finally:
        cur.close()
        conn.close()


# ---------- 2. SAVE & FAVORITE OUTFITS ----------
class SavedOutfitCreate(BaseModel):
    outfit_name: str
    reasoning: Optional[str] = ""
    query: Optional[str] = ""
    items: List[Any]

@app.post("/outfits/save")
def save_outfit(payload: SavedOutfitCreate):
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            INSERT INTO saved_outfits (outfit_name, reasoning, query, items_json)
            VALUES (%s, %s, %s, %s)
            RETURNING id, outfit_name, reasoning, query, items_json, created_at
            """,
            (
                payload.outfit_name,
                payload.reasoning,
                payload.query,
                json.dumps(payload.items),
            ),
        )
        row = cur.fetchone()
        conn.commit()
        return {
            "id": row[0],
            "outfit_name": row[1],
            "reasoning": row[2],
            "query": row[3],
            "items": row[4],
            "created_at": str(row[5]),
        }
    finally:
        cur.close()
        conn.close()

@app.get("/outfits/saved")
def list_saved_outfits():
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "SELECT id, outfit_name, reasoning, query, items_json, created_at FROM saved_outfits ORDER BY created_at DESC"
        )
        rows = cur.fetchall()
        return [
            {
                "id": r[0],
                "outfit_name": r[1],
                "reasoning": r[2],
                "query": r[3],
                "items": r[4],
                "created_at": str(r[5]),
            }
            for r in rows
        ]
    finally:
        cur.close()
        conn.close()

@app.delete("/outfits/saved/{outfit_id}")
def delete_saved_outfit(outfit_id: int):
    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("DELETE FROM saved_outfits WHERE id = %s", (outfit_id,))
        conn.commit()
        return {"deleted": outfit_id}
    finally:
        cur.close()
        conn.close()