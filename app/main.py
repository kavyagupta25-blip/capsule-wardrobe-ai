from dotenv import load_dotenv
load_dotenv(override=True)

import json
import hashlib
from typing import Any, Dict, List, Literal, Optional

import cloudinary.uploader
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from groq import RateLimitError
from pydantic import BaseModel, Field

from app.db import get_connection
from app.schemas import Category, ClothingItemCreate, ClothingItemResponse, Formality
from services.embedder import embed_item, embed_text
from services.retriever import (
    DEFAULT_CATEGORY_LIMITS,
    flatten_retrieved,
    retrieve_by_category,
)
from services.personalization import get_preference_profile, log_feedback
from services.extractor import WardrobeBatchExtract, extract_wardrobe_items
from services.gap_analysis import (
    analyze_closet_gaps,
    compute_price_tier,
    evaluate_purchase,
    extract_vision_pieces,
)
from services.style_dna import summarize_style_dna
from services.recommender import DEFAULT_WEIGHTS, rank_outfits
from services.stylist import (
    OutfitPlanResponse,
    SuggestedBuy,
    generate_outfits,
    generate_remixed_outfits,
    replace_outfit_item,
)
from services.vision_extractor import extract_clothing_from_image

app = FastAPI(title="AI Capsule Wardrobe API", version="0.2.0")


@app.exception_handler(RateLimitError)
async def groq_rate_limit_handler(request: Request, exc: RateLimitError):
    retry_after = None
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "headers", None):
        retry_after = response.headers.get("retry-after")

    headers = {"Retry-After": str(retry_after)} if retry_after else {}
    return JSONResponse(
        status_code=429,
        headers=headers,
        content={
            "detail": (
                f"AI limit reached right now. Please wait ~{retry_after}s and try again."
                if retry_after
                else "AI limit reached right now. Please wait a minute and try again."
            )
        },
    )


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
    query = (
        "SELECT id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url "
        "FROM wardrobe_items WHERE TRUE"
    )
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
        RETURNING id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url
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
    query_vector = embed_text(payload.query)
    vector_str = "[" + ",".join(str(x) for x in query_vector) + "]"

    sql = """
        SELECT
            id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url,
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
    color_family: Optional[str] = None
    season: Optional[str] = None


@app.post("/outfits/style", response_model=OutfitPlanResponse)
def style_outfits(payload: OutfitStyleRequest):
    with get_connection() as conn:
        by_category = retrieve_by_category(
            conn=conn,
            query=payload.query,
            category_limits=DEFAULT_CATEGORY_LIMITS,
            formality=payload.formality,
            color_family=payload.color_family,
            season=payload.season,
        )
    candidates = flatten_retrieved(by_category)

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
        RETURNING id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url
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
        RETURNING id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url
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
    with get_connection() as conn:
        by_category = retrieve_by_category(
            conn=conn,
            query=payload.query,
            category_limits=DEFAULT_CATEGORY_LIMITS,
            formality=payload.formality,
            color_family=payload.color_family,
            season=payload.season,
        )
    candidate_dicts = flatten_retrieved(by_category)

    if not candidate_dicts:
        raise HTTPException(
            status_code=404,
            detail="No matching wardrobe items found for that query.",
        )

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
    results = []

    with get_connection() as conn:
        for file in files:
            file_bytes = await file.read()
            image_hash = hashlib.sha256(file_bytes).hexdigest()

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


# ---------- EDIT ITEM MODEL & ENDPOINT (PATCH) ----------
class WardrobeItemUpdate(BaseModel):
    item_name: Optional[str] = None
    category: Optional[str] = None
    color_family: Optional[str] = None
    fit: Optional[str] = None
    fabric: Optional[str] = None
    formality: Optional[str] = None


@app.patch("/wardrobe/{item_id}")
def update_wardrobe_item(item_id: int, payload: WardrobeItemUpdate):
    with get_connection() as conn:
        existing = conn.execute(
            """
            SELECT item_name, category, color_family, fit, fabric, formality, aesthetic_tags
            FROM wardrobe_items
            WHERE id = %s
            """,
            (item_id,),
        ).fetchone()

        if not existing:
            raise HTTPException(status_code=404, detail="Item not found")

        updated_item = {
            "item_name": payload.item_name if payload.item_name is not None else existing["item_name"],
            "category": payload.category if payload.category is not None else existing["category"],
            "color_family": payload.color_family if payload.color_family is not None else existing["color_family"],
            "fit": payload.fit if payload.fit is not None else existing["fit"],
            "fabric": payload.fabric if payload.fabric is not None else existing["fabric"],
            "formality": payload.formality if payload.formality is not None else existing["formality"],
            "aesthetic_tags": existing["aesthetic_tags"] or [],
        }

        vector = embed_item(updated_item)
        vector_str = "[" + ",".join(str(x) for x in vector) + "]"

        row = conn.execute(
            """
            UPDATE wardrobe_items
            SET item_name = %s,
                category = %s,
                color_family = %s,
                fit = %s,
                fabric = %s,
                formality = %s,
                embedding = %s::vector
            WHERE id = %s
            RETURNING id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url
            """,
            (
                updated_item["item_name"],
                updated_item["category"],
                updated_item["color_family"],
                updated_item["fit"],
                updated_item["fabric"],
                updated_item["formality"],
                vector_str,
                item_id,
            ),
        ).fetchone()
        conn.commit()

    return row


# ---------- SAVE & FAVORITE OUTFITS ----------
class SavedOutfitCreate(BaseModel):
    outfit_name: str
    reasoning: Optional[str] = ""
    query: Optional[str] = ""
    items: List[Any]


@app.post("/outfits/save", status_code=201)
def save_outfit(payload: SavedOutfitCreate):
    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO saved_outfits (outfit_name, reasoning, query, items_json)
            VALUES (%s, %s, %s, %s::jsonb)
            RETURNING id, outfit_name, reasoning, query, items_json, created_at
            """,
            (
                payload.outfit_name,
                payload.reasoning,
                payload.query,
                json.dumps(payload.items),
            ),
        ).fetchone()
        conn.commit()

    return {
        "id": row["id"],
        "outfit_name": row["outfit_name"],
        "reasoning": row["reasoning"],
        "query": row["query"],
        "items": row["items_json"],
        "created_at": str(row["created_at"]),
    }


@app.get("/outfits/saved")
def list_saved_outfits():
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, outfit_name, reasoning, query, items_json, created_at
            FROM saved_outfits
            ORDER BY created_at DESC
            """
        ).fetchall()

    return [
        {
            "id": r["id"],
            "outfit_name": r["outfit_name"],
            "reasoning": r["reasoning"],
            "query": r["query"],
            "items": r["items_json"],
            "created_at": str(r["created_at"]),
        }
        for r in rows
    ]


@app.delete("/outfits/saved/{outfit_id}")
def delete_saved_outfit(outfit_id: int):
    with get_connection() as conn:
        deleted = conn.execute(
            "DELETE FROM saved_outfits WHERE id = %s RETURNING id",
            (outfit_id,),
        ).fetchone()
        conn.commit()

    if not deleted:
        raise HTTPException(status_code=404, detail="Saved outfit not found")
    return {"deleted": outfit_id}


# ---------- WEEK 3: STYLE & BUDGET PROFILE ----------
class StyleProfileUpdate(BaseModel):
    currency: Optional[str] = "INR"
    cheap_max: Optional[int] = None
    fair_max: Optional[int] = None
    expensive_min: Optional[int] = None
    monthly_budget_cap: Optional[int] = None
    dislikes: Optional[List[str]] = None


@app.get("/profile/style")
def get_style_profile():
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, currency, cheap_max, fair_max, expensive_min,
                   monthly_budget_cap, dislikes, updated_at
            FROM user_style_profile
            ORDER BY id ASC
            LIMIT 1
            """
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Style profile not found")
    row["updated_at"] = str(row["updated_at"])
    return row


@app.patch("/profile/style")
def update_style_profile(payload: StyleProfileUpdate):
    with get_connection() as conn:
        existing = conn.execute(
            "SELECT * FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Style profile not found")

        row = conn.execute(
            """
            UPDATE user_style_profile
            SET currency = %s,
                cheap_max = %s,
                fair_max = %s,
                expensive_min = %s,
                monthly_budget_cap = %s,
                dislikes = %s,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = %s
            RETURNING id, currency, cheap_max, fair_max, expensive_min,
                      monthly_budget_cap, dislikes, updated_at
            """,
            (
                payload.currency if payload.currency is not None else existing["currency"],
                payload.cheap_max if payload.cheap_max is not None else existing["cheap_max"],
                payload.fair_max if payload.fair_max is not None else existing["fair_max"],
                payload.expensive_min if payload.expensive_min is not None else existing["expensive_min"],
                payload.monthly_budget_cap if payload.monthly_budget_cap is not None else existing["monthly_budget_cap"],
                payload.dislikes if payload.dislikes is not None else existing["dislikes"],
                existing["id"],
            ),
        ).fetchone()
        conn.commit()
    row["updated_at"] = str(row["updated_at"])
    return row


# ---------- WEEK 3: OCCASION VISION BOARDS ----------
class VisionBoardCreate(BaseModel):
    name: str = Field(..., min_length=2, examples=["College", "Beach Vacation", "Dinner / Going Out"])
    occasion_tag: Optional[str] = None
    description: Optional[str] = ""


@app.post("/vision-boards", status_code=201)
def create_vision_board(payload: VisionBoardCreate):
    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO vision_boards (name, occasion_tag, description)
            VALUES (%s, %s, %s)
            RETURNING id, name, occasion_tag, description, style_dna, created_at
            """,
            (payload.name, payload.occasion_tag, payload.description),
        ).fetchone()
        conn.commit()
    row["created_at"] = str(row["created_at"])
    row["items"] = []
    return row


@app.get("/vision-boards")
def list_vision_boards():
    with get_connection() as conn:
        boards = conn.execute(
            """
            SELECT id, name, occasion_tag, description, style_dna, created_at
            FROM vision_boards
            ORDER BY created_at DESC
            """
        ).fetchall()

        for board in boards:
            board["created_at"] = str(board["created_at"])
            items = conn.execute(
                """
                SELECT id, board_id, item_type, image_url, source_url, note, detected_pieces, created_at
                FROM vision_items
                WHERE board_id = %s
                ORDER BY created_at DESC
                """,
                (board["id"],),
            ).fetchall()
            for item in items:
                item["created_at"] = str(item["created_at"])
            board["items"] = items

    return boards


@app.delete("/vision-boards/{board_id}")
def delete_vision_board(board_id: int):
    with get_connection() as conn:
        deleted = conn.execute(
            "DELETE FROM vision_boards WHERE id = %s RETURNING id",
            (board_id,),
        ).fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Vision board not found")
    return {"deleted": board_id}


# ---------- WEEK 3: VISION BOARD ITEMS (LINKS, NOTES, SCREENSHOTS) ----------
class VisionItemCreate(BaseModel):
    item_type: str = Field(default="note", examples=["link", "note", "image"])
    image_url: Optional[str] = None
    source_url: Optional[str] = None
    note: Optional[str] = None


@app.post("/vision-boards/{board_id}/items", status_code=201)
def add_vision_item(board_id: int, payload: VisionItemCreate):
    with get_connection() as conn:
        exists = conn.execute("SELECT id FROM vision_boards WHERE id = %s", (board_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Vision board not found")

        row = conn.execute(
            """
            INSERT INTO vision_items (board_id, item_type, image_url, source_url, note)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, board_id, item_type, image_url, source_url, note, detected_pieces, created_at
            """,
            (board_id, payload.item_type, payload.image_url, payload.source_url, payload.note),
        ).fetchone()
        conn.commit()
    row["created_at"] = str(row["created_at"])
    return row


@app.post("/vision-boards/{board_id}/upload", status_code=201)
async def upload_vision_screenshot(board_id: int, file: UploadFile = File(...)):
    """Upload a Pinterest screenshot to Cloudinary, extract key pieces + vibe, and save to a board."""
    with get_connection() as conn:
        exists = conn.execute("SELECT id FROM vision_boards WHERE id = %s", (board_id,)).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Vision board not found")

    file_bytes = await file.read()
    try:
        upload_res = cloudinary.uploader.upload(file_bytes, folder="capsule_wardrobe_vision")
        image_url = upload_res["secure_url"]
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Image upload failed: {exc}")

    try:
        detected_pieces = extract_vision_pieces(image_url)
    except Exception:
        detected_pieces = []

    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO vision_items (board_id, item_type, image_url, detected_pieces)
            VALUES (%s, 'image', %s, %s::jsonb)
            RETURNING id, board_id, item_type, image_url, source_url, note, detected_pieces, created_at
            """,
            (board_id, image_url, json.dumps(detected_pieces)),
        ).fetchone()
        conn.commit()
    row["created_at"] = str(row["created_at"])
    return row


@app.delete("/vision-items/{item_id}")
def delete_vision_item(item_id: int):
    with get_connection() as conn:
        deleted = conn.execute(
            "DELETE FROM vision_items WHERE id = %s RETURNING id",
            (item_id,),
        ).fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Vision item not found")
    return {"deleted": item_id}


@app.post("/vision-boards/{board_id}/summarize-dna")
def generate_board_style_dna(board_id: int):
    with get_connection() as conn:
        board = conn.execute(
            "SELECT id, name, description FROM vision_boards WHERE id = %s",
            (board_id,),
        ).fetchone()
        if not board:
            raise HTTPException(status_code=404, detail="Vision board not found")

        items = conn.execute(
            "SELECT item_type, image_url, source_url, note FROM vision_items WHERE board_id = %s",
            (board_id,),
        ).fetchall()

        profile = conn.execute(
            "SELECT dislikes FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()

    notes = [i["note"] for i in items if i["note"]]
    links = [i["source_url"] for i in items if i["source_url"]]
    image_urls = [i["image_url"] for i in items if i["image_url"]]
    global_dislikes = profile["dislikes"] if profile and profile["dislikes"] else []

    if not notes and not links and not image_urls and not board["description"]:
        raise HTTPException(
            status_code=400,
            detail="Add at least one note, link, or screenshot to this board before summarizing Style DNA.",
        )

    try:
        dna = summarize_style_dna(
            board_name=board["name"],
            board_description=board["description"] or "",
            notes=notes,
            links=links,
            image_urls=image_urls,
            global_dislikes=global_dislikes,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to generate Style DNA: {exc}",
        )

    dna_dict = dna.model_dump()
    dna_dict["dislikes"] = []
    with get_connection() as conn:
        conn.execute(
            "UPDATE vision_boards SET style_dna = %s::jsonb WHERE id = %s",
            (json.dumps(dna_dict), board_id),
        )
        conn.commit()

    return {"board_id": board_id, "board_name": board["name"], "style_dna": dna_dict}


# ---------- WEEK 5: WISHLIST, GAP ANALYSIS & "SHOULD I BUY THIS?" ----------
class WishlistItemCreate(BaseModel):
    item_name: str
    category: str
    color_family: Optional[str] = "neutral"
    fit: Optional[str] = "regular"
    price_inr: Optional[int] = None
    source_url: Optional[str] = None
    image_url: Optional[str] = None
    board_id: Optional[int] = None
    verdict: Optional[str] = None
    ai_notes: Optional[str] = None


@app.get("/wishlist")
def list_wishlist():
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM wishlist_items ORDER BY created_at DESC"
        ).fetchall()
    for r in rows:
        r["created_at"] = str(r["created_at"])
    return rows


@app.post("/wishlist", status_code=201)
def add_wishlist_item(payload: WishlistItemCreate):
    with get_connection() as conn:
        profile = conn.execute(
            "SELECT cheap_max, fair_max, expensive_min FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()
        tier = compute_price_tier(payload.price_inr, dict(profile) if profile else None)
        row = conn.execute(
            """
            INSERT INTO wishlist_items
                (item_name, category, color_family, fit, price_inr, price_tier,
                 source_url, image_url, board_id, verdict, ai_notes)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING *
            """,
            (
                payload.item_name, payload.category, payload.color_family, payload.fit,
                payload.price_inr, tier, payload.source_url, payload.image_url,
                payload.board_id, payload.verdict, payload.ai_notes,
            ),
        ).fetchone()
        conn.commit()
    row["created_at"] = str(row["created_at"])
    return row


@app.delete("/wishlist/{item_id}")
def delete_wishlist_item(item_id: int):
    with get_connection() as conn:
        deleted = conn.execute(
            "DELETE FROM wishlist_items WHERE id = %s RETURNING id",
            (item_id,),
        ).fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Wishlist item not found")
    return {"deleted": item_id}


@app.post("/vision-boards/{board_id}/gap-analysis")
def run_gap_analysis(board_id: int):
    with get_connection() as conn:
        board = conn.execute(
            "SELECT id, name, occasion_tag, style_dna FROM vision_boards WHERE id = %s",
            (board_id,),
        ).fetchone()
        if not board:
            raise HTTPException(status_code=404, detail="Vision board not found")

        closet = conn.execute(
            "SELECT item_name, category, color_family, fit, formality FROM wardrobe_items"
        ).fetchall()
        profile = conn.execute(
            "SELECT cheap_max, fair_max, expensive_min, dislikes FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()

    try:
        result = analyze_closet_gaps(
            board_name=board["name"],
            occasion_tag=board["occasion_tag"],
            style_dna=board["style_dna"],
            closet_items=[dict(c) for c in closet],
            profile=dict(profile) if profile else None,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gap analysis failed: {exc}")

    result_dict = result.model_dump()
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO gap_analyses (board_id, gaps_json, updated_at)
            VALUES (%s, %s::jsonb, CURRENT_TIMESTAMP)
            ON CONFLICT (board_id)
            DO UPDATE SET gaps_json = EXCLUDED.gaps_json, updated_at = CURRENT_TIMESTAMP
            """,
            (board_id, json.dumps(result_dict)),
        )
        conn.commit()

    return result_dict


@app.get("/vision-boards/{board_id}/gap-analysis")
def get_gap_analysis(board_id: int):
    with get_connection() as conn:
        row = conn.execute(
            "SELECT gaps_json, updated_at FROM gap_analyses WHERE board_id = %s",
            (board_id,),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="No gap analysis saved for this board yet.")
    return {"updated_at": str(row["updated_at"]), **row["gaps_json"]}


class BuyCheckRequest(BaseModel):
    item_name: str
    category: str
    color_family: Optional[str] = "neutral"
    fit: Optional[str] = "regular"
    price_inr: Optional[int] = None


@app.post("/shopping/should-i-buy")
def should_i_buy(payload: BuyCheckRequest):
    query_vec = embed_item({
        "item_name": payload.item_name,
        "category": payload.category,
        "color_family": payload.color_family or "neutral",
        "fit": payload.fit or "regular",
        "fabric": "unknown",
        "formality": "casual",
        "aesthetic_tags": [],
    })
    vector_str = "[" + ",".join(str(x) for x in query_vec) + "]"

    with get_connection() as conn:
        raw_similar = conn.execute(
            """
            SELECT id, item_name, category, color_family,
                   ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS similarity
            FROM wardrobe_items
            WHERE embedding IS NOT NULL AND category = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 3
            """,
            (vector_str, payload.category, vector_str),
        ).fetchall()

        boards = conn.execute(
            "SELECT id, name, occasion_tag, style_dna FROM vision_boards"
        ).fetchall()
        for b in boards:
            v_items = conn.execute(
                "SELECT item_type, note, source_url, detected_pieces FROM vision_items WHERE board_id = %s",
                (b["id"],),
            ).fetchall()
            b["vision_items"] = [dict(v) for v in v_items]

        profile = conn.execute(
            "SELECT cheap_max, fair_max, expensive_min, monthly_budget_cap, dislikes FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()

        regret_rows = conn.execute(
            """
            SELECT item_name, category, color_family, fit, formality
            FROM wardrobe_items
            WHERE is_regret = TRUE
            """
        ).fetchall()

    similar = [dict(s) for s in raw_similar if s["similarity"] >= 0.85]
    price_tier = compute_price_tier(payload.price_inr, dict(profile) if profile else None)

    try:
        evaluation = evaluate_purchase(
            candidate=payload.model_dump(),
            price_tier=price_tier,
            similar_closet_items=similar,
            vision_boards=[dict(b) for b in boards],
            profile=dict(profile) if profile else None,
            regret_items=[dict(r) for r in regret_rows],
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Buy-check failed: {exc}")

    return {
        "price_tier": price_tier,
        "similar_closet_items": similar,
        **evaluation.model_dump(),
    }


@app.post("/shopping/should-i-buy-image")
async def should_i_buy_image(
    file: UploadFile = File(...),
    price_inr: Optional[int] = Form(default=None),
):
    """Upload a product screenshot/photo (+ optional INR price) and run the buy check."""
    file_bytes = await file.read()

    # 1. Upload to Cloudinary
    try:
        upload_res = cloudinary.uploader.upload(
            file_bytes,
            folder="capsule_wardrobe_shopping",
        )
        image_url = upload_res["secure_url"]
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Image upload failed: {exc}")

    # 2. Extract the main clothing item from the image using your existing Vision extractor
    try:
        extracted_items = extract_clothing_from_image(image_url)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Vision extraction failed: {exc}")

    if not extracted_items:
        raise HTTPException(
            status_code=400,
            detail="Could not detect a clothing item in that image.",
        )

    candidate = extracted_items[0].model_dump()
    candidate["price_inr"] = price_inr

    # 3. Embed the extracted item and run the checks (duplicates, vision boards, unused items, budget)
    query_vec = embed_item(candidate)
    vector_str = "[" + ",".join(str(x) for x in query_vec) + "]"

    with get_connection() as conn:
        raw_similar = conn.execute(
            """
            SELECT id, item_name, category, color_family, image_url,
                   ROUND((1 - (embedding <=> %s::vector))::numeric, 4)::float AS similarity
            FROM wardrobe_items
            WHERE embedding IS NOT NULL AND category = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 3
            """,
            (vector_str, candidate["category"], vector_str),
        ).fetchall()

        boards = conn.execute(
            "SELECT id, name, occasion_tag, style_dna FROM vision_boards"
        ).fetchall()
        for b in boards:
            v_items = conn.execute(
                "SELECT item_type, note, source_url, detected_pieces FROM vision_items WHERE board_id = %s",
                (b["id"],),
            ).fetchall()
            b["vision_items"] = [dict(v) for v in v_items]

        profile = conn.execute(
            "SELECT cheap_max, fair_max, expensive_min, monthly_budget_cap, dislikes FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()

        regret_rows = conn.execute(
            """
            SELECT item_name, category, color_family, fit, formality
            FROM wardrobe_items
            WHERE is_regret = TRUE
            """
        ).fetchall()

    similar = [dict(s) for s in raw_similar if s["similarity"] >= 0.85]
    price_tier = compute_price_tier(price_inr, dict(profile) if profile else None)

    try:
        evaluation = evaluate_purchase(
            candidate=candidate,
            price_tier=price_tier,
            similar_closet_items=similar,
            vision_boards=[dict(b) for b in boards],
            profile=dict(profile) if profile else None,
            regret_items=[dict(r) for r in regret_rows],
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Buy-check failed: {exc}")

    return {
        "image_url": image_url,
        "detected_item": candidate,
        "price_tier": price_tier,
        "similar_closet_items": similar,
        **evaluation.model_dump(),
    }


@app.post("/shopping/general-gap-analysis")
def run_general_gap_analysis():
    """Fallback gap analysis when the user has no vision board selected/created."""
    with get_connection() as conn:
        closet_rows = conn.execute(
            """
            SELECT item_name, category, color_family, fit, formality
            FROM wardrobe_items
            ORDER BY id DESC
            """
        ).fetchall()
        profile_row = conn.execute(
            "SELECT * FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()

    closet_items = [dict(r) for r in closet_rows]
    if not closet_items:
        raise HTTPException(
            status_code=400,
            detail="Your closet is empty. Add a few clothes first!",
        )

    profile = dict(profile_row) if profile_row else {}
    result = analyze_closet_gaps(
        board_name="General Everyday Capsule",
        occasion_tag=None,
        style_dna=None,  # Triggers the everyday capsule fallback in services/gap_analysis.py
        closet_items=closet_items,
        profile=profile,
    )
    return result.model_dump()


# ---------- OUTFIT REMIX / STYLE THIS ITEM ----------
class StyleItemRequest(BaseModel):
    locked_item_ids: List[int] = Field(..., min_length=1)
    excluded_item_ids: List[int] = Field(default_factory=list)
    occasion: Optional[str] = "everyday"
    aesthetic: Optional[str] = "any"
    number_of_outfits: int = Field(default=3, ge=1, le=3)
    vision_board_id: Optional[int] = None
    custom_instructions: Optional[str] = None


class RemixOutfitResponse(BaseModel):
    outfits: List[EnrichedOutfitSuggestion]
    locked_item_ids: List[int]
    suggested_buys: List[SuggestedBuy] = Field(default_factory=list)
    note: Optional[str] = None


class ReplaceItemRequest(BaseModel):
    current_item_ids: List[int] = Field(..., min_length=1)
    replace_item_id: int
    locked_item_ids: List[int] = Field(default_factory=list)
    excluded_item_ids: List[int] = Field(default_factory=list)
    occasion: Optional[str] = "everyday"
    aesthetic: Optional[str] = "any"


class ReplaceItemResponse(BaseModel):
    replaced_item_id: int
    replacement_item: ClothingItemResponse
    reasoning: str
    updated_items: List[ClothingItemResponse]


@app.post("/outfits/style-item", response_model=RemixOutfitResponse)
@app.post("/outfits/remix", response_model=RemixOutfitResponse)
def style_or_remix_outfit(payload: StyleItemRequest):
    locked_ids = list(dict.fromkeys(payload.locked_item_ids))
    excluded_set = set(payload.excluded_item_ids)

    # Check conflict: item both locked and excluded
    conflicts = set(locked_ids) & excluded_set
    if conflicts:
        raise HTTPException(
            status_code=400,
            detail=f"Item ID(s) {sorted(conflicts)} cannot be both locked and excluded.",
        )

    with get_connection() as conn:
        locked_rows = conn.execute(
            """
            SELECT id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url
            FROM wardrobe_items
            WHERE id = ANY(%s)
            """,
            (locked_ids,),
        ).fetchall()

        if len(locked_rows) != len(locked_ids):
            found = {r["id"] for r in locked_rows}
            missing = [i for i in locked_ids if i not in found]
            raise HTTPException(
                status_code=404,
                detail=f"Locked wardrobe item ID(s) not found: {missing}",
            )

        all_excluded = list(set(locked_ids) | excluded_set)
        remix_query = " ".join(
            part for part in [payload.occasion, payload.aesthetic, payload.custom_instructions]
            if part and part.lower() != "any"
        ) or "versatile outfit"
        by_category = retrieve_by_category(
            conn=conn,
            query=remix_query,
            category_limits=DEFAULT_CATEGORY_LIMITS,
            exclude_ids=all_excluded,
        )
        candidate_rows = flatten_retrieved(by_category)

        if not candidate_rows:
            raise HTTPException(
                status_code=400,
                detail="Not enough eligible wardrobe items to build outfits around the locked item(s).",
            )

        style_dna = None
        if payload.vision_board_id:
            board = conn.execute(
                "SELECT style_dna FROM vision_boards WHERE id = %s",
                (payload.vision_board_id,),
            ).fetchone()
            if board:
                style_dna = board["style_dna"]

        profile = conn.execute(
            "SELECT dislikes FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()
        dislikes = profile["dislikes"] if profile and profile["dislikes"] else []

    locked_dicts = [dict(r) for r in locked_rows]
    candidate_dicts = [dict(r) for r in candidate_rows]
    items_by_id = {i["id"]: i for i in locked_dicts + candidate_dicts}

    try:
        plan = generate_remixed_outfits(
            locked_items=locked_dicts,
            candidate_items=candidate_dicts,
            occasion=payload.occasion or "everyday",
            aesthetic=payload.aesthetic or "any",
            custom_instructions=payload.custom_instructions or "None",
            style_dna=style_dna,
            dislikes=dislikes,
            number_of_outfits=payload.number_of_outfits,
        )
    except RateLimitError:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to remix outfits: {exc}")

    enriched = [
        EnrichedOutfitSuggestion(
            outfit_name=o.outfit_name,
            reasoning=o.reasoning,
            items=[items_by_id[i] for i in o.item_ids if i in items_by_id],
        )
        for o in plan.outfits
    ]

    return RemixOutfitResponse(
        outfits=enriched,
        locked_item_ids=locked_ids,
        suggested_buys=plan.suggested_buys,
        note=plan.note,
    )


@app.post("/outfits/replace-item", response_model=ReplaceItemResponse)
def replace_single_item(payload: ReplaceItemRequest):
    if payload.replace_item_id in payload.locked_item_ids:
        raise HTTPException(
            status_code=400,
            detail="Cannot replace a locked item. Unlock it first.",
        )
    if payload.replace_item_id not in payload.current_item_ids:
        raise HTTPException(
            status_code=400,
            detail="replace_item_id must be part of current_item_ids.",
        )

    with get_connection() as conn:
        current_rows = conn.execute(
            """
            SELECT id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url
            FROM wardrobe_items
            WHERE id = ANY(%s)
            """,
            (payload.current_item_ids,),
        ).fetchall()

        current_by_id = {r["id"]: dict(r) for r in current_rows}
        if payload.replace_item_id not in current_by_id:
            raise HTTPException(status_code=404, detail="Item to replace not found in wardrobe.")

        replaced_item = current_by_id[payload.replace_item_id]
        remaining_items = [
            current_by_id[i] for i in payload.current_item_ids
            if i != payload.replace_item_id and i in current_by_id
        ]

        exclude_ids = list(set(payload.current_item_ids) | set(payload.excluded_item_ids))
        candidate_rows = conn.execute(
            """
            SELECT id, item_name, category, color_family, fit, fabric, formality, aesthetic_tags, image_url
            FROM wardrobe_items
            WHERE category = %s
              AND NOT (id = ANY(%s))
            ORDER BY id DESC
            LIMIT 12
            """,
            (replaced_item["category"], exclude_ids),
        ).fetchall()

        if not candidate_rows:
            raise HTTPException(
                status_code=404,
                detail=f"No other '{replaced_item['category']}' items available in your wardrobe to replace it.",
            )

        profile = conn.execute(
            "SELECT dislikes FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()
        dislikes = profile["dislikes"] if profile and profile["dislikes"] else []

    candidate_dicts = [dict(r) for r in candidate_rows]
    candidates_by_id = {c["id"]: c for c in candidate_dicts}

    try:
        res = replace_outfit_item(
            replaced_item=replaced_item,
            remaining_items=remaining_items,
            candidates=candidate_dicts,
            occasion=payload.occasion or "everyday",
            aesthetic=payload.aesthetic or "any",
            dislikes=dislikes,
        )
    except RateLimitError:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to replace item: {exc}")

    chosen = candidates_by_id[res.replacement_item_id]
    updated_items = [
        chosen if i == payload.replace_item_id else current_by_id[i]
        for i in payload.current_item_ids
        if i in current_by_id
    ]

    return ReplaceItemResponse(
        replaced_item_id=payload.replace_item_id,
        replacement_item=chosen,
        reasoning=res.reasoning,
        updated_items=updated_items,
    )


# ---------- WARDROBE ANALYTICS & ITEMS I DON'T USE ----------
class RegretToggleRequest(BaseModel):
    is_regret: bool


@app.patch("/wardrobe/{item_id}/regret")
def toggle_regret_item(item_id: int, payload: RegretToggleRequest):
    with get_connection() as conn:
        row = conn.execute(
            """
            UPDATE wardrobe_items
            SET is_regret = %s
            WHERE id = %s
            RETURNING id, item_name, category, color_family, fit, fabric, formality, image_url, is_regret
            """,
            (payload.is_regret, item_id),
        ).fetchone()
        conn.commit()
    if not row:
        raise HTTPException(status_code=404, detail="Item not found in wardrobe")
    return row


@app.get("/analytics/summary")
def get_analytics_summary():
    with get_connection() as conn:
        items = conn.execute(
            """
            SELECT id, item_name, category, color_family, fit, fabric, formality,
                   aesthetic_tags, image_url, COALESCE(is_regret, FALSE) AS is_regret
            FROM wardrobe_items
            ORDER BY id DESC
            """
        ).fetchall()

        boards = conn.execute(
            "SELECT id, name, occasion_tag, description, style_dna FROM vision_boards ORDER BY created_at DESC"
        ).fetchall()

    total = len(items)
    cat_counts = {}
    color_counts = {}
    formality_counts = {}
    regret_items = []

    for it in items:
        cat = (it["category"] or "other").lower()
        col = (it["color_family"] or "neutral").lower()
        frm = (it["formality"] or "casual").lower()
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        color_counts[col] = color_counts.get(col, 0) + 1
        formality_counts[frm] = formality_counts.get(frm, 0) + 1
        if it["is_regret"]:
            regret_items.append(dict(it))

    def to_breakdown(counts_dict):
        return [
            {
                "label": k,
                "count": v,
                "percent": round((v / total) * 100) if total else 0,
            }
            for k, v in sorted(counts_dict.items(), key=lambda x: x[1], reverse=True)
        ]

    tops = cat_counts.get("top", 0)
    bottoms = cat_counts.get("bottom", 0)
    if total == 0:
        balance_tip = "Add clothes to see your closet balance."
    elif tops >= 2 and bottoms == 0:
        balance_tip = f"You have {tops} top(s) and 0 bottoms—adding 1–2 neutral bottoms will unlock lots of outfits."
    elif tops > bottoms * 3 and bottoms > 0:
        balance_tip = f"Top-heavy ratio: {tops} tops vs. {bottoms} bottoms. Adding a versatile bottom gives you more outfit variety."
    elif bottoms > tops * 2 and tops > 0:
        balance_tip = f"Bottom-heavy ratio: {bottoms} bottoms vs. {tops} tops. A couple of easy tops would balance this well."
    else:
        balance_tip = "Your top-to-bottom ratio is nicely balanced."

    readiness = []
    for b in boards:
        dna = b["style_dna"] or {}
        keywords = set()
        for src in [
            b["name"] or "",
            b["description"] or "",
            dna.get("aesthetic") or "",
            " ".join(dna.get("palette") or []),
            " ".join(dna.get("fits") or []),
            " ".join(dna.get("key_pieces") or []),
        ]:
            for w in src.lower().replace(",", " ").split():
                if len(w) >= 3:
                    keywords.add(w)

        matched = 0
        for it in items:
            haystack = " ".join([
                it["item_name"] or "",
                it["category"] or "",
                it["color_family"] or "",
                it["fit"] or "",
                it["fabric"] or "",
                it["formality"] or "",
            ]).lower()
            if any(k in haystack for k in keywords):
                matched += 1

        score = min(100, round((matched / max(1, min(10, total))) * 100)) if total else 0
        readiness.append({
            "board_id": b["id"],
            "board_name": b["name"],
            "matched_count": matched,
            "readiness_percent": score,
        })

    return {
        "total_items": total,
        "balance_tip": balance_tip,
        "category_breakdown": to_breakdown(cat_counts),
        "color_breakdown": to_breakdown(color_counts),
        "formality_breakdown": to_breakdown(formality_counts),
        "vision_board_readiness": readiness,
        "regret_items": regret_items,
    }

    # ---------- TRAVEL / TRIP PACKING ----------
class TripCreate(BaseModel):
    name: str = Field(..., min_length=2, examples=["Goa Weekend", "Manali Trip"])
    destination: Optional[str] = ""
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    vision_board_id: Optional[int] = None
    notes: Optional[str] = ""


class TripOutfitLink(BaseModel):
    saved_outfit_id: int
    day_label: Optional[str] = ""


class TripPackingItemCreate(BaseModel):
    wardrobe_item_id: Optional[int] = None
    label: str
    item_kind: str = Field(default="closet")  # 'closet' or 'to_buy'
    category: Optional[str] = "other"


class TripPackingToggle(BaseModel):
    packed: bool


@app.get("/trips")
def list_trips():
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT t.id, t.name, t.destination, t.start_date, t.end_date,
                   t.vision_board_id, t.notes, t.created_at,
                   vb.name AS vision_board_name
            FROM trips t
            LEFT JOIN vision_boards vb ON vb.id = t.vision_board_id
            ORDER BY t.created_at DESC
            """
        ).fetchall()
    for r in rows:
        r["start_date"] = str(r["start_date"]) if r["start_date"] else None
        r["end_date"] = str(r["end_date"]) if r["end_date"] else None
        r["created_at"] = str(r["created_at"])
    return rows


@app.post("/trips", status_code=201)
def create_trip(payload: TripCreate):
    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO trips (name, destination, start_date, end_date, vision_board_id, notes)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id, name, destination, start_date, end_date, vision_board_id, notes, created_at
            """,
            (
                payload.name,
                payload.destination or "",
                payload.start_date or None,
                payload.end_date or None,
                payload.vision_board_id,
                payload.notes or "",
            ),
        ).fetchone()
        conn.commit()
    row["start_date"] = str(row["start_date"]) if row["start_date"] else None
    row["end_date"] = str(row["end_date"]) if row["end_date"] else None
    row["created_at"] = str(row["created_at"])
    return row


@app.delete("/trips/{trip_id}")
def delete_trip(trip_id: int):
    with get_connection() as conn:
        deleted = conn.execute(
            "DELETE FROM trips WHERE id = %s RETURNING id",
            (trip_id,),
        ).fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Trip not found")
    return {"deleted": trip_id}


@app.get("/trips/{trip_id}/details")
def get_trip_details(trip_id: int):
    with get_connection() as conn:
        trip = conn.execute(
            """
            SELECT t.id, t.name, t.destination, t.start_date, t.end_date,
                   t.vision_board_id, t.notes, t.created_at,
                   vb.name AS vision_board_name
            FROM trips t
            LEFT JOIN vision_boards vb ON vb.id = t.vision_board_id
            WHERE t.id = %s
            """,
            (trip_id,),
        ).fetchone()
        if not trip:
            raise HTTPException(status_code=404, detail="Trip not found")

        outfits = conn.execute(
            """
            SELECT to_.id AS link_id, to_.day_label,
                   so.id AS saved_outfit_id, so.outfit_name, so.reasoning, so.items_json
            FROM trip_outfits to_
            JOIN saved_outfits so ON so.id = to_.saved_outfit_id
            WHERE to_.trip_id = %s
            ORDER BY to_.id DESC
            """,
            (trip_id,),
        ).fetchall()

        packing = conn.execute(
            """
            SELECT p.id, p.wardrobe_item_id, p.label, p.item_kind, p.category, p.packed,
                   w.image_url, w.color_family, w.formality
            FROM trip_packing_items p
            LEFT JOIN wardrobe_items w ON w.id = p.wardrobe_item_id
            WHERE p.trip_id = %s
            ORDER BY p.item_kind ASC, p.packed ASC, p.id DESC
            """,
            (trip_id,),
        ).fetchall()

        board_gaps = []
        board_wishlist = []
        if trip["vision_board_id"]:
            gap_row = conn.execute(
                "SELECT gaps_json FROM gap_analyses WHERE board_id = %s",
                (trip["vision_board_id"],),
            ).fetchone()
            if gap_row and gap_row["gaps_json"]:
                board_gaps = gap_row["gaps_json"].get("missing_gaps", [])

            w_rows = conn.execute(
                """
                SELECT id, item_name, category, color_family, price_inr, price_tier, image_url, verdict
                FROM wishlist_items
                WHERE board_id = %s
                ORDER BY created_at DESC
                """,
                (trip["vision_board_id"],),
            ).fetchall()
            board_wishlist = [dict(w) for w in w_rows]

    trip["start_date"] = str(trip["start_date"]) if trip["start_date"] else None
    trip["end_date"] = str(trip["end_date"]) if trip["end_date"] else None
    trip["created_at"] = str(trip["created_at"])

    return {
        "trip": trip,
        "outfits": [
            {
                "link_id": o["link_id"],
                "saved_outfit_id": o["saved_outfit_id"],
                "day_label": o["day_label"],
                "outfit_name": o["outfit_name"],
                "reasoning": o["reasoning"],
                "items": o["items_json"],
            }
            for o in outfits
        ],
        "closet_items": [dict(p) for p in packing if p["item_kind"] == "closet"],
        "to_buy_items": [dict(p) for p in packing if p["item_kind"] == "to_buy"],
        "board_gaps": board_gaps,
        "board_wishlist": board_wishlist,
    }


@app.post("/trips/{trip_id}/outfits", status_code=201)
def link_outfit_to_trip(trip_id: int, payload: TripOutfitLink):
    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO trip_outfits (trip_id, saved_outfit_id, day_label)
            VALUES (%s, %s, %s)
            ON CONFLICT (trip_id, saved_outfit_id)
            DO UPDATE SET day_label = EXCLUDED.day_label
            RETURNING id, trip_id, saved_outfit_id, day_label
            """,
            (trip_id, payload.saved_outfit_id, payload.day_label or ""),
        ).fetchone()
        conn.commit()
    return row


@app.delete("/trips/{trip_id}/outfits/{link_id}")
def unlink_outfit_from_trip(trip_id: int, link_id: int):
    with get_connection() as conn:
        deleted = conn.execute(
            "DELETE FROM trip_outfits WHERE id = %s AND trip_id = %s RETURNING id",
            (link_id, trip_id),
        ).fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Trip outfit link not found")
    return {"deleted": link_id}


@app.post("/trips/{trip_id}/packing-items", status_code=201)
def add_trip_packing_item(trip_id: int, payload: TripPackingItemCreate):
    kind = payload.item_kind if payload.item_kind in ("closet", "to_buy") else "closet"
    with get_connection() as conn:
        row = conn.execute(
            """
            INSERT INTO trip_packing_items (trip_id, wardrobe_item_id, label, item_kind, category)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, trip_id, wardrobe_item_id, label, item_kind, category, packed
            """,
            (trip_id, payload.wardrobe_item_id, payload.label, kind, payload.category or "other"),
        ).fetchone()
        conn.commit()
    return row


@app.patch("/trips/packing-items/{item_id}")
def toggle_trip_packing_item(item_id: int, payload: TripPackingToggle):
    with get_connection() as conn:
        row = conn.execute(
            """
            UPDATE trip_packing_items
            SET packed = %s
            WHERE id = %s
            RETURNING id, packed
            """,
            (payload.packed, item_id),
        ).fetchone()
        conn.commit()
    if not row:
        raise HTTPException(status_code=404, detail="Packing item not found")
    return row


@app.delete("/trips/packing-items/{item_id}")
def delete_trip_packing_item(item_id: int):
    with get_connection() as conn:
        deleted = conn.execute(
            "DELETE FROM trip_packing_items WHERE id = %s RETURNING id",
            (item_id,),
        ).fetchone()
        conn.commit()
    if not deleted:
        raise HTTPException(status_code=404, detail="Packing item not found")
    return {"deleted": item_id}


# ---------- PHASE 2: HYBRID RECOMMENDATION & RANKING ENGINE ----------
class HybridRankRequest(BaseModel):
    query: str = Field(..., min_length=2, examples=["formal college presentation"])
    formality: Optional[Formality] = None
    color_family: Optional[str] = None
    season: Optional[str] = None
    locked_item_ids: List[int] = Field(default_factory=list)
    top_k: int = Field(default=3, ge=1, le=5)
    weights: Optional[Dict[str, float]] = None


class RankedOutfitResponse(BaseModel):
    outfit_name: str
    item_ids: List[int]
    total_score: float
    score_breakdown: Dict[str, float]
    reasoning: str
    items: List[ClothingItemResponse]


@app.post("/outfits/rank", response_model=List[RankedOutfitResponse])
def rank_hybrid_outfits(payload: HybridRankRequest):
    with get_connection() as conn:
        locked_items = []
        if payload.locked_item_ids:
            rows = conn.execute(
                """
                SELECT id, item_name, category, color_family, fit, fabric, formality,
                       aesthetic_tags, image_url, COALESCE(season, '{}') AS season
                FROM wardrobe_items
                WHERE id = ANY(%s)
                """,
                (payload.locked_item_ids,),
            ).fetchall()
            locked_items = [dict(r) for r in rows]

        by_category = retrieve_by_category(
            conn=conn,
            query=payload.query,
            category_limits=DEFAULT_CATEGORY_LIMITS,
            formality=payload.formality,
            color_family=payload.color_family,
            season=payload.season,
            exclude_ids=payload.locked_item_ids,
        )

        profile = conn.execute(
            "SELECT dislikes FROM user_style_profile ORDER BY id ASC LIMIT 1"
        ).fetchone()
        dislikes = profile["dislikes"] if profile and profile["dislikes"] else []
        pref_profile = get_preference_profile(conn)

    ranked = rank_outfits(
        by_category=by_category,
        query=payload.query,
        formality=payload.formality,
        locked_items=locked_items,
        dislikes=dislikes,
        preference_profile=pref_profile,
        weights=payload.weights or DEFAULT_WEIGHTS,
        top_k=payload.top_k,
    )

    if not ranked:
        raise HTTPException(
            status_code=404,
            detail="Not enough items across categories to build valid outfit combinations.",
        )

    return ranked


# ---------- PHASE 3: FEEDBACK & LIGHTWEIGHT PERSONALIZATION ----------
class OutfitFeedbackRequest(BaseModel):
    garment_ids: List[int] = Field(..., min_length=1)
    action: Literal["like", "dislike", "save", "worn", "replace"]
    context_query: Optional[str] = ""
    outfit_id: Optional[int] = None
    replaced_item_id: Optional[int] = None


@app.post("/outfits/feedback", status_code=201)
def submit_outfit_feedback(payload: OutfitFeedbackRequest):
    with get_connection() as conn:
        result = log_feedback(
            conn=conn,
            garment_ids=payload.garment_ids,
            action=payload.action,
            context_query=payload.context_query or "",
            outfit_id=payload.outfit_id,
            replaced_item_id=payload.replaced_item_id,
        )
    return result


@app.get("/profile/preferences")
def read_preference_profile():
    with get_connection() as conn:
        return get_preference_profile(conn)