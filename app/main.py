from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query
from app.schemas import ClothingItemCreate, ClothingItemResponse, Category, Formality
from app.db import get_connection
from pydantic import BaseModel, Field
from services.extractor import WardrobeBatchExtract, extract_wardrobe_items
from services.embedder import embed_item, embed_text
from services.stylist import OutfitPlanResponse, generate_outfits
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="AI Capsule Wardrobe API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten to your frontend URL before deploying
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

    # In pgvector, <=> is cosine distance (0 = identical, 2 = opposite),
    # so (1 - distance) gives an intuitive similarity score.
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