from typing import Literal, List, Optional
from pydantic import BaseModel, Field

Category = Literal["top", "bottom", "outerwear", "shoes", "accessory"]
Fit = Literal["slim", "regular", "relaxed", "oversized"]
Formality = Literal["casual", "smart-casual", "formal", "ethnic", "gym"]


class ClothingItemCreate(BaseModel):
    item_name: str = Field(..., min_length=2, description="e.g. 'Beige Linen Shirt'")
    category: Category
    color_family: str = Field(..., description="e.g. 'beige', 'navy', 'black'")
    fit: Optional[Fit] = "regular"
    fabric: Optional[str] = Field(None, description="e.g. 'linen', 'denim', 'cotton'")
    formality: Formality
    aesthetic_tags: List[str] = Field(default_factory=list)
    season: List[str] = Field(
        default_factory=list,
        description="Optional tags e.g. ['summer', 'spring', 'all-season']",
    )


class ClothingItemResponse(ClothingItemCreate):
    id: int
    image_url: Optional[str] = None