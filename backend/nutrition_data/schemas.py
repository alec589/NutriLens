"""Data shapes for the nutrition database and portion calculation."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


PortionLabel = Literal["small", "medium", "large"]


class NutritionPer100g(BaseModel):
    calories_kcal: float = Field(..., ge=0)
    carbs_g: float = Field(..., ge=0)
    protein_g: float = Field(..., ge=0)
    fat_g: float = Field(..., ge=0)
    fiber_g: float = Field(default=0.0, ge=0)


class FoodNutritionEntry(BaseModel):
    key: str
    name_en: str
    category: str
    aliases: List[str] = Field(default_factory=list)
    default_serving_g: float = Field(..., gt=0)
    serving_unit: str = "1 serving"
    per_100g: NutritionPer100g


class ConfirmedFoodItemInput(BaseModel):
    """User-confirmed food item and portion sent to calculation/save endpoints."""

    food_name: str = Field(..., min_length=1, description="Dish or ingredient name/key")
    grams: Optional[float] = Field(default=None, gt=0, description="Exact weight in grams")
    servings: Optional[float] = Field(default=None, gt=0, description="Number of default servings")
    portion_label: Optional[PortionLabel] = Field(
        default=None,
        description="Optional qualitative portion multiplier: small=0.75x, medium=1.0x, large=1.4x",
    )

    @field_validator("food_name")
    @classmethod
    def strip_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("food_name cannot be blank")
        return cleaned


class CalculatedFoodItem(BaseModel):
    food_key: str
    name_en: str
    grams: float
    servings: float
    calories_kcal: float
    carbs_g: float
    protein_g: float
    fat_g: float
    fiber_g: float = 0.0
    matched_by: str = "exact"


class MacroSummary(BaseModel):
    calories_kcal: float
    carbs_g: float
    protein_g: float
    fat_g: float
    fiber_g: float = 0.0
    carbs_pct: float = 0.0
    protein_pct: float = 0.0
    fat_pct: float = 0.0


class NutritionCalculationResult(BaseModel):
    items: List[CalculatedFoodItem]
    totals: MacroSummary
    unmatched_items: List[str] = Field(default_factory=list)


class RecognitionCandidate(BaseModel):
    class_id: int
    dish_key: str
    name_en: str
    category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    default_portion_g: Optional[float]
    default_ingredients: List[str] = Field(default_factory=list)
    nutrition_per_100g: Optional[NutritionPer100g] = None
    nutrition_default_serving: Optional[MacroSummary] = None


class RecognitionResponse(BaseModel):
    model_name: str
    backend: str
    top_k: int
    inference_time_ms: float
    candidates: List[RecognitionCandidate]
