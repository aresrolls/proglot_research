from pydantic import BaseModel, Field
from typing import List, Dict, Literal, Optional


class Totals(BaseModel):
    calories: float
    protein: float
    total_fat: float
    saturated_fat: float
    polyunsaturated_fat: float
    monounsaturated_fat: float
    carbohydrates: float
    fiber: float
    sugar: float

# --- Data Models ---
class Meal(BaseModel):
    name: str = Field(..., description="The name of the meal, e.g., 'Scrambled Eggs with Spinach'")
    ingredients: List[str] = Field(..., description="A list of primary ingredients.")
    totals: Totals

class DailyPlan(BaseModel):
    day: str = Field(..., description="The day of the week, e.g., 'Monday'")
    breakfast: Meal
    lunch: Meal
    dinner: Meal
    notes: str = Field(..., description="Any specific notes for the day.")
    totals: Optional[Totals]

class WeeklyPlan(BaseModel):
    plan: List[DailyPlan] = Field(..., description="A list of 7 daily diet plans.")
    totals: Optional[Totals]

# --- Validation Model ---
class ValidationResult(BaseModel):
    status: str = Field(..., description="Either 'approved', 'content_error', or 'totals_error'")
    feedback: str = Field(..., description="Specific feedback for the planner if errors are found.")

# --- Final Server Model ---
class ServerFormat(BaseModel):
    user_id: str
    plan_id: str
    data: WeeklyPlan

class ValidationResult(BaseModel):
    status: Literal['valid', 'invalid'] = Field(..., description="Validation outcome")
    notes: str | None = Field(
        default=None,
        description="Explanation if invalid"
    )