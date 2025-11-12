from pydantic import BaseModel, Field
from typing import List, Dict, Literal, Optional, Union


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
    ingredients: Dict[str, float] = Field(..., description="A dict of primary ingredients and weights.")

class MealWithTotals(Meal):
    totals: Optional[Totals]

class DailyPlan(BaseModel):
    day: int = Field(..., description="Day of the week (1-7)")
    breakfast: Meal
    lunch: Meal
    dinner: Meal
    snack1: Meal
    snack2: Meal
    notes: str = Field(..., description="Any specific notes for the day.")
    
class DailyPlanWithTotals(DailyPlan):
    breakfast: MealWithTotals
    lunch: MealWithTotals
    dinner: MealWithTotals
    snack1: MealWithTotals
    snack2: MealWithTotals
    totals: Optional[Totals]

class WeeklyPlan(BaseModel):
    plan: List[DailyPlan] = Field(..., description="A list of 7 daily diet plans.")

class WeeklyPlanWithTotals(WeeklyPlan):
    plan: List[DailyPlanWithTotals] = Field(..., description="A list of 7 daily diet plans.")
    totals: Optional[Totals]

# --- Final Server Model ---
class ServerFormat(BaseModel):
    user_id: str
    plan_id: str
    data: WeeklyPlanWithTotals

class ValidationResult(BaseModel):
    status: Literal['valid', 'invalid'] = Field(..., description="Validation outcome")
    notes: str | None = Field(
        default=None,
        description="Explanation if invalid"
    )


if __name__ == "__main__":
    # Dump WeeklyPlan JSON schema (run from project root so imports resolve)
    import json
    schema = WeeklyPlan.model_json_schema()   # pydantic v2
    print(json.dumps(schema, indent=2))