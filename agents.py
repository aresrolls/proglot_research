from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Set
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.tools import Tool

# Assume your tool functions are defined in tools.py
from proglot_backend.api.api_request_product import FoodNutritionAPI
from proglot_research.models import Meal, WeeklyPlan, WeeklyPlanWithTotals

# --- Step 1: Configure the Ollama Provider ---
ollama_provider = OllamaProvider(
    base_url="http://127.0.0.1:1234/v1",
)

# --- Step 2: Define the Model Name ---
GPTOSS_MODEL_NAME = "openai/gpt-oss-20b"
QWEN_BIG_MODEL_NAME = "qwen/qwen3-8b"
QWEN_MODEL_NAME = "qwen/qwen3-4b-2507"

# --- Step 3: Create Model Instances ---
planner_model = OpenAIChatModel(
    model_name=GPTOSS_MODEL_NAME,
    provider=ollama_provider,
)

validator_model = OpenAIChatModel(
    model_name=GPTOSS_MODEL_NAME,
    provider=ollama_provider,
    # temperature=0.1,
)

coder_model = OpenAIChatModel(
    model_name=QWEN_MODEL_NAME,
    provider=ollama_provider,
    # temperature=0.0,
)

# --- Step 4: Create Agents with Retries and Improved Prompts ---

planner_agent = Agent(
    model=planner_model,
    instructions=(
        "You are a master nutritionist. Generate a 7‑day diet plan as a plain string."
        "You will receive the user's profile in the prompt. Do not call any tools." \
        "Your output must include all meals for each day with ingredients listed."
        "For each ingredient, include it's weight in grams (never use other measure units)."
        "List your plan structurally, clearly indicating days, meals, ingredients, and weights."
    ),
    retries=3,
    # output_type=WeeklyPlan
)

validator1_agent = Agent(
    model=validator_model,
    instructions=(
        "You are a strict diet validator. Check the plan against user goals and return a "
        "`ValidationResult` JSON with `status` ('valid'/'invalid') and optional `notes`."
    ),
    retries=3
)

validator2_agent = Agent(
    model=validator_model,
    instructions=(
        "Validate the nutrient totals against user specifications. Return a "
        "`ValidationResult` JSON."
    ),
    retries=3
)
parser_agent = Agent(
    model=coder_model,
    instructions=(
        "You are a data formatting bot. Raw data into the required JSON structure. "
        "Your output MUST be a valid JSON object."
    ),
    retries=3
)


class IngredientMaster:

    def __init__(self, weekly_plan: WeeklyPlan):
        self.weekly_plan = weekly_plan
        self.api = FoodNutritionAPI()

        # default search language (can be extended later)
        self.language = "en"

    def get_unique_ingredients(self) -> Set[str]:
        """Get all unique ingredients from the weekly plan."""
        unique_ingredients = set()
        for day in self.weekly_plan.plan:
            for meal in [day.breakfast, day.lunch, day.dinner, 
                        day.snack1, day.snack2]:
                unique_ingredients.update(meal.ingredients)
        return unique_ingredients

    def fetch_single_ingredient_info(self, ingredient: str):
        """Fetch nutritional info for a single ingredient."""
        # Use English by default for lookup; wrapper around the cleaned API
        return self.api.get_food_nutrition(self.language, ingredient)

    def update_plan_with_nutrition(self, nutrition_data: dict) -> WeeklyPlanWithTotals:
        """Update the weekly plan with collected nutritional data."""
        from copy import deepcopy
        from proglot_research.models import (
            Totals,
            MealWithTotals,
            DailyPlanWithTotals,
            WeeklyPlanWithTotals,
        )

        # # nutrient id fallbacks (common ids used by USDA / OpenFoodFacts)
        NUTRIENT_IDS = {
            'calories': [1008, 208],
            'protein': [1003],
            'total_fat': [1004, 204],
            'saturated_fat': [1258, 606],
            'polyunsaturated_fat': [1293],
            'monounsaturated_fat': [1292],
            'carbohydrates': [1005, 205],
            'fiber': [1079, 291],
            'sugar': [2000, 269],
        }

        def extract_value(prod, ids):
            if not prod:
                return 0.0
            nutrients = prod.get('nutrients') or {}
            for nid in ids:
                entry = nutrients.get(nid)
                if entry and entry.get('value') is not None:
                    try:
                        return float(entry.get('value'))
                    except Exception:
                        return 0.0
            return 0.0

        # Work on a deep copy to avoid mutating caller objects unexpectedly
        wp_copy = deepcopy(self.weekly_plan)

        # Convert daily plans and meals to the WithTotals variants
        plan_with_totals = []
        for day in wp_copy.plan:
            # For each meal, compute totals
            meal_totals_map = {}
            for meal_name in ['breakfast', 'lunch', 'dinner', 'snack1', 'snack2']:
                meal = getattr(day, meal_name)
                # meal.ingredients expected to be dict[name -> grams]
                totals_acc = {k: 0.0 for k in NUTRIENT_IDS.keys()}
                for ing_name, grams in (meal.ingredients or {}).items():
                    prod = nutrition_data.get(ing_name)
                    # assume values in prod['nutrients'] are per 100g
                    for key, ids in NUTRIENT_IDS.items():
                        per100 = extract_value(prod, ids)
                        try:
                            weight_factor = float(grams) / 100.0
                        except Exception:
                            weight_factor = 0.0
                        totals_acc[key] += per100 * weight_factor

                meal_totals = Totals(**{k: float(v) for k, v in totals_acc.items()})
                # Build MealWithTotals
                meal_with_totals = MealWithTotals(
                    name=meal.name,
                    ingredients=meal.ingredients,
                    totals=meal_totals,
                )
                meal_totals_map[meal_name] = meal_with_totals

            # Sum day totals
            day_total_vals = {k: 0.0 for k in NUTRIENT_IDS.keys()}
            for meal_name in ['breakfast', 'lunch', 'dinner', 'snack1', 'snack2']:
                mt = meal_totals_map[meal_name].totals
                for k in day_total_vals:
                    day_total_vals[k] += getattr(mt, k, 0.0)

            day_totals = Totals(**{k: float(v) for k, v in day_total_vals.items()})

            # Construct DailyPlanWithTotals
            dpwt = DailyPlanWithTotals(
                day=day.day,
                breakfast=meal_totals_map['breakfast'],
                lunch=meal_totals_map['lunch'],
                dinner=meal_totals_map['dinner'],
                snack1=meal_totals_map['snack1'],
                snack2=meal_totals_map['snack2'],
                notes=day.notes,
                totals=day_totals,
            )
            plan_with_totals.append(dpwt)

        # Weekly totals
        week_totals_acc = {k: 0.0 for k in NUTRIENT_IDS.keys()}
        for dp in plan_with_totals:
            for k in week_totals_acc:
                week_totals_acc[k] += getattr(dp.totals, k, 0.0)

        weekly_totals = Totals(**{k: float(v) for k, v in week_totals_acc.items()})

        wpwt = WeeklyPlanWithTotals(plan=plan_with_totals, totals=weekly_totals)
        return wpwt

    def gather_info(self) -> WeeklyPlan:
        """Legacy method for compatibility."""
        with ThreadPoolExecutor(max_workers=10) as executor:
            ingredients = self.get_unique_ingredients()
            futures = {executor.submit(self.fetch_single_ingredient_info, ing): ing 
                      for ing in ingredients}
            results = {}
            for future in as_completed(futures):
                ingredient = futures[future]
                try:
                    results[ingredient] = future.result()
                except Exception as e:
                    print(f"Error processing {ingredient}: {e}")
        
        return self.update_plan_with_nutrition(results)
