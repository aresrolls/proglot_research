import asyncio
import datetime
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict


"""Entry point for proglot_research.

This file modifies sys.path at startup so that local packages in the repository
(`proglot_backend`, `proglot_research`) can be imported whether the script is
run with `python proglot_research/main.py` or `python /abs/path/to/.../main.py`.

If you prefer, run this module as a package from the repository root:
    python -m proglot_research.main
which avoids modifying sys.path.
"""
from pathlib import Path
import sys

# Ensure the repository root and package directories are on sys.path so imports work
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
# Add repo root (e.g. /Users/arseny/projects) so 'proglot_backend' and 'proglot_research'
# packages can be imported using their package names.
if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

if str(REPO_ROOT / "proglot_backend") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "proglot_backend"))

from proglot_research.agents import IngredientMaster, planner_agent, validator1_agent, validator2_agent, parser_agent
from proglot_research.models import DietResponse, WeeklyPlanWithTotals, WeeklyPlan, ValidationResult
import fastapi


app = fastapi.FastAPI()

import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@app.post("/main", response_model=Dict[str,Any])
async def run_diet_workflow(user_id: str, user_details: Dict[str,Any]) -> Dict[str,Any]:
    """
    Runs the full agent workflow to generate and validate a diet plan.
    """
    logger.info(f"--- Starting workflow for {user_id} ---")

    # Initial context: just the user ID and a task
    user_details = json.dumps(user_details)
    feedback_context = ""

    # PLANNING ATTEMPTS
    for attempt in range(3):
        logger.info(f"--- Planner (Attempt {attempt + 1}) ---")

        # 1. Call Planner Agent (async) and get output
        plan_task = user_details + feedback_context
        weekly_plan_result = await planner_agent.run(plan_task)
        assert weekly_plan_result is not None, "Planner agent returned None"
        weekly_plan = weekly_plan_result.output
        logger.info(f"## Generated plan ##")

        # # 2. Call Validator Agent (async)
        # logger.info("--- Validator ---")
        # validation1 = await validator1_agent.run(
        #     f"Please validate this plan: {weekly_plan}."
        #     f"Against user goals: {user_details}."
        #     f"Do not account for exact calorie counts yet.",
        #     output_type=ValidationResult
        # )
        # assert validation1 is not None, "Validator agent returned None"

        # logger.info(f"## Validation result: {validation1.output.status} ##")

        # 3. Conditional Logic
        # if validation1.output.status == 'valid':
            # Success: parse the plan into a WeeklyPlan model (async)
        if True:
            parser_result = await parser_agent.run(
                f"Parse this weekly dieting plan to a WeeklyPlan pydantic model: {weekly_plan}."
                "Use ints for day numbers and ensure all meals have ingredients as dicts with ingredient names as keys and weight in grams as values. "
                "Include the meals under keys 'breakfast', 'lunch', 'dinner', 'snack1', 'snack2' for each day.",
                output_type=WeeklyPlan
            )
            assert parser_result is not None, "Parser agent returned None"
            weekly_plan = parser_result.output
            logger.info("## Plan parsed successfully ##")
            break
        # else:
        #     # Add feedback and loop back to the planner
        #     feedback_context = f" REPLANNING REQUIRED. Validator feedback: {validation1.output.notes}"
        #     continue
    # else:
    #     # If the loop completes without break, planning failed
    #     raise RuntimeError("Planner did not produce a valid plan after retries")
    
    # FILLING THE PLAN WITH NUTRIENT INFO
    for attempt in range(3):
        logger.info(f"--- Filling with NutrientInfo (Attempt {attempt + 1}) ---")
        ingredient_master = IngredientMaster(weekly_plan)
        try:
            # Use ThreadPoolExecutor for parallel processing
            with ThreadPoolExecutor(max_workers=1) as executor:
                # Get unique ingredients and create futures for each
                unique_ingredients = ingredient_master.get_unique_ingredients()
                future_to_ingredient = {
                    executor.submit(ingredient_master.fetch_single_ingredient_info, ingredient): ingredient 
                    for ingredient in unique_ingredients
                }
                
                # Collect results as they complete
                results = {}
                for future in as_completed(future_to_ingredient):
                    ingredient = future_to_ingredient[future]
                    try:
                        data = future.result()
                        results[ingredient] = data
                        logger.info(f"Fetched data for {ingredient}")
                    except Exception as e:
                        logger.error(f"Error fetching {ingredient}: {e}")
                
                # Update the weekly plan with collected data
                weekly_plan = ingredient_master.update_plan_with_nutrition(results)
                logger.info("## Nutrient info filled successfully ##")
                break
        except Exception as e:
            logger.error(f"Error filling nutrient info: {e}")
            break
    
    assert isinstance(weekly_plan, WeeklyPlanWithTotals), "Final weekly_plan is not of type WeeklyPlanWithTotals"
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    # Compose final server format
    final_data = DietResponse(
        plan=weekly_plan,
        timestamp=timestamp
    )
    return final_data.model_dump()


# --- Run the MVP ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="localhost", port=1235)