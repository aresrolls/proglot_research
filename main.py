import asyncio
import logging
from agents import planner_agent, validator1_agent, validator2_agent, coder_agent
from models import ServerFormat, WeeklyPlan, ValidationResult
from tools import fetch_user_data, fetch_nutritional_info
import json

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_diet_workflow(user_id: str, plan_id: str) -> ServerFormat:
    """
    Runs the full agent workflow to generate and validate a diet plan.
    """
    logger.info(f"--- Starting workflow for {user_id} ---")

    # Initial context: just the user ID and a task
    user_details = json.dumps(fetch_user_data(user_id=user_id))
    feedback_context = ""

    # We'll limit retries to prevent infinite loops
    for attempt in range(3):
        logger.info(f"--- Planner (Attempt {attempt + 1}) ---")

        # 1. Call Planner Agent using run_sync
        plan_task = user_details + feedback_context
        # Use run_sync() for synchronous execution
        weekly_plan = planner_agent.run_sync(plan_task)

        logger.info(f"## Generated plan ##")

        # 2. Call Validator Agent using run_sync
        logger.info("--- Validator ---")
        # Use run_sync() for synchronous execution
        validation1 = validator1_agent.run_sync(
            f"Please validate this plan: {weekly_plan}",
            output_type=ValidationResult
        )

        logger.info(f"## Validation result: {validation1.output.status} ##")

        # 3. Conditional Logic
        if validation1.output.status == 'valid':
            # Success!
            return weekly_plan.output
        else:
            # Add feedback and loop back to the planner
            feedback_context = f" REPLANNING REQUIRED. Validator feedback: {validation1.notes}"
            continue
        


# --- Run the MVP ---
if __name__ == "__main__":
    final_plan_data = run_diet_workflow(user_id="user_mvp_123", plan_id="plan_abc_789")
    print(final_plan_data)
    logger.info("--- Final Server-Ready Output ---")
    logger.info(final_plan_data.model_dump_json(indent=2))

