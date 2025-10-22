import asyncio
import logging
from agents import planner_agent, validator_agent, coder_agent
from models import ServerFormat, WeeklyPlan, ValidationResult
from tools import trim_plan

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_diet_workflow(user_id: str, plan_id: str) -> ServerFormat:
    """
    Runs the full agent workflow to generate and validate a diet plan.
    """
    logger.info(f"--- Starting workflow for {user_id} ---")

    # Initial context: just the user ID and a task
    user_task = f"Create a diet plan for user {user_id}."
    feedback_context = ""

    # We'll limit retries to prevent infinite loops
    for attempt in range(3):
        logger.info(f"--- Planner (Attempt {attempt + 1}) ---")

        # 1. Call Planner Agent using run_sync
        plan_task = user_task + feedback_context
        # Use run_sync() for synchronous execution
        weekly_plan = planner_agent.run_sync(plan_task, output_type=WeeklyPlan)

        logger.info(f"## Generated plan for {len(weekly_plan.plan)} days ##")

        # 2. Call Validator Agent using run_sync
        logger.info("--- Validator ---")
        # Use run_sync() for synchronous execution
        validation = validator_agent.run_sync(
            f"Please validate this plan: {weekly_plan.model_dump_json()}",
            output_type=ValidationResult
        )

        logger.info(f"## Validation result: {validation.status} ##")

        # 3. Conditional Logic
        if validation.status == 'approved':
            # Success! Break the loop and move to the coder.
            break
        elif validation.status == 'content_error':
            # Add feedback and loop back to the planner
            feedback_context = f" REPLANNING REQUIRED. Validator feedback: {validation.feedback}"
        elif validation.status == 'totals_error':
            # Run your Python logic, then loop to re-validate
            weekly_plan = trim_plan(weekly_plan)
            feedback_context = " Plan was trimmed due to totals error. Please re-validate this new plan."
    else:
        raise Exception("Failed to generate a valid plan after 3 attempts.")

        # 4. Call Coder Agent using run_sync
        logger.info("--- Coder ---")
        # Use run_sync() for synchronous execution
        server_data = coder_agent.run_sync(
            f"Format this plan for user_id '{user_id}' and plan_id '{plan_id}': {weekly_plan.model_dump_json()}",
            output_type=ServerFormat
        )

        logger.info(f"--- Workflow Complete for {user_id} ---")
        return server_data


# --- Run the MVP ---
if __name__ == "__main__":
    final_plan_data = run_diet_workflow(user_id="user_mvp_123", plan_id="plan_abc_789")
    logger.info("--- Final Server-Ready Output ---")
    logger.info(final_plan_data.model_dump_json(indent=2))

