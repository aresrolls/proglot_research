import asyncio
import logging
import json
from agents import planner_agent, validator_agent, coder_agent
from models import ServerFormat, WeeklyPlan, ValidationResult
from tools import trim_plan, fetch_user_data

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def run_diet_workflow(user_id: str, plan_id: str) -> ServerFormat:
    """
    Runs the full agent workflow to generate and validate a diet plan.
    """
    logger.info(f"--- Starting workflow for {user_id} ---")

    # Fetch user data at the beginning
    user_data = fetch_user_data(user_id)
    if not user_data:
        raise Exception(f"Could not retrieve data for user {user_id}")
    user_data_json = json.dumps(user_data, indent=2)

    # Initial context with user data
    user_task = (
        f"Create a diet plan for a user with the following profile:\n"
        f"{user_data_json}"
    )
    feedback_context = ""

    # We'll limit retries to prevent infinite loops
    for attempt in range(3):
        logger.info(f"--- Planner (Attempt {attempt + 1}) ---")

        # 1. Call Planner Agent
        plan_task = user_task + feedback_context
        weekly_plan = planner_agent.run_sync(plan_task)

        logger.info(f"## Generated plan: {weekly_plan} ##")

        # 2. Call Validator Agent
        logger.info("--- Validator ---")
        # The validator needs the user data as well to check against goals
        validation_prompt = (
            f"Please validate this plan:\n{weekly_plan}\n\n"
            f"Against this user's profile:\n{user_data_json}"
        )
        validation = validator_agent.run_sync(validation_prompt)

        logger.info(f"## Validation result: {validation['status']} ##")

        # 3. Conditional Logic
        if validation['status'] == 'approved':
            # Success! Break the loop and move to the coder.
            break
        elif validation['status'] == 'content_error':
            # Add feedback and loop back to the planner
            feedback_context = f" REPLANNING REQUIRED. Validator feedback: {validation.feedback}"
        elif validation['status'] == 'totals_error':
            # Run your Python logic, then loop to re-validate
            weekly_plan = trim_plan(weekly_plan)
            feedback_context = " Plan was trimmed due to totals error. Please re-validate this new plan."
    else:
        raise Exception("Failed to generate a valid plan after 3 attempts.")
    #
    # # 4. Call Coder Agent
    # logger.info("--- Coder ---")
    # coder_prompt = (
    #     f"Format this plan for user_id '{user_id}' and plan_id '{plan_id}':\n"
    #     f"{weekly_plan}"
    # )
    # server_data = coder_agent.run_sync(coder_prompt)

    logger.info(f"--- Workflow Complete for {user_id} ---")
    return weekly_plan


# --- Run the MVP ---
if __name__ == "__main__":
    final_plan_data = run_diet_workflow(user_id="user_mvp_123", plan_id="plan_abc_789")
    logger.info("--- Final Server-Ready Output ---")
    logger.info(final_plan_data)

