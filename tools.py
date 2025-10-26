import logging
import json
from typing import Dict, Optional
from models import WeeklyPlan

logger = logging.getLogger(__name__)


def fetch_user_data(user_id: str) -> Optional[Dict]:
    """Fetches the user's profile from the stub data file."""
    logger.info(f"Tool: Fetching data for {user_id}")
    try:
        with open('user_data.json', 'r') as f:
            users = json.load(f)
        user = next((u for u in users if u['id'] == user_id), None)
        if user:
            return user
        else:
            logger.warning(f"User '{user_id}' not found in user_data.json.")
            return None
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.error(f"Could not load or parse user_data.json: {e}")
        return None


def fetch_nutritional_info(meal_name: str) -> Dict:
    """Fetches nutritional data for a given meal from the USDA database."""
    print(f"Tool: Fetching nutrition for {meal_name}")
    # This would call the real USDA API
    if "chicken" in meal_name.lower():
        return {"calories": 300, "protein": 35, "fat": 15}
    else:
        return {"calories": 400, "protein": 20, "fat": 10}

# This is your business logic, not an AI tool
def trim_plan(plan: WeeklyPlan) -> WeeklyPlan:
    """A simple function to trim a plan that exceeds calorie totals."""
    print("Logic: Trimming plan...")
    # This would contain your logic for trimming portions
    return plan