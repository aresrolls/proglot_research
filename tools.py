from typing import Dict
from models import WeeklyPlan

def fetch_user_data(user_id: str) -> Dict:
    """Fetches the user's profile, including allergies, goals, and history."""
    print(f"Tool: Fetching data for {user_id}")
    # In a real app, this would query your database
    return {
        "id": user_id,
        "allergies": "none",
        "calories": 2000,
        "height": 180,
        "Country": "Russia/Saint-Petersbourg",
        "preferences": "prefers chicken over fish",
        "history": "Ate a lot of pasta last week."
    }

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