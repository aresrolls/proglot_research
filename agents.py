from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.tools import Tool

# Assume your tool functions are defined in tools.py
from tools import fetch_user_data, fetch_nutritional_info

# --- Step 1: Configure the Ollama Provider ---
ollama_provider = OllamaProvider(
    base_url="http://127.0.0.1:1234/v1",
)

# --- Step 2: Define the Model Name ---
LLAMA_MODEL_NAME = "gpt-oss:20b"

# --- Step 3: Create Model Instances ---
planner_model = OpenAIChatModel(
    model_name=LLAMA_MODEL_NAME,
    provider=ollama_provider,
)

validator_model = OpenAIChatModel(
    model_name=LLAMA_MODEL_NAME,
    provider=ollama_provider,
    # temperature=0.1,
)

coder_model = OpenAIChatModel(
    model_name=LLAMA_MODEL_NAME,
    provider=ollama_provider,
    # temperature=0.0,
)

# --- Step 4: Create Agents with Retries and Improved Prompts ---

planner_agent = Agent(
    model=planner_model,
    instructions=(
        "You are a master nutritionist. Generate a 7‑day diet plan as a plain string."
        "You will receive the user's profile in the prompt. Do not call any tools."
    ),
    retries=3
)

validator1_agent = Agent(
    model=validator_model,
    instructions=(
        "You are a strict diet validator. Check the plan against user goals and return a "
        "`ValidationResult` JSON with `status` ('valid'/'invalid') and optional `notes`."
    ),
    retries=3
)

totals_agent = Agent(
    model=coder_model,  # can reuse the same model or a dedicated one
    instructions=(
        "Take the diet plan string, call `fetch_nutritional_info` for each meal, "
        "and return the plan as a JSON string with nutrient totals added."
    ),
    tools=[Tool(fetch_nutritional_info)],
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
coder_agent = Agent(
    model=coder_model,
    instructions=(
        "You are a data formatting bot. Convert the given WeeklyPlan into the required ServerFormat JSON structure. "
        "Add the provided user_id and plan_id. Your output MUST be a valid JSON object."
    ),
    retries=3
)
