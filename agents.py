from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.tools import Tool

# Assume your tool functions are defined in tools.py
from tools import fetch_user_data, fetch_nutritional_info

# --- Step 1: Configure the Ollama Provider ---
ollama_provider = OllamaProvider(
    base_url="http://192.168.1.179:11434/v1",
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
    # Be more explicit about the output format!
    instructions=(
        "You are a master nutritionist. Your task is to create a 7-day diet plan. "
        "You MUST call the `fetch_user_data` tool to get the user's profile before creating the plan. "
        "The final output must be a valid JSON object that strictly follows the `WeeklyPlan` schema."
    ),
    tools=[Tool(fetch_user_data)],
    # Give the model more chances to produce the correct output
    retries=3
)

validator_agent = Agent(
    model=validator_model,
    instructions=(
        "You are a strict diet validator. You must check a given WeeklyPlan against the user's goals. "
        "Use your tools to check nutritional info. "
        "Your final output MUST be a valid JSON object that strictly follows the `ValidationResult` schema."
    ),
    tools=[Tool(fetch_nutritional_info)],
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
