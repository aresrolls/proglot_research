import json
import outlines
from outlines.models import Ollama
import ollama
from models import WeeklyPlan, ValidationResult, ServerFormat

# --- Step 1: Define Model and Server Details ---
# NOTE: Please ensure this model name matches exactly what you have in Ollama.
MODEL_NAME = "llama3.2"
OLLAMA_BASE_URL = "http://10.42.0.54:11434"

client = ollama.Client(
    host="10.42.0.54:11434"
)


# --- Step 2: Create a Reusable ConstrainedAgent Class ---
class ConstrainedAgent:
    """An agent that uses outlines to generate structured JSON output."""

    def __init__(self, client, schema_class, instructions):
        # Connect to the Ollama server using the outlines.models.openai adapter
        self.model = Ollama(
            client,
            MODEL_NAME,
        )
        self.schema = schema_class
        self.instructions = instructions

    def run_sync(self, prompt: str, **kwargs):
        """
        Runs the generation process synchronously.
        The provided prompt is combined with the agent's instructions.
        """
        full_prompt = f"{self.instructions}\n\n---\n\n{prompt}"
        # The generator produces a Pydantic model instance directly
        result = self.model(full_prompt, self.schema)
        return json.loads(result)


# --- Step 3: Instantiate Agents for Each Task ---

planner_agent = ConstrainedAgent(
    client=client,
    schema_class=WeeklyPlan,
    instructions=(
        "You are a master nutritionist. Your task is to create a 7-day diet plan. "
        "The user's profile and preferences are included in the prompt. "
        "The final output must be a valid JSON object that strictly follows the `WeeklyPlan` schema."
    )
)

validator_agent = ConstrainedAgent(
    client=client,
    schema_class=ValidationResult,
    instructions=(
        "You are a strict diet validator. You must check a given WeeklyPlan against the user's goals, "
        "which are included in the user profile in the prompt. "
        "Your final output MUST be a valid JSON object that strictly follows the `ValidationResult` schema."
    )
)

coder_agent = ConstrainedAgent(
    client=client,
    schema_class=ServerFormat,
    instructions=(
        "You are a data formatting bot. Convert the given WeeklyPlan into the required ServerFormat JSON structure. "
        "Add the provided user_id and plan_id from the prompt. Your output MUST be a valid JSON object."
    )
)
