from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MAX_PROMPT_LENGTH = 500


def normalize_prompt(prompt: str) -> str:
    if not isinstance(prompt, str):
        raise ValueError("Prompt must be a string.")

    prompt = prompt.strip()

    if not 3 <= len(prompt) <= MAX_PROMPT_LENGTH:
        raise ValueError(
            f"Prompt must contain between 3 and {MAX_PROMPT_LENGTH} characters."
        )

    return prompt
