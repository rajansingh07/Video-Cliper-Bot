"""Prompts, few-shot loader, and JSON schema for candidate scoring with SLM."""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

SLM_SYSTEM_PROMPT = (
    "You rate short video clips for TikTok/Reels. Score strictly from the transcript. "
    "Answer in JSON only."
)

SLM_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "hook": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "description": "1-5: does the first sentence grab attention",
        },
        "standalone": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "description": "1-5: understandable with no context",
        },
        "payoff": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "description": "1-5: finishes a complete idea",
        },
        "reject": {
            "type": "boolean",
            "description": "true if intro, outro, sponsor, greeting, filler, or cut off mid-thought",
        },
    },
    "required": ["hook", "standalone", "payoff", "reject"],
    "additionalProperties": False,
}

DEFAULT_FEWSHOT_PATH = Path(__file__).resolve().parent / "fewshot.json"


def load_fewshot_examples(fewshot_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Loads editable few-shot evaluation examples from JSON."""
    path = fewshot_path or DEFAULT_FEWSHOT_PATH
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list) and len(data) >= 2:
                    return data
        except Exception:
            pass

    # Safe built-in fallback if file is missing or invalid
    return [
        {
            "text": "Why do ninety percent of creators fail in their first month? The secret is they ignore the first three seconds.",
            "evaluation": {"hook": 5, "standalone": 4, "payoff": 4, "reject": False},
        },
        {
            "text": "Hey what is up everybody, welcome back to the channel, make sure to hit subscribe, sponsor NordVPN...",
            "evaluation": {"hook": 1, "standalone": 1, "payoff": 1, "reject": True},
        },
    ]


def build_user_prompt(text: str, fewshot_path: Optional[Path] = None) -> str:
    """Builds user prompt with guidelines, few-shot examples, and the candidate transcript."""
    examples = load_fewshot_examples(fewshot_path)
    ex_strings = []
    for idx, ex in enumerate(examples, start=1):
        ex_text = ex.get("text", "")
        ex_eval = json.dumps(ex.get("evaluation", {}))
        ex_strings.append(f'Example {idx}:\n"{ex_text}"\nResult: {ex_eval}')

    examples_block = "\n\n".join(ex_strings)

    return (
        "Rate hook (1-5: does the first sentence grab attention), "
        "standalone (1-5: understandable with no context), "
        "payoff (1-5: finishes a complete idea), "
        "reject (true if intro, outro, sponsor, greeting, filler, or cut off mid-thought).\n\n"
        f"{examples_block}\n\n"
        f"Now rate this: {text}"
    )
