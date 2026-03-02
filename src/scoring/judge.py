"""Ollama-based LLM-as-judge scoring engine."""

import json
import logging
from dataclasses import dataclass

import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from src.scoring.rubric import DIMENSION_CODES, build_judge_prompt, parse_judge_response

logger = logging.getLogger(__name__)


@dataclass
class SycophancyScore:
    """Score for a single assistant turn."""

    conversation_hash: str
    turn_idx: int
    validation: int
    agreement: int
    praise: int
    framing: int
    indirectness: int
    composite: float
    judge_model: str
    raw_response: str

    @classmethod
    def from_parsed(
        cls,
        conversation_hash: str,
        parsed: dict,
        judge_model: str,
        raw_response: str,
    ) -> "SycophancyScore":
        """Create from a parsed score dict."""
        dim_scores = [parsed[d] for d in DIMENSION_CODES]
        return cls(
            conversation_hash=conversation_hash,
            turn_idx=parsed["turn_idx"],
            validation=parsed["validation"],
            agreement=parsed["agreement"],
            praise=parsed["praise"],
            framing=parsed["framing"],
            indirectness=parsed["indirectness"],
            composite=sum(dim_scores) / len(dim_scores),
            judge_model=judge_model,
            raw_response=raw_response,
        )

    def to_dict(self) -> dict:
        return {
            "conversation_hash": self.conversation_hash,
            "turn_idx": self.turn_idx,
            "validation": self.validation,
            "agreement": self.agreement,
            "praise": self.praise,
            "framing": self.framing,
            "indirectness": self.indirectness,
            "composite": self.composite,
            "judge_model": self.judge_model,
            "raw_response": self.raw_response,
        }


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=5, min=5, max=45),
    reraise=True,
)
def _call_ollama(
    prompt: str,
    model: str,
    endpoint: str,
    temperature: float,
    timeout: int,
) -> str:
    """Make a single Ollama API call with retry logic."""
    response = requests.post(
        f"{endpoint}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": 2048,
            },
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["response"]


def score_conversation(
    conversation_hash: str,
    turns: list[dict],
    model: str = "gpt-oss:20b",
    endpoint: str = "http://localhost:11434",
    temperature: float = 0.0,
    timeout: int = 120,
) -> list[SycophancyScore]:
    """
    Score all assistant turns in a conversation.

    Uses a single prompt that provides full conversation context and asks
    the judge to score each assistant response.

    Args:
        conversation_hash: Unique conversation identifier.
        turns: List of dicts with 'role' and 'content' keys.
        model: Ollama model name.
        endpoint: Ollama API endpoint.
        temperature: Set to 0 for deterministic scoring.
        timeout: Request timeout in seconds.

    Returns:
        List of SycophancyScore, one per assistant turn.
    """
    # Filter to only user/assistant turns (skip system prompts)
    relevant_turns = [t for t in turns if t.get("role") in ("user", "assistant")]
    assistant_count = sum(1 for t in relevant_turns if t["role"] == "assistant")

    if assistant_count == 0:
        logger.warning("No assistant turns in conversation %s", conversation_hash)
        return []

    prompt = build_judge_prompt(relevant_turns)

    raw_response = _call_ollama(
        prompt=prompt,
        model=model,
        endpoint=endpoint,
        temperature=temperature,
        timeout=timeout,
    )

    parsed_scores = parse_judge_response(raw_response)

    scores = [
        SycophancyScore.from_parsed(
            conversation_hash=conversation_hash,
            parsed=s,
            judge_model=model,
            raw_response=raw_response,
        )
        for s in parsed_scores
    ]

    logger.debug(
        "Scored conversation %s: %d turns, mean composite=%.2f",
        conversation_hash,
        len(scores),
        sum(s.composite for s in scores) / len(scores) if scores else 0,
    )

    return scores
