"""LLM generation package powered by Google GenAI (Gemini)."""

from src.generation.llm_generator import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_TEMPERATURE,
    NO_CONTEXT_MESSAGE,
    GeminiGenerator,
    answer_question,
)
from src.generation.prompts import SYSTEM_PROMPT, build_rag_prompt

__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_TEMPERATURE",
    "NO_CONTEXT_MESSAGE",
    "SYSTEM_PROMPT",
    "GeminiGenerator",
    "answer_question",
    "build_rag_prompt",
]
