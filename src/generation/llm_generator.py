"""Grounded answer generation using the Google GenAI (Gemini) SDK."""

import os
from collections.abc import Sequence
from typing import Any

from dotenv import load_dotenv

from src.generation.prompts import SYSTEM_PROMPT, build_rag_prompt
from src.retrieval.retriever import Retriever, format_context

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_OUTPUT_TOKENS = 1024
NO_CONTEXT_MESSAGE = (
    "I could not find relevant information in the uploaded PDF(s) to answer that question."
)


def _extract_sources(results: Sequence[dict[str, Any]], snippet_len: int = 200) -> list[dict[str, Any]]:
    """Build a compact citation summary list from retrieval results."""
    sources: list[dict[str, Any]] = []
    for fallback_rank, item in enumerate(results, start=1):
        metadata = item.get("metadata", {}) or {}
        text = str(item.get("text", "")).strip()
        snippet = text[:snippet_len] + ("..." if len(text) > snippet_len else "")
        sources.append(
            {
                "rank": item.get("rank", fallback_rank),
                "source": metadata.get("source", "unknown"),
                "page": metadata.get("page"),
                "score": item.get("score"),
                "snippet": snippet,
            }
        )
    return sources


class GeminiGenerator:
    """Lazy-loading Gemini client for grounded RAG answer generation.

    Args:
        api_key: Optional explicit Gemini API key. When omitted, reads
            ``GEMINI_API_KEY`` (falling back to ``GOOGLE_API_KEY``) from the
            environment after calling ``python-dotenv``'s ``load_dotenv()``.
        model_name: Gemini model identifier (e.g., ``"gemini-3.5-flash-lite"``).
        temperature: Sampling temperature in ``[0.0, 2.0]``.
        max_output_tokens: Maximum number of tokens in the generated answer.
        system_instruction: System prompt enforcing grounded citations.
        client: Optional pre-built Google GenAI client (primarily for testing).

    Raises:
        ValueError: If configuration parameters are invalid.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        system_instruction: str = SYSTEM_PROMPT,
        client: Any | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not (0.0 <= temperature <= 2.0):
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}.")
        if max_output_tokens <= 0:
            raise ValueError(
                f"max_output_tokens must be a positive integer, got {max_output_tokens}."
            )

        self._api_key = api_key
        self.model_name = model_name.strip()
        self.temperature = float(temperature)
        self.max_output_tokens = int(max_output_tokens)
        self.system_instruction = system_instruction
        self._client = client

    def _resolve_api_key(self) -> str:
        """Resolve the Gemini API key from constructor input or environment."""
        if self._api_key and self._api_key.strip():
            return self._api_key.strip()

        load_dotenv()
        env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if env_key and env_key.strip():
            return env_key.strip()

        raise ValueError(
            "GEMINI_API_KEY is not set. Add it to your .env file or pass api_key explicitly."
        )

    def _get_client(self) -> Any:
        """Lazily initialize the ``google.genai.Client`` on first generation."""
        if self._client is None:
            from google import genai

            api_key = self._resolve_api_key()
            self._client = genai.Client(api_key=api_key)
        return self._client

    def generate(
        self,
        question: str,
        results: Sequence[dict[str, Any]],
        max_context_chars: int | None = None,
    ) -> dict[str, Any]:
        """Generate a grounded answer from retrieved chunks.

        When ``results`` yields empty context, returns :data:`NO_CONTEXT_MESSAGE`
        without making an API call.

        Args:
            question: Non-empty user question.
            results: Ranked chunk dictionaries returned by ``Retriever.retrieve``.
            max_context_chars: Optional character cap passed to ``format_context``.

        Returns:
            Dictionary with keys:
                - ``answer``: Generated answer text.
                - ``sources``: Compact list of citation metadata dicts.
                - ``model_name``: Gemini model identifier configured.
                - ``used_llm``: ``True`` if the Gemini API was called.

        Raises:
            ValueError: If ``question`` is empty or ``max_context_chars`` is invalid.
            RuntimeError: If the API call fails or returns an empty response.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        context = format_context(results, max_chars=max_context_chars)
        if not context:
            return {
                "answer": NO_CONTEXT_MESSAGE,
                "sources": [],
                "model_name": self.model_name,
                "used_llm": False,
            }

        prompt = build_rag_prompt(question=question, context=context)

        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=self.system_instruction,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )

        client = self._get_client()
        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            raise RuntimeError(f"Gemini generation failed: {exc}") from exc

        answer_text = (getattr(response, "text", None) or "").strip()
        if not answer_text:
            raise RuntimeError("Gemini returned an empty response.")

        return {
            "answer": answer_text,
            "sources": _extract_sources(results),
            "model_name": self.model_name,
            "used_llm": True,
        }


def answer_question(
    question: str,
    retriever: Retriever,
    generator: GeminiGenerator | None = None,
    top_k: int | None = None,
    min_score: float | None = None,
    max_context_chars: int | None = None,
) -> dict[str, Any]:
    """Run the full retrieve-then-generate RAG pipeline for a single question.

    Args:
        question: Non-empty user question.
        retriever: Configured :class:`src.retrieval.Retriever`.
        generator: Optional :class:`GeminiGenerator` (created with defaults if omitted).
        top_k: Optional override for number of chunks to retrieve.
        min_score: Optional override for minimum cosine similarity score.
        max_context_chars: Optional maximum character length for prompt context.

    Returns:
        Result dictionary produced by :meth:`GeminiGenerator.generate`.
    """
    retrieved = retriever.retrieve(question, top_k=top_k, min_score=min_score)
    active_generator = generator if generator is not None else GeminiGenerator()
    return active_generator.generate(
        question=question,
        results=retrieved,
        max_context_chars=max_context_chars,
    )
