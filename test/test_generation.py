"""Unit tests for Phase 7 Gemini answer generation and RAG prompting."""

from types import SimpleNamespace
from typing import Any

import pytest

import src.generation.llm_generator as llm_module
from src.generation import (
    DEFAULT_GEMINI_MODEL,
    NO_CONTEXT_MESSAGE,
    SYSTEM_PROMPT,
    GeminiGenerator,
    answer_question,
    build_rag_prompt,
)


class _FakeModels:
    """Stub for ``genai.Client().models``."""

    def __init__(self, response_text: str | None = "Variance is E[(X - mu)^2] [Source 1, page 119].", error: Exception | None = None) -> None:
        self.response_text = response_text
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.response_text)


class _FakeClient:
    """Stub for ``google.genai.Client``."""

    def __init__(self, response_text: str | None = "Variance is E[(X - mu)^2] [Source 1, page 119].", error: Exception | None = None) -> None:
        self.models = _FakeModels(response_text=response_text, error=error)


class _FakeRetriever:
    """Stub for ``src.retrieval.Retriever``."""

    def __init__(self, results: list[dict[str, Any]]) -> None:
        self.results = results
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        self.calls.append({"query": query, "top_k": top_k, "min_score": min_score})
        return self.results


def _sample_results() -> list[dict[str, Any]]:
    return [
        {
            "text": "The variance of a random variable X is E[(X - mu)^2].",
            "metadata": {"source": "walpole.pdf", "page": 119, "chunk_index": 0},
            "score": 0.8765,
            "rank": 1,
        }
    ]


class TestPrompts:
    """Tests for prompt construction helpers."""

    def test_build_rag_prompt_includes_context_and_question(self) -> None:
        prompt = build_rag_prompt("What is variance?", "[Source 1: walpole.pdf, page 119]\nVar(X) = ...")
        assert "Context:\n[Source 1: walpole.pdf, page 119]\nVar(X) = ..." in prompt
        assert "Question:\nWhat is variance?" in prompt
        assert prompt.endswith("Answer:")

    @pytest.mark.parametrize(("question", "context"), [("", "ctx"), ("   ", "ctx"), ("q", ""), ("q", "  ")])
    def test_build_rag_prompt_rejects_empty_inputs(self, question: str, context: str) -> None:
        with pytest.raises(ValueError):
            build_rag_prompt(question, context)


class TestGeminiGeneratorValidation:
    """Constructor and API-key validation tests."""

    def test_invalid_constructor_args_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="model_name"):
            GeminiGenerator(model_name="  ")
        with pytest.raises(ValueError, match="temperature"):
            GeminiGenerator(temperature=-0.1)
        with pytest.raises(ValueError, match="temperature"):
            GeminiGenerator(temperature=2.5)
        with pytest.raises(ValueError, match="max_output_tokens"):
            GeminiGenerator(max_output_tokens=0)

    def test_missing_api_key_raises_value_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(llm_module, "load_dotenv", lambda: None)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

        generator = GeminiGenerator()
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            generator._resolve_api_key()

    def test_resolves_api_key_from_gemini_or_google_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(llm_module, "load_dotenv", lambda: None)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-key")

        generator = GeminiGenerator()
        assert generator._resolve_api_key() == "dummy-google-key"

        monkeypatch.setenv("GEMINI_API_KEY", "dummy-gemini-key")
        assert generator._resolve_api_key() == "dummy-gemini-key"

    def test_empty_question_raises_value_error(self) -> None:
        generator = GeminiGenerator(client=_FakeClient())
        with pytest.raises(ValueError, match="question"):
            generator.generate("   ", _sample_results())


class TestGeminiGeneratorBehavior:
    """Generation, citation, and pipeline orchestration tests."""

    def test_empty_results_skips_llm_call(self) -> None:
        fake_client = _FakeClient()
        generator = GeminiGenerator(client=fake_client)

        result = generator.generate("What is kurtosis?", [])

        assert result == {
            "answer": NO_CONTEXT_MESSAGE,
            "sources": [],
            "model_name": DEFAULT_GEMINI_MODEL,
            "used_llm": False,
        }
        assert fake_client.models.calls == []

    def test_generate_sends_grounded_prompt_and_returns_sources(self) -> None:
        fake_client = _FakeClient()
        generator = GeminiGenerator(
            model_name="gemini-3.5-flash-lite",
            temperature=0.1,
            max_output_tokens=512,
            client=fake_client,
        )

        result = generator.generate("Define variance.", _sample_results())

        assert result["used_llm"] is True
        assert result["model_name"] == "gemini-3.5-flash-lite"
        assert "Source 1, page 119" in result["answer"]
        assert result["sources"] == [
            {
                "rank": 1,
                "source": "walpole.pdf",
                "page": 119,
                "score": 0.8765,
                "snippet": "The variance of a random variable X is E[(X - mu)^2].",
            }
        ]

        assert len(fake_client.models.calls) == 1
        call = fake_client.models.calls[0]
        assert call["model"] == "gemini-3.5-flash-lite"
        assert "[Source 1: walpole.pdf, page 119, score=0.8765]" in call["contents"]
        assert "Define variance." in call["contents"]
        assert call["config"].system_instruction == SYSTEM_PROMPT
        assert call["config"].temperature == 0.1
        assert call["config"].max_output_tokens == 512

    def test_empty_response_raises_runtime_error(self) -> None:
        generator = GeminiGenerator(client=_FakeClient(response_text="   "))
        with pytest.raises(RuntimeError, match="empty response"):
            generator.generate("Define variance.", _sample_results())

    def test_api_error_is_wrapped_in_runtime_error(self) -> None:
        generator = GeminiGenerator(client=_FakeClient(error=OSError("network down")))
        with pytest.raises(RuntimeError, match="Gemini generation failed"):
            generator.generate("Define variance.", _sample_results())

    def test_answer_question_connects_retriever_and_generator(self) -> None:
        retriever = _FakeRetriever(_sample_results())
        fake_client = _FakeClient()
        generator = GeminiGenerator(client=fake_client)

        output = answer_question(
            question="What is variance?",
            retriever=retriever,
            generator=generator,
            top_k=3,
            min_score=0.4,
            max_context_chars=500,
        )

        assert retriever.calls == [
            {"query": "What is variance?", "top_k": 3, "min_score": 0.4}
        ]
        assert output["used_llm"] is True
        assert output["sources"][0]["page"] == 119
