"""Prompt templates for grounded statistics textbook question answering."""

SYSTEM_PROMPT = """You are a precise statistics tutor answering questions from uploaded PDF textbooks.

Rules:
1. Answer using ONLY the provided context excerpts. Do not invent facts, formulas, or page numbers.
2. Cite supporting excerpts inline using the format [Source N, page X] (or [Source N] if no page is given).
3. If the provided context does not contain enough information to answer the question, state that clearly instead of guessing.
4. Keep explanations clear, concise, and mathematically accurate. Use clean notation when presenting equations."""


def build_rag_prompt(question: str, context: str) -> str:
    """Build the user prompt combining retrieved context and a question.

    Args:
        question: Non-empty user question.
        context: Formatted context string from ``src.retrieval.format_context``.

    Returns:
        Prompt string ready to send to the Gemini model.

    Raises:
        ValueError: If ``question`` or ``context`` is empty/whitespace.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string.")
    if not isinstance(context, str) or not context.strip():
        raise ValueError("context must be a non-empty string.")

    return (
        "Context:\n"
        f"{context.strip()}\n\n"
        "Question:\n"
        f"{question.strip()}\n\n"
        "Answer:"
    )
