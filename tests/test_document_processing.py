from collections.abc import Callable
from typing import Any

import pytest

from app.services.chunking_service import fixed_size_chunking, recursive_chunking
from app.services.extraction_service import DocumentExtractionError, extract_text


def test_extract_txt() -> None:
    result = extract_text(b"Hello world. This is a test.", "sample.txt")
    assert result == "Hello world. This is a test."


@pytest.mark.parametrize(
    ("content", "filename"),
    [
        (b"content", "sample.docx"),
        (b"", "empty.txt"),
    ],
)
def test_extract_text_invalid_input(content: bytes, filename: str) -> None:
    with pytest.raises(DocumentExtractionError):
        extract_text(content, filename)


def test_fixed_chunking() -> None:
    chunks = fixed_size_chunking("A" * 100, chunk_size=30, overlap=5)

    assert len(chunks) == 4
    assert all(len(c.content) <= 30 for c in chunks)
    assert chunks[0].content[-5:] == chunks[1].content[:5]


def test_recursive_chunking() -> None:
    text = (
        "Introduction paragraph.\n\n"
        "Second paragraph explains the topic.\n\n"
        "Third paragraph contains more information."
    )
    chunks = recursive_chunking(text, chunk_size=50, overlap=10)

    assert len(chunks) > 1
    assert all(len(c.content) <= 50 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


@pytest.mark.parametrize(
    ("chunker", "text", "kwargs"),
    [
        (fixed_size_chunking, "Hello world", {"chunk_size": 0}),
        (fixed_size_chunking, "Hello world", {"chunk_size": 10, "overlap": 10}),
        (recursive_chunking, "   ", {}),
    ],
)
def test_chunking_invalid_params(
    chunker: Callable[..., Any],
    text: str,
    kwargs: dict[str, int],
) -> None:
    with pytest.raises(ValueError):
        chunker(text, **kwargs)