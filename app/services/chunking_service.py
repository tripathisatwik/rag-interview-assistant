from dataclasses import dataclass

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True, slots=True)
class TextChunk:
    index: int
    content: str
    start_char: int
    end_char: int


def _validate_params(text: str, chunk_size: int, overlap: int) -> None:
    if not text.strip():
        raise ValueError("Text cannot be empty.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if not (0 <= overlap < chunk_size):
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")


def _make_chunk(source: str, content: str, existing: list[TextChunk]) -> TextChunk:
    search_from = 0
    if existing:
        prev = existing[-1]
        search_from = max(prev.start_char + 1, prev.end_char - len(content))

    start = source.find(content, search_from)
    if start == -1:
        start = source.find(content)
    if start == -1:
        raise ValueError("Could not locate chunk in source text.")

    return TextChunk(
        index=len(existing),
        content=content,
        start_char=start,
        end_char=start + len(content),
    )


def _build_chunks(
    text: str,
    pieces: list[str],
    chunk_size: int,
    overlap: int,
) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    current = ""

    for piece in pieces:
        if not piece:
            continue

        if len(current) + len(piece) <= chunk_size:
            current += piece
            continue

        if current:
            chunks.append(_make_chunk(text, current, chunks))

        retained = min(overlap, chunk_size - len(piece))
        current = (current[-retained:] if retained > 0 else "") + piece

    if current:
        chunks.append(_make_chunk(text, current, chunks))

    return chunks


def _recursive_split(
    text: str,
    chunk_size: int,
    separators: tuple[str, ...],
) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text else []

    if not separators or not separators[0]:
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]

    sep, rest = separators[0], separators[1:]
    if sep not in text:
        return _recursive_split(text, chunk_size, rest)

    pieces: list[str] = []
    parts = text.split(sep)

    for i, part in enumerate(parts):
        if not part:
            continue

        segment = f"{part}{sep}" if i < len(parts) - 1 else part
        if len(segment) <= chunk_size:
            pieces.append(segment)
        else:
            pieces.extend(_recursive_split(segment, chunk_size, rest))

    return pieces


def fixed_size_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[TextChunk]:
    """Split text into fixed-size character windows with overlap."""
    _validate_params(text, chunk_size, overlap)

    chunks: list[TextChunk] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            TextChunk(
                index=len(chunks),
                content=text[start:end],
                start_char=start,
                end_char=end,
            )
        )
        if end == len(text):
            break
        start = end - overlap

    return chunks


def recursive_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> list[TextChunk]:
    """Split text recursively along paragraph, line, sentence, and word boundaries."""
    _validate_params(text, chunk_size, overlap)
    pieces = _recursive_split(text, chunk_size, DEFAULT_SEPARATORS)
    return _build_chunks(text, pieces, chunk_size, overlap)