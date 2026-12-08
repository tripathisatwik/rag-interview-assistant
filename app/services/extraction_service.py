from collections.abc import Callable
from pathlib import Path
import pymupdf

class DocumentExtractionError(Exception):
    pass

def _extract_txt(content: bytes) -> str:
    return content.decode("utf-8-sig")


def _extract_pdf(content: bytes) -> str:
    with pymupdf.open(stream=content, filetype="pdf") as doc:
        return "\n\n".join(page.get_text("text") for page in doc)


_EXTRACTORS: dict[str, Callable[[bytes], str]] = {
    ".txt": _extract_txt,
    ".pdf": _extract_pdf,
}


def extract_text(file_content: bytes, filename: str) -> str:
    """Extract normalized text from a PDF or TXT file."""
    if not file_content:
        raise DocumentExtractionError("The uploaded file is empty.")

    ext = Path(filename).suffix.lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise DocumentExtractionError(
            "Unsupported file format. Only PDF and TXT are supported."
        )

    try:
        text = extractor(file_content).strip()
    except Exception as exc:
        raise DocumentExtractionError(
            f"Could not extract text from {filename}."
        ) from exc

    if not text:
        raise DocumentExtractionError("No extractable text found in the document.")

    return text