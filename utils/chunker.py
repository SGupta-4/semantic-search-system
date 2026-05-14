"""
chunker.py
----------
Splits a long document string into overlapping text chunks using a
sliding window strategy to preserve context at chunk boundaries.
"""

DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 50


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[str]:
    """
    Split text into overlapping chunks using a sliding window.

    Args:
        text:       The full document text to chunk.
        chunk_size: Maximum number of characters per chunk.
        overlap:    Number of characters to overlap between consecutive chunks,
                    preserving boundary context.

    Returns:
        A list of non-empty string chunks.
    """
    if not text or not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]

        # Only keep non-empty / non-whitespace chunks
        if chunk.strip():
            chunks.append(chunk.strip())

        # Advance start by (chunk_size - overlap) to create the sliding window
        step = chunk_size - overlap
        if step <= 0:
            step = chunk_size  # Guard against bad overlap values
        start += step

    return chunks
