"""
vector_store.py
---------------
Wraps FAISS IndexFlatL2 for building and querying a vector store
over document chunk embeddings.
"""

import numpy as np
import faiss

DEFAULT_TOP_K = 5


def build_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    """
    Build a FAISS IndexFlatL2 index from the provided embeddings.

    Vectors are L2-normalised before insertion so that inner-product
    distance approximates cosine similarity.

    Args:
        embeddings: A 2-D float32 NumPy array of shape (n_chunks, dim).

    Returns:
        A populated faiss.IndexFlatL2 index.
    """
    embeddings = np.array(embeddings, dtype=np.float32)

    # Normalise in-place so L2 distance ≈ cosine distance
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def search_index(
    index: faiss.IndexFlatL2,
    query_embedding: np.ndarray,
    chunks: list[str],
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    """
    Search the FAISS index for the top-k most similar chunks.

    Args:
        index:           A populated faiss.IndexFlatL2 index.
        query_embedding: Float32 array of shape (1, dim) for the query.
        chunks:          The original list of text chunks (parallel to index vectors).
        top_k:           Number of nearest neighbours to retrieve.

    Returns:
        A list of dicts sorted by ascending L2 distance (best match first):
        [{"rank": int, "chunk": str, "score": float}, ...]
        Invalid indices (idx == -1) are filtered out.
    """
    query_embedding = np.array(query_embedding, dtype=np.float32)

    # Normalise query to match index normalisation
    faiss.normalize_L2(query_embedding)

    distances, indices = index.search(query_embedding, top_k)

    results: list[dict] = []
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), start=1):
        if idx == -1:
            continue  # FAISS returns -1 when fewer results than top_k exist
        results.append(
            {
                "rank": rank,
                "chunk": chunks[idx],
                "score": float(dist),
            }
        )

    return results
