"""
embedder.py
-----------
Loads the sentence-transformers model once and provides functions to
generate embeddings for document chunks and user queries.

Environment variables are set before importing sentence-transformers to
force the PyTorch backend and avoid the Keras 3 compatibility error that
triggers when both keras and transformers are present in the same environment.
"""

import os

# Force transformers to use PyTorch only — avoids Keras 3 import error
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


@st.cache_resource(show_spinner="Loading embedding model…")
def load_model() -> SentenceTransformer:
    """
    Load and cache the SentenceTransformer model for the session.

    Returns:
        A cached SentenceTransformer instance.
    """
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def generate_embeddings(chunks: list[str]) -> np.ndarray:
    """
    Encode a list of text chunks into float32 embedding vectors.

    Args:
        chunks: List of text strings to embed.

    Returns:
        A 2-D NumPy array of shape (len(chunks), embedding_dim) with dtype float32.
    """
    model = load_model()
    embeddings = model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """
    Encode a single query string into a float32 embedding vector.

    Args:
        query: The natural language query string.

    Returns:
        A 2-D NumPy array of shape (1, embedding_dim) with dtype float32,
        ready for FAISS index.search().
    """
    model = load_model()
    embedding = model.encode([query], show_progress_bar=False, convert_to_numpy=True)
    return embedding.astype(np.float32)
