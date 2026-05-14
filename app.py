"""
app.py
------
Main entry point for the AI-Powered Semantic Search System built with Streamlit.

Workflow:
    1. User uploads PDF documents via the sidebar.
    2. Text is extracted, chunked, and embedded using sentence-transformers.
    3. Embeddings are stored in a FAISS IndexFlatL2 vector database.
    4. User submits a natural language query.
    5. The query is embedded and the top-k semantically similar chunks
       are retrieved and displayed.
"""

import os

# Must be set before importing transformers / sentence-transformers
# to force PyTorch backend and bypass the Keras 3 compatibility check.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st

from utils.pdf_extractor import extract_text_from_pdf
from utils.chunker import chunk_text
from utils.embedder import generate_embeddings, embed_query, EMBEDDING_MODEL_NAME
from utils.vector_store import build_index, search_index

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
APP_TITLE = "🔍 AI Semantic Search System"
TOP_K = 5
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🔍",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark, polished look
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── Background ── */
    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        color: #e2e8f0;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.04);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(10px);
    }

    /* ── Cards / result blocks ── */
    .result-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 14px;
        backdrop-filter: blur(6px);
        transition: border-color 0.2s ease;
    }
    .result-card:hover {
        border-color: rgba(139, 92, 246, 0.6);
    }

    /* ── Rank badge ── */
    .rank-badge {
        display: inline-block;
        background: linear-gradient(90deg, #7c3aed, #4f46e5);
        color: #fff;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 3px 12px;
        border-radius: 999px;
        margin-bottom: 8px;
        letter-spacing: 0.05em;
    }

    /* ── Score pill ── */
    .score-pill {
        display: inline-block;
        background: rgba(139, 92, 246, 0.15);
        border: 1px solid rgba(139, 92, 246, 0.4);
        color: #c4b5fd;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 2px 10px;
        border-radius: 999px;
        margin-left: 10px;
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 1.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #a78bfa, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }

    /* ── Expander override ── */
    details summary {
        font-size: 0.9rem;
        color: #a5b4fc;
    }

    /* ── Stat bar ── */
    .stat-bar {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 8px;
        padding: 10px 16px;
        font-size: 0.82rem;
        color: #94a3b8;
        letter-spacing: 0.03em;
        margin-bottom: 18px;
    }
    .stat-bar span {
        color: #c4b5fd;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------
if "all_chunks" not in st.session_state:
    st.session_state.all_chunks: list[str] = []
if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None
if "indexed" not in st.session_state:
    st.session_state.indexed: bool = False
if "doc_texts" not in st.session_state:
    st.session_state.doc_texts: dict[str, str] = {}

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<h1 style='font-size:1.4rem; font-weight:700; color:#a78bfa;'>"
        "🔍 Semantic Search</h1>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='font-size:0.85rem; color:#94a3b8;'>"
        "Upload PDFs, index them with AI embeddings, then query semantically."
        "</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    uploaded_files = st.file_uploader(
        "📂 Upload PDF Documents",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can upload one or more PDF files.",
    )

    st.divider()

    index_btn = st.button(
        "⚡ Index Documents",
        use_container_width=True,
        type="primary",
        disabled=(not uploaded_files),
    )

    # Status display
    if st.session_state.indexed:
        st.success(
            f"✅ **{len(st.session_state.all_chunks)}** chunks indexed",
            icon="🗄️",
        )
        st.markdown(
            f"<div class='stat-bar'>Model: <span>{EMBEDDING_MODEL_NAME}</span> &nbsp;|&nbsp; "
            f"Vector DB: <span>FAISS</span> &nbsp;|&nbsp; "
            f"Chunks: <span>{len(st.session_state.all_chunks)}</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("No documents indexed yet.", icon="ℹ️")

# ---------------------------------------------------------------------------
# Indexing logic (triggered by sidebar button)
# ---------------------------------------------------------------------------
if index_btn and uploaded_files:
    with st.spinner("📄 Extracting text, chunking, and building vector index…"):
        all_chunks: list[str] = []
        doc_texts: dict[str, str] = {}

        for pdf_file in uploaded_files:
            raw_text = extract_text_from_pdf(pdf_file)
            if not raw_text.strip():
                st.warning(
                    f"⚠️ Could not extract text from **{pdf_file.name}**. "
                    "The PDF may be scanned/image-based.",
                    icon="⚠️",
                )
                continue
            doc_texts[pdf_file.name] = raw_text
            chunks = chunk_text(raw_text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
            all_chunks.extend(chunks)

        if not all_chunks:
            st.error(
                "❌ No text could be extracted from the uploaded files. "
                "Please check that your PDFs contain selectable text.",
            )
        else:
            embeddings = generate_embeddings(all_chunks)
            faiss_index = build_index(embeddings)

            st.session_state.all_chunks = all_chunks
            st.session_state.faiss_index = faiss_index
            st.session_state.indexed = True
            st.session_state.doc_texts = doc_texts

            st.success(
                f"🎉 Successfully indexed **{len(all_chunks)}** chunks "
                f"from **{len(doc_texts)}** document(s)!",
            )
            st.rerun()

# ---------------------------------------------------------------------------
# Main content area — two tabs
# ---------------------------------------------------------------------------
tab_search, tab_preview = st.tabs(["🔎 Search", "📄 Document Preview"])

# ── TAB 1: Search ──────────────────────────────────────────────────────────
with tab_search:
    st.markdown(
        "<div class='section-header'>Semantic Search</div>", unsafe_allow_html=True
    )
    st.markdown(
        "<p style='color:#94a3b8; font-size:0.9rem; margin-bottom:1.2rem;'>"
        "Ask anything about your uploaded documents in plain English.</p>",
        unsafe_allow_html=True,
    )

    if not st.session_state.indexed:
        st.info(
            "**Getting started:**\n\n"
            "1. Upload one or more PDF files using the sidebar.\n"
            "2. Click **⚡ Index Documents** to extract and embed the text.\n"
            "3. Type your question below and click **Search**.",
            icon="💡",
        )
    else:
        # Stat bar
        st.markdown(
            f"<div class='stat-bar'>"
            f"Model: <span>{EMBEDDING_MODEL_NAME}</span> &nbsp;|&nbsp; "
            f"Vector DB: <span>FAISS (IndexFlatL2)</span> &nbsp;|&nbsp; "
            f"Chunks indexed: <span>{len(st.session_state.all_chunks)}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        col_input, col_btn = st.columns([5, 1])
        with col_input:
            query = st.text_input(
                "Your question",
                placeholder="e.g. What are the main conclusions of the paper?",
                label_visibility="collapsed",
            )
        with col_btn:
            search_btn = st.button("Search", type="primary", use_container_width=True)

        if search_btn:
            if not query.strip():
                st.warning("Please enter a query before searching.", icon="⚠️")
            else:
                with st.spinner("🔎 Searching the vector index…"):
                    q_embedding = embed_query(query)
                    results = search_index(
                        st.session_state.faiss_index,
                        q_embedding,
                        st.session_state.all_chunks,
                        top_k=TOP_K,
                    )

                if not results:
                    st.error("No results found. Try a different query.", icon="❌")
                else:
                    st.markdown(
                        f"<p style='color:#94a3b8; font-size:0.85rem; margin-bottom:1rem;'>"
                        f"Showing top <strong style='color:#c4b5fd'>{len(results)}</strong> results "
                        f"for: <em style='color:#e2e8f0'>\"{query}\"</em></p>",
                        unsafe_allow_html=True,
                    )

                    for result in results:
                        rank = result["rank"]
                        score = result["score"]
                        chunk = result["chunk"]

                        st.markdown(
                            f"<div class='result-card'>"
                            f"<span class='rank-badge'>#{rank} Match</span>"
                            f"<span class='score-pill'>Score: {score:.4f}</span>",
                            unsafe_allow_html=True,
                        )
                        with st.expander("📖 View matched text", expanded=(rank == 1)):
                            st.markdown(
                                f"<p style='font-size:0.88rem; color:#cbd5e1; line-height:1.7;'>{chunk}</p>",
                                unsafe_allow_html=True,
                            )
                        st.markdown("</div>", unsafe_allow_html=True)

# ── TAB 2: Document Preview ────────────────────────────────────────────────
with tab_preview:
    st.markdown(
        "<div class='section-header'>Document Preview</div>", unsafe_allow_html=True
    )
    st.markdown(
        "<p style='color:#94a3b8; font-size:0.9rem; margin-bottom:1.2rem;'>"
        "Browse the raw extracted text from each uploaded PDF.</p>",
        unsafe_allow_html=True,
    )

    if not st.session_state.doc_texts:
        st.info(
            "No documents have been indexed yet. "
            "Upload and index PDFs from the sidebar to preview them here.",
            icon="📂",
        )
    else:
        for doc_name, doc_text in st.session_state.doc_texts.items():
            with st.expander(f"📄 {doc_name}", expanded=False):
                st.text_area(
                    label=doc_name,
                    value=doc_text,
                    height=400,
                    label_visibility="collapsed",
                )
