# 🔍 AI-Powered Semantic Search System

A production-ready Streamlit application that lets you upload PDF documents and
query them using natural language. Powered by **sentence-transformers** embeddings
and a **FAISS** vector database for lightning-fast semantic similarity search.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        USER INTERFACE (Streamlit)                │
│                                                                  │
│   ┌───────────────┐          ┌──────────────────────────────┐   │
│   │    Sidebar    │          │         Main Area            │   │
│   │               │          │  ┌──────────┐ ┌───────────┐ │   │
│   │ [Upload PDFs] │          │  │ Tab 1:   │ │ Tab 2:    │ │   │
│   │ [Index Docs]  │          │  │ Search   │ │ Doc View  │ │   │
│   │ [Status Bar]  │          │  └──────────┘ └───────────┘ │   │
│   └───────┬───────┘          └──────────────────────────────┘   │
└───────────┼─────────────────────────────────────────────────────┘
            │ Upload + Index                   │ Query
            ▼                                  ▼
┌───────────────────────┐           ┌──────────────────────┐
│   INDEXING PIPELINE   │           │   SEARCH PIPELINE    │
│                       │           │                      │
│  ┌─────────────────┐  │           │  ┌────────────────┐  │
│  │  PDF Extractor  │  │           │  │  Query Embedder│  │
│  │  (PyPDF2)       │  │           │  │ (MiniLM-L6-v2) │  │
│  └────────┬────────┘  │           │  └───────┬────────┘  │
│           │           │           │          │            │
│  ┌────────▼────────┐  │           │  ┌───────▼────────┐  │
│  │  Text Chunker   │  │           │  │  FAISS Search  │  │
│  │  (sliding win.) │  │           │  │  (IndexFlatL2) │  │
│  └────────┬────────┘  │           │  └───────┬────────┘  │
│           │           │           │          │            │
│  ┌────────▼────────┐  │           │  ┌───────▼────────┐  │
│  │  Embedder       │  │           │  │  Ranked Results│  │
│  │ (MiniLM-L6-v2)  │  │           │  │  (top-k chunks)│  │
│  └────────┬────────┘  │           │  └────────────────┘  │
│           │           │           └──────────────────────┘
│  ┌────────▼────────┐  │
│  │  FAISS Index    │  │
│  │  (IndexFlatL2)  │  │
│  └─────────────────┘  │
└───────────────────────┘
            │
            ▼
    st.session_state
    (chunks + index persisted across interactions)
```

---

## 📁 Project Structure

```
semantic_search/
├── app.py                  # Main Streamlit application
├── utils/
│   ├── __init__.py
│   ├── pdf_extractor.py    # PDF text extraction (PyPDF2)
│   ├── chunker.py          # Sliding-window text chunking
│   ├── embedder.py         # Sentence-transformer embeddings
│   └── vector_store.py     # FAISS index build & search
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Prerequisites

- Python 3.10 or higher
- pip

### 2. Install dependencies

```bash
cd semantic_search
pip install -r requirements.txt
```

> **Note:** The first run will download the `all-MiniLM-L6-v2` model (~90 MB).
> This is cached locally by `sentence-transformers` for subsequent runs.

### 3. Run the application

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 🚀 How to Use

1. **Upload PDFs** — Click *Browse files* in the sidebar and select one or more
   PDF documents (text-selectable PDFs work best; scanned/image PDFs are not supported).

2. **Index Documents** — Click **⚡ Index Documents**. The app will:
   - Extract text from every page
   - Split it into 500-character overlapping chunks
   - Generate embeddings with `all-MiniLM-L6-v2`
   - Build a FAISS vector index

3. **Search** — Switch to the **🔎 Search** tab, type your natural language
   question, and click **Search**. The top-5 most semantically relevant chunks
   are displayed with relevance scores.

4. **Preview** — Use the **📄 Document Preview** tab to inspect the raw
   extracted text from each uploaded PDF.

---

## 🛠️ Tech Stack

| Component         | Technology                        | Purpose                              |
|-------------------|-----------------------------------|--------------------------------------|
| UI Framework      | Streamlit                         | Web application interface            |
| PDF Parsing       | PyPDF2                            | Text extraction from PDF pages       |
| Embedding Model   | sentence-transformers (MiniLM-L6-v2) | Convert text to semantic vectors  |
| Vector Database   | FAISS (faiss-cpu)                 | Fast approximate nearest-neighbour search |
| Numerical Ops     | NumPy                             | Array operations & type casting      |
| Language          | Python 3.10+                      | Core runtime                         |

---

## 🔮 Future Enhancements

- **Support for scanned PDFs** — Integrate OCR (e.g. `pytesseract`) to handle
  image-based PDFs.
- **Persistent vector store** — Serialize the FAISS index to disk so documents
  survive app restarts.
- **Metadata filtering** — Store per-chunk metadata (source file, page number)
  and allow filtering results by document.
- **Multi-modal search** — Extend to support DOCX, TXT, and HTML files.
- **Re-ranking** — Add a cross-encoder re-ranking step for higher precision.
- **Streaming answers** — Pipe top chunks into an LLM (e.g. Gemini, GPT-4) to
  generate synthesised answers rather than raw chunk retrieval.
- **Multi-user sessions** — Replace `st.session_state` with a shared backend
  (Redis + persistent FAISS) for production deployments.
- **Highlighting** — Highlight the exact sentence within the returned chunk that
  matches the query.
