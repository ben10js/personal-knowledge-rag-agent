# MetaCog-Minimal: Personal RAG Agent

**MetaCog-Minimal** is a lightweight **Retrieval-Augmented Generation (RAG)** system designed to act as a "Second Brain" agent. It connects a personal knowledge base (e.g., Obsidian markdown keys) with an LLM to answer questions based on your own notes.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/App-Streamlit-FF4B4B)
![LLM](https://img.shields.io/badge/LLM-Llama3_Korean-green)

## Key Features

*   **Semantic Search**: Uses `sentence-transformers` and **FAISS** to retrieve relevant context from markdown notes, going beyond simple keyword matching.
*   **Privacy-First RAG**: Designed to run with local knowledge bases. The context is injected into the LLM prompt dynamically.
*   **Interactive UI**: Built with **Streamlit** for a chemical chat interface.

## Project Structure

```text
personal-knowledge-rag-agent/
├── app.py                  # Streamlit Chat Interface
├── src/
│   ├── build_index.py      # Script to index markdown files (Embeddings)
│   ├── query_system.py     # Core RAG Logic (Retrieval + Generation)
│   └── llm.py              # LLM Wrapper
├── data/                   # Place your Markdown notes here
│   └── sample_notes/       # (Included) Dummy notes for demonstration
├── embeddings/             # Stores FAISS index and metadata
└── requirements.txt
```

## Setup & Usage

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Build Index
Before running the app, you must index your notes. This script reads all `.md` files in `data/`, generates embeddings, and saves the index to `embeddings/`.

```bash
python src/build_index.py
```
*Note: The repository includes sample notes in `data/sample_notes`. You can add your own notes to `data/` to test with your own data.*

### 3. GPU Support (Recommended)
For faster inference, a GPU is recommended.
- **Windows/Linux**: `pip install bitsandbytes>=0.43.2` works on both platforms now.

### 4. Run Application
Start the Streamlit interface:
```bash
streamlit run app.py
```

## Technology Stack

*   **LLM**: `MLP-KTLim/llama-3-Korean-Bllossom-8B` (Local 8-bit quantization)
*   **Embeddings**: `jhgan/ko-sroberta-multitask`
*   **Vector DB**: FAISS (Facebook AI Similarity Search)
*   **Frontend**: Streamlit
