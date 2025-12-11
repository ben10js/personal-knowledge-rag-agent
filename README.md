# Personal Knowledge RAG Agent (Llama-3 Local)

## Overview
This project is a **Local Retrieval-Augmented Generation (RAG)** system designed to query a personal knowledge base (Obsidian Markdown notes) without relying on external cloud APIs. It utilizes a quantized **Korean Llama-3 model (8B)** running locally on consumer hardware to answer questions based on private notes. The core goal was to build a secure, privacy-preserving AI assistant that "reads" personal thoughts and reflects back patterns across diaries and notes so that the user can understand values, emotions, and decisions more clearly over time.

<img width="670" height="828" alt="image" src="https://github.com/user-attachments/assets/9e1cf8fd-47a0-4569-99f4-970abab376c6" />


## Data
- **Source**: Personal Obsidian Vault (Markdown files).
- **Processing**: Text was chunked (512 tokens) and indexed using dense vector embeddings.

## Methods
- **Local LLM**: Integrated **`MLP-KTLim/llama-3-Korean-Bllossom-8B`**, optimized with **4-bit Quantization (NF4)** via `bitsandbytes` to fit within 6GB VRAM.
- **RAG Pipeline**:
  - **Embedding**: `jhgan/ko-sroberta-multitask` for high-quality Korean semantic vectorization.
  - **Vector Store**: **FAISS (Facebook AI Similarity Search)** for efficient dense retrieval.
  - **Prompt Engineering**: Custom system prompts to ground the LLM's answers strictly in the retrieved context.
- **Infrastructure**: Built on **PyTorch** and **Hugging Face Transformers**.

## Results
- **Privacy & Security**: All retrieval and generation run fully on local hardware, so no personal notes or journals are sent to external services.
- **Retrieval Quality**: The `ko-sroberta` retriever reliably surfaced relevant notes even for abstract or fuzzy queries, which made it useful as a “document recommendation” or “memory search” tool.
- **Generation Limitations**: The 4‑bit quantized Llama‑3 model sometimes produced repetitive wording and list‑like sentences in longer summaries, so it worked better for short, grounded answers than for high‑quality narrative writing.

## How to run

### 1. Requirements
- Python 3.10+
- NVIDIA GPU with 6GB+ VRAM (for 4-bit quantization)
- CUDA Toolkit

### 2. Installation
```bash
git clone https://github.com/ben10js/personal-knowledge-rag-agent.git
cd personal-knowledge-rag-agent
pip install -r requirements.txt
```

### 3. Build Index
Place your markdown notes in `data/`:
```bash
python src/build_index.py
```
*This chunks your documents and creates `embeddings/index.faiss`.*

### 4. Run Chat
```bash
python app.py
```
*Ask questions like "What did I think about X last month?"*

## What I learned
- **LLM Optimization Basics**: Learned how to load and serve an 8B-parameter Korean Llama-3 model on limited GPU memory using 4-bit quantization (NF4), and understood the practical trade-offs between model size, latency, and quality.
- **RAG Architecture**: Implemented an end-to-end RAG pipeline, from chunking Markdown-based personal notes and building a FAISS index to tuning retrieval parameters (eg: top-k value) for better answer relevance.
- **Vector Search Practice**: Experimented with FAISS indexing options (eg: FlatL2) and gained intuition about how index settings affect retrieval speed and recall in a personal knowledge setting.
- **RAG vs. Generation**: Learned that strong retrieval alone does not guarantee good summaries; with a small quantized model, answer grounding was decent but long‑form writing quality (style, repetition) was limited.

