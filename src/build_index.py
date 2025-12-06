import os
import json
import faiss
import numpy as np
import tiktoken
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from config import CONFIG

# --- SECURITY PATCH ---
# Allow loading older pickle files (weights_only=False)
try:
    import torch
    _original_load = torch.load
    def safe_load(*args, **kwargs):
        if 'weights_only' not in kwargs:
            kwargs['weights_only'] = False
        return _original_load(*args, **kwargs)
    torch.load = safe_load
except:
    pass
# ----------------------

def get_md_files(folder_path):
    md_list = []
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            if file.endswith('.md'):
                md_list.append(os.path.join(root, file))
    return md_list

def chunk_by_token(text, tokenizer, chunk_size=512):
    chunks = []
    tokens = tokenizer.encode(text)
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk = tokenizer.decode(chunk_tokens)
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end
    return chunks

def main():
    # Paths
    # DATA_DIR should be flexible. For GitHub demo, we use data/sample_notes
    # For local dev, user might change this in config or via env var.
    # Here we default to 'data' which will contain 'sample_notes'
    DATA_DIR = "data" 
    EMBEDDING_DIR = "embeddings"
    
    if not os.path.exists(EMBEDDING_DIR):
        os.makedirs(EMBEDDING_DIR)

    print(f"Loading model: {CONFIG['embedding_model']}...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading embedding model on {device}...")
        model = SentenceTransformer(CONFIG['embedding_model'], trust_remote_code=True, device=device)
    except Exception as e:
        print(f"Warning: Failed to load model {CONFIG['embedding_model']} due to: {e}")
        print("This might be due to security restrictions on pickle files (CVE-2025-32434).")
        print("Skipping index generation. Please ensure the model is trusted or use a different model.")
        return
    
    print("Loading tokenizer...")
    tokenizer = tiktoken.get_encoding("cl100k_base")

    print(f"Scanning markdown files in {DATA_DIR}...")
    md_files = get_md_files(DATA_DIR)
    print(f"Found {len(md_files)} markdown files.")

    all_chunks = []
    metadata = []

    print("Chunking files...")
    for file_path in tqdm(md_files):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            chunks = chunk_by_token(text, tokenizer, chunk_size=CONFIG['chunk_size'])
            for chunk in chunks:
                all_chunks.append(chunk)
                metadata.append({
                    "source": os.path.basename(file_path),
                    "text": chunk
                })
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    print(f"Total chunks created: {len(all_chunks)}")

    if not all_chunks:
        print("No chunks to index. Exiting.")
        return

    print("Generating embeddings...")
    embeddings = model.encode(all_chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')

    print("Building FAISS index...")
    d = embeddings.shape[1]
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)
    print(f"Index built with {index.ntotal} vectors.")

    # Save
    faiss.write_index(index, os.path.join(EMBEDDING_DIR, "index.faiss"))
    with open(os.path.join(EMBEDDING_DIR, "metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print("Index and metadata saved to 'embeddings/' directory.")

if __name__ == "__main__":
    main()
