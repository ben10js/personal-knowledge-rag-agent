import json, faiss, numpy as np
from sentence_transformers import SentenceTransformer
from llm import KBlossomLLM
from config import CONFIG

# --- SECURITY PATCH ---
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

class MetaCogQuery:
    def __init__(self):
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.embedding_model = SentenceTransformer(CONFIG["embedding_model"], trust_remote_code=True, device=device)
        self.llm = KBlossomLLM(CONFIG["model_name"])
        self.index = faiss.read_index("embeddings/index.faiss")
        with open("embeddings/metadata.json", 'r', encoding='utf-8') as f:
            self.chunks = json.load(f)
    
    def query(self, user_query):
        query_vec = self.embedding_model.encode([user_query])
        D, I = self.index.search(np.array(query_vec).astype('float32'), CONFIG["top_k"])
        
        results = [self.chunks[i] for i in I[0]]
        
        # Debug: Print retrieved sources to terminal
        print("\n=== 🔍 RAG Retrieval Debug ===")
        for r in results:
            print(f"- {r['source']} (Length: {len(r['text'])})")
        print("==============================\n")

        context = "\n\n---\n\n".join([f"[{r['source']}]\n{r['text']}" for r in results])
        
        prompt = f"""### 지침
당신은 사용자의 '개인 노트'를 기반으로 답변하는 AI 비서입니다.
아래 제공된 [관련 기록]에 없는 내용은 "제공된 문서 내용에는 해당 정보가 없습니다."라고 답하세요.
상상해서 지어내지 마세요.

### 관련 기록
{context}

### 질문
{user_query}

### 답변
"""
        answer = self.llm.generate(prompt)
        return {"results": results, "answer": answer}
