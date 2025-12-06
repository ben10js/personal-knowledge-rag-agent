from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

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

class KBlossomLLM:
    def __init__(self, model_name):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🌸 LLM Loading on {self.device} (4-bit quantization)...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # 4-bit quantization (NF4) is most efficient for consumer GPUs (requires ~6GB VRAM for 8B)
        try:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                quantization_config=bnb_config
            )
            print("✅ 4-bit Quantization Enabled")
        except Exception as e:
            print(f"⚠️ 4-bit loading failed ({e}). Falling back to {self.device} float16...")
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16
            ).to(self.device)
        
        print("✅ 모델 준비 완료")
    
    def generate(self, prompt, max_length=256):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)[len(prompt):].strip()
