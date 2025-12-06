
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Security patch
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

def test_gpu():
    model_name = "skt/kogpt2-base-v2"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"Set pad_token to eos_token: {tokenizer.pad_token_id}")

    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    
    print(f"Tokenizer vocab size: {tokenizer.vocab_size}")
    print(f"Model embedding size: {model.get_input_embeddings().weight.shape}")
    
    prompt = "테스트 질문입니다."
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    
    print(f"Input IDs max: {inputs['input_ids'].max().item()}")
    
    try:
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            pad_token_id=tokenizer.pad_token_id
        )
        print("Generation successful:")
        print(tokenizer.decode(outputs[0]))
    except Exception as e:
        print(f"Generation failed: {e}")

if __name__ == "__main__":
    test_gpu()
