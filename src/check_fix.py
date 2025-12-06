
from src.llm import KBlossomLLM
from src.config import CONFIG

def main():
    print("Testing patched LLM...")
    llm = KBlossomLLM(CONFIG["model_name"])
    
    prompt = "테스트 질문: 인공지능이란 무엇인가요?"
    print(f"Generating for: {prompt}")
    
    try:
        response = llm.generate(prompt)
        print("Generation Success!")
        print(f"Response: {response}")
    except Exception as e:
        print(f"Generation Failed: {e}")

if __name__ == "__main__":
    main()
