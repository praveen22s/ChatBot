from transformers import GPT2Tokenizer
try:
    print("Attempting to load gpt2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2', force_download=True)
    print("Success!")
    print("Vocab size:", len(tokenizer))
except Exception as e:
    print("Caught error:", e)
    import traceback
    traceback.print_exc()
