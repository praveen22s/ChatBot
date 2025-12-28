import requests
import os
from transformers import GPT2Tokenizer

def download_manual_tokenizer():
    files = {
        "vocab.json": "https://huggingface.co/gpt2/resolve/main/vocab.json",
        "merges.txt": "https://huggingface.co/gpt2/resolve/main/merges.txt",
        "tokenizer_config.json": "https://huggingface.co/gpt2/resolve/main/tokenizer_config.json"
    }
    
    if not os.path.exists("./manual_tokenizer"):
        os.makedirs("./manual_tokenizer")
        
    for name, url in files.items():
        print(f"Downloading {name}...")
        r = requests.get(url)
        with open(f"./manual_tokenizer/{name}", 'wb') as f:
            f.write(r.content)
            
    print("Files downloaded. Configuring tokenizer...")
    try:
        t = GPT2Tokenizer(vocab_file="./manual_tokenizer/vocab.json", merges_file="./manual_tokenizer/merges.txt")
        t.save_pretrained("./manual_tokenizer")
        print("Tokenizer saved locally to ./manual_tokenizer")
    except Exception as e:
        print(f"Manual load failed: {e}")

if __name__ == "__main__":
    download_manual_tokenizer()
