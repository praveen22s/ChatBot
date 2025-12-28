from huggingface_hub import snapshot_download
import os

try:
    print("Downloading gpt2 snapshot...")
    path = snapshot_download(repo_id="gpt2", local_dir="./base_gpt2", local_dir_use_symlinks=False)
    print(f"Downloaded to {path}")
except Exception as e:
    print(f"Error: {e}")
