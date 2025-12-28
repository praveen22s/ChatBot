from transformers import AutoModelForCausalLM
import os

try:
    print("Force downloading gpt2 model...")
    model = AutoModelForCausalLM.from_pretrained("gpt2", force_download=True, resume_download=False)
    print("Model loaded successfully!")
    model.save_pretrained("./base_gpt2")
    print("Saved to ./base_gpt2")
except Exception as e:
    print(f"Error: {e}")
