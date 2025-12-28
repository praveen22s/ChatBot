import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import os

print("Checking CUDA...")
if not torch.cuda.is_available():
    print("CUDA NOT AVAILABLE!")
    exit(1)
print(f"CUDA Device: {torch.cuda.get_device_name(0)}")

print("Testing bitsandbytes 4-bit load...")
try:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )
    
    # Use the local model
    model = AutoModelForCausalLM.from_pretrained(
        "./base_gpt2",
        quantization_config=bnb_config,
        device_map="auto"
    )
    print("Model loaded successfully in 4-bit!")
    print(f"Memory footprint: {model.get_memory_footprint() / 1024 / 1024:.2f} MB")
except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
