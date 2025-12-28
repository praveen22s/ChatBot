import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, BitsAndBytesConfig
from peft import PeftModel
from astro_engine import get_astro_details
import datetime
import os

BASE_MODEL = "./base_gpt2"
ADAPTER_PATH = "./horoscope_model"

def load_model():
    print("Loading 4-bit quantized model...")
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(ADAPTER_PATH)
        tokenizer.pad_token = tokenizer.eos_token
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16
        )
        
        model = GPT2LMHeadModel.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto"
        )
        
        # Resize embeddings to match the trained model (with special tokens)
        model.resize_token_embeddings(len(tokenizer))
        
        print("Loading LoRA adapter...")
        if os.path.exists(ADAPTER_PATH):
            model = PeftModel.from_pretrained(model, ADAPTER_PATH)
        else:
            print(f"Warning: Adapter path {ADAPTER_PATH} not found. Using base model.")
            
        return tokenizer, model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def generate_text(prompt, tokenizer, model, max_length=300):
    input_text = f"<|startoftext|>User: {prompt}\nAssistant:"
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_length=max_length, 
            num_return_sequences=1,
            no_repeat_ngram_size=2,
            do_sample=True,
            top_k=50,
            top_p=0.92,
            temperature=0.8,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id 
        )
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "Assistant:" in result:
        response = result.split("Assistant:")[1].strip()
    else:
        response = result.replace(input_text.replace("<|startoftext|>", ""), "").strip()
        
    return response

def mode_daily_horoscope(tokenizer, model):
    sign = input("\nEnter Sun Sign (e.g., Aries): ").strip().capitalize()
    date_input = input("Enter Date (YYYY-MM-DD): ").strip()
    if not date_input:
        date_input = datetime.date.today().strftime("%Y-%m-%d")
        
    prompt_instruction = get_astro_details(date_input, sign)
    print(f"\n🔮 generating for {sign}...")
    response = generate_text(prompt_instruction, tokenizer, model)
    print("\n" + "="*50)
    print(response)
    print("="*50 + "\n")

def mode_compatibility(tokenizer, model):
    sign1 = input("\nSign 1 (You): ").strip().capitalize()
    sign2 = input("Sign 2 (Partner): ").strip().capitalize()
    date_input = datetime.date.today().strftime("%Y-%m-%d")
    
    # We use the astro engine to get current planetary context, "flavoring" the reading with today's energy
    astro_context = get_astro_details(date_input, sign1)
    
    # Custom prompt for compatibility
    # Since the model is trained on "Generate a horoscope...", we trick it slightly or rely on GPT-2's general knowledge
    # combined with the fine-tuned style.
    # To get the best result from the Fine-tuned model, we should stick close to its learned format 
    # but inject the compatibility intent.
    prompt = f"Analyze compatibility between {sign1} and {sign2} based on current stars: {astro_context.split('with')[1]}"
    
    print(f"\n❤️ Analyzing connection between {sign1} and {sign2}...")
    response = generate_text(prompt, tokenizer, model, max_length=400)
    print("\n" + "="*50)
    print(response)
    print("="*50 + "\n")

def mode_oracle(tokenizer, model):
    question = input("\nAsk the Stars a Question: ").strip()
    sign = input("Your Sign: ").strip().capitalize()
    date_input = datetime.date.today().strftime("%Y-%m-%d")
    astro_data = get_astro_details(date_input, sign)
    
    # Construction of a prompt that looks like an instruction
    prompt = f"Answer this question for {sign} based on the stars: '{question}'. Astrological data: {astro_data.split('with')[1]}"
    
    print(f"\n✨ Consulting the Oracle...")
    response = generate_text(prompt, tokenizer, model, max_length=200)
    print("\n" + "="*50)
    print(response)
    print("="*50 + "\n")

def main():
    tokenizer, model = load_model()
    if not model:
        return

    print("=== ✨ Vedic AI Astrologer ✨ ===")
    
    while True:
        print("Select Mode:")
        print("1. Daily Horoscope")
        print("2. Compatibility Match ❤️")
        print("3. Ask the Oracle ❓")
        print("4. Exit")
        
        choice = input("Choice (1-4): ").strip()
        
        if choice == '1':
            mode_daily_horoscope(tokenizer, model)
        elif choice == '2':
            mode_compatibility(tokenizer, model)
        elif choice == '3':
            mode_oracle(tokenizer, model)
        elif choice == '4':
            print("May the stars guide you. Goodbye!")
            break
        else:
            print("Invalid choice.")

if __name__ == "__main__":
    main()
