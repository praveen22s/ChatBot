import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
from astro_engine import get_astro_details
import datetime

MODEL_PATH = "./horoscope_model"

def load_model():
    print("Loading model from", MODEL_PATH)
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
        model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
        return tokenizer, model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def generate_horoscope(sign, date_str, tokenizer, model):
    # 1. Get the complex prompt
    print("Calculating planetary positions...")
    prompt_instruction = get_astro_details(date_str, sign)
    
    # 2. Format for model
    # The model was trained on: "<|startoftext|>User: ... \nAssistant:"
    input_text = f"<|startoftext|>User: {prompt_instruction}\nAssistant:"
    
    inputs = tokenizer.encode(input_text, return_tensors="pt")
    
    # 3. Generate
    print("Consulting the stars...")
    outputs = model.generate(
        inputs, 
        max_length=500, 
        num_return_sequences=1,
        no_repeat_ngram_size=2,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extract just the assistant part
    if "Assistant:" in result:
        response = result.split("Assistant:")[1].strip()
    else:
        response = result
        
    return response, prompt_instruction

def main():
    tokenizer, model = load_model()
    if not model:
        print("Please train the model first!")
        return

    print("=== Vedic Horoscope Chatbot ===")
    print("Enter your Sun Sign and Date (YYYY-MM-DD). Type 'exit' to quit.")
    
    while True:
        sign = input("\nSign (e.g., Aries): ").strip().capitalize()
        if sign.lower() == 'exit':
            break
            
        date_input = input("Date (YYYY-MM-DD, verify empty for today): ").strip()
        if not date_input:
            date_input = datetime.date.today().strftime("%Y-%m-%d")
            
        try:
            horoscope, debug_prompt = generate_horoscope(sign, date_input, tokenizer, model)
            print("-" * 50)
            print(f"DEBUG PROMPT: {debug_prompt}") # Show user the complex prompt being used
            print("-" * 50)
            print(f"\n🔮 {sign} Horoscope for {date_input}:\n")
            print(horoscope)
            print("\n" + "-" * 50)
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
