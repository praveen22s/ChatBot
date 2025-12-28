import json
import random

INPUT_FILE = "raw_horoscopes.json"
TRAIN_FILE = "train_horo.txt"
VAL_FILE = "val_horo.txt"

def prepare_data():
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    formatted_lines = []
    
    for row in data:
        instruction = row.get("instruction", "").strip()
        output = row.get("output", "").strip()
        
        if instruction and output:
            # Format: <|startoftext|>Instruction: ... \nOutput: ... <|endoftext|>
            # Using specific tokens helps the model understand structure
            entry = f"<|startoftext|>User: {instruction}\nAssistant: {output}<|endoftext|>\n"
            formatted_lines.append(entry)
            
    # Shuffle and split
    random.shuffle(formatted_lines)
    split_idx = int(len(formatted_lines) * 0.9)
    train_data = formatted_lines[:split_idx]
    val_data = formatted_lines[split_idx:]
    
    with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
        f.writelines(train_data)
        
    with open(VAL_FILE, 'w', encoding='utf-8') as f:
        f.writelines(val_data)
        
    print(f"Prepared {len(train_data)} training and {len(val_data)} validation entries.")

if __name__ == "__main__":
    prepare_data()
