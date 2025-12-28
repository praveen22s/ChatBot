import os
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, TextDataset, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments

# Constants
TRAIN_FILE = "train_horo.txt"
VAL_FILE = "val_horo.txt"
OUTPUT_DIR = "./horoscope_model"
MODEL_NAME = "gpt2" # Using gpt2 base model

def train():
    # 1. Load Tokenizer
    print("Loading tokenizer from local manual path...")
    tokenizer = GPT2Tokenizer.from_pretrained("./manual_tokenizer")
    # Add special tokens if they are not already in the model
    special_tokens = {'bos_token': '<|startoftext|>', 'eos_token': '<|endoftext|>', 'pad_token': '<|pad|>'}
    tokenizer.add_special_tokens(special_tokens)

    # 2. Load Dataset
    print("Loading dataset...")
    # Block size: max length of the sequence. 128 is usually enough for these short horoscopes, 
    # but let's go safely with 256.
    block_size = 256
    
    train_dataset = TextDataset(
        tokenizer=tokenizer,
        file_path=TRAIN_FILE,
        block_size=block_size,
        overwrite_cache=True
    )
    
    val_dataset = TextDataset(
        tokenizer=tokenizer,
        file_path=VAL_FILE,
        block_size=block_size,
        overwrite_cache=True
    )
    
    # 3. Data Collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    # 4. Load Model
    print("Loading model...")
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))

    # 5. Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=4, # Adjust based on user's VRAM. 4 is safe.
        per_device_eval_batch_size=4,
        eval_steps=100,
        save_steps=500,
        warmup_steps=50,
        prediction_loss_only=True,
        logging_steps=50,
        save_total_limit=2,
    )

    # 6. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    # 7. Train
    print("Starting training...")
    trainer.train()
    
    # 8. Save
    print("Saving model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done!")

if __name__ == "__main__":
    train()
