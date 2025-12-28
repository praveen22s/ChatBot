import os
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, TextDataset, DataCollatorForLanguageModeling
from transformers import Trainer, TrainingArguments, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model

# Constants
TRAIN_FILE = "train_horo.txt"
VAL_FILE = "val_horo.txt"
OUTPUT_DIR = "./horoscope_model"
MODEL_NAME = "./base_gpt2"

def train():
    # 1. Load Tokenizer
    print("Loading tokenizer from local manual path...")
    tokenizer = GPT2Tokenizer.from_pretrained("./manual_tokenizer")
    special_tokens = {'bos_token': '<|startoftext|>', 'eos_token': '<|endoftext|>', 'pad_token': '<|pad|>'}
    tokenizer.add_special_tokens(special_tokens)

    # 2. Load Dataset
    print("Loading dataset...")
    # Reduce block size to fit in VRAM
    block_size = 128 
    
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
    
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=False
    )

    # 3. Load Model with Quantization
    print("Loading model with 4-bit quantization...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16
    )

    model = GPT2LMHeadModel.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    # Enable gradient checkpointing to save memory
    model.gradient_checkpointing_enable()
    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)
    
    # LoRA Config
    config = LoraConfig(
        r=8, 
        lora_alpha=32, 
        target_modules=["c_attn"],
        lora_dropout=0.05, 
        bias="none", 
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    
    model.resize_token_embeddings(len(tokenizer))

    # 4. Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=3,
        per_device_train_batch_size=4, 
        gradient_accumulation_steps=4, # Simulate larger batch size
        per_device_eval_batch_size=4,
        eval_steps=100,
        save_steps=200,
        warmup_steps=50,
        prediction_loss_only=True,
        logging_steps=10,
        save_total_limit=2,
        fp16=True, # Use Mixed Precision
        optim="paged_adamw_8bit" # Use paged optimizer for memory efficiency
    )

    # 5. Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    # 6. Train
    print("Starting quantization training...")
    trainer.train()
    
    # 7. Save
    print("Saving model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Done!")

if __name__ == "__main__":
    train()
