import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import json, re, argparse
import pandas as pd
from peft import LoraConfig, get_peft_model, PeftModel
import torch
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from trl import SFTTrainer, SFTConfig



SYSTEM_PROMPT = "You are a careful math problem solver. You are given a question and you need to reason step by step, and put your final answer within \\boxed{}"

def load_data(adr):
    dataset = pd.read_json(adr)
    return Dataset.from_pandas(dataset)

def apply_chat_template(example):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": example['problem']},
        {"role": "assistant", "content": example['solution']}
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return {"prompt": prompt}

# Tokenize the data
def tokenize_function(example):
    tokenizer.truncation_side = "left"
    tokens = tokenizer(example['prompt'], padding="max_length", truncation=True, max_length=args.MAX_LEN, return_offsets_mapping=True)
    # Set padding token labels to -100 to ignore them in loss calculation
    offsets   = tokens["offset_mapping"]
    tokens['labels'] = [
        -100 if token == tokenizer.pad_token_id else token for token in tokens['input_ids']
    ]
    return tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--SEED", type=int, default=1234)
    parser.add_argument("--Dataset", type=str, default="./MATH500/Data/Majority_Voting_sft_data.json")
    parser.add_argument("--Data_output_dir", type=str, default="./MATH500/Data/")
    parser.add_argument("--Model_Name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct", help="Pretrained Model Repository Name")
    parser.add_argument("--Use_Lora", type=bool, default=True)
    parser.add_argument("--Lora_r", type=int, default=32)
    parser.add_argument("--Lora_alpha", type=int, default=64)
    parser.add_argument("--Lora_dropout", type=float, default=0.05)

    ##### training knobs
    parser.add_argument("--MAX_LEN", type=int, default=1024)
    parser.add_argument("--GRAD_ACCUM", type=int, default=1)
    parser.add_argument("--LR", type=float, default=1e-5)
    parser.add_argument("--WARMUP", type=float, default=0.0)
    parser.add_argument("--EPOCHs", type=int, default=2)
    parser.add_argument("--BATCH_SIZE", type=int, default=2)
    parser.add_argument("--LOG_STEPS", type=int, default=1)
    parser.add_argument("--OUTPUT_DIR", type=str, default="./MATH500/saved_models/qwen05_sft_10_1024_1e-5")
    parser.add_argument("--MERGED_DIR", type=str, default="./MATH500/saved_models/qwen05_sft_merged_10_1024_1e-5")

    global args
    args = parser.parse_args()
    
    ##### Loading the dataset
    dataset = load_data(args.Dataset)

    ##### Loading the model, Tokenizer and Lora
    model = AutoModelForCausalLM.from_pretrained(args.Model_Name, device_map="auto", trust_remote_code=True)
    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.Model_Name, device_map="auto", trust_remote_code=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    if args.Use_Lora:
        peft_config = LoraConfig(
            r=args.Lora_r,
            lora_alpha=args.Lora_alpha,
            lora_dropout=args.Lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj","k_proj","v_proj","o_proj",
                "up_proj","down_proj","gate_proj",
            ],)
        model = get_peft_model(model, peft_config)
    print("Done !")

    dataset = dataset.map(
        apply_chat_template,
        remove_columns=[c for c in dataset.column_names if c not in ("text","ans_boxed")]
    )
    dataset = dataset.map(tokenize_function)


    # SFT config — NOTE: no 'train_on_source' or 'add_generation_prompt' (those caused your earlier errors)
    model.train()
    training_args = TrainingArguments(
        output_dir="./results",
        # eval_strategy="no", # To evaluate during training
        logging_steps=args.LOG_STEPS,
        per_device_train_batch_size=args.BATCH_SIZE, # Adjust based on your hardware
        num_train_epochs=args.EPOCHs, # How many times to loop through the dataset
        warmup_ratio=args.WARMUP,
        # fp16=True, # Must be False for MacBooks
        report_to="none", # Here we can use something like tensorboard to see the training metrics
        log_level="info",
        learning_rate=args.LR, # Would avoid larger values here
        max_grad_norm=args.GRAD_ACCUM # Clipping the gradients is always a good idea
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer
        )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in trainer.model.parameters())
    print(f"[sanity] Trainable params (LoRA): {trainable:,} / {total:,}")

    print("[info] Starting training ...")
    trainer.train()

    print("[info] Merging LoRA and saving merged model ...")
    merged = trainer.model.merge_and_unload()  # PEFT->base weights
    merged.save_pretrained(args.MERGED_DIR)
    tokenizer.save_pretrained(args.MERGED_DIR)
    print(f"Adapter (for LoRA serving): {args.MERGED_DIR}")

    trainer.model.save_pretrained(args.OUTPUT_DIR)
    tokenizer.save_pretrained(args.OUTPUT_DIR)
    print(f"Finetuned model: {args.OUTPUT_DIR}")

    # Small sanity print
    print("\n=== Config ===")
    pairs = [
        ("MODEL_NAME", args.Model_Name),
        ("OUTPUT_DIR", args.OUTPUT_DIR),
        ("MERGED_DIR", args.MERGED_DIR),
        ("EPOCHS", args.EPOCHs),
        ("LR", args.LR),
        ("BATCH_SIZE", args.BATCH_SIZE),
        ("GRAD_ACCUM", args.GRAD_ACCUM),
        ("MAX_LEN", args.MAX_LEN),
        ("WARMUP", args.WARMUP),
        ("USE_LORA", args.Use_Lora),
        ("LORA_R", args.Lora_r),
        ("LORA_ALPHA", args.Lora_alpha),
        ("EFFECTIVE_BATCH", args.BATCH_SIZE * args.GRAD_ACCUM),
    ]
    w = max(len(k) for k, _ in pairs)
    for k, v in pairs:
        print(f"{k:<{w}} = {v}")
if __name__ == "__main__":
    main()