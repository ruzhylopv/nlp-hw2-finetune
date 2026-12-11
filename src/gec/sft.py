import torch
from transformers import (DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)
from gec.models import get_device, encode_prompt

def build_examples(tokenizer, system_prompt, df, max_tokens) -> list[dict]:
    """Tokenize (source, target) pairs for supervised fine-tuning.
    """
    examples = []
    for source, target in zip(df["source"], df["target"]):
        #Tokenize
        prompt = encode_prompt(tokenizer, system_prompt, source, tokenize=True, return_dict=False)
        correction = tokenizer.encode(target, add_special_tokens=False) + [tokenizer.eos_token_id]
    
        if len(prompt) + len(correction) > max_tokens:
            continue

        examples.append({
            "input_ids": prompt + correction,
            "labels": [-100] * len(prompt) + correction,
        })

    print(f"Training examples: {len(examples)} | skipped as too long: {len(df) - len(examples)}")
    return examples

def make_trainer(model, tokenizer, examples, output_dir, args) -> Trainer:
    """Trainer for LoRA fine-tuning, with the provided notebook's settings.

    Uses args.epochs, args.max_steps (-1 = no limit), args.lr and args.grad_accum.
    """
    model.config.use_cache = False  # the cache is only useful for generation
    data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8)
    train_dataset = examples
    device = get_device()
    args = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            # One long text per step; gradients are summed over grad_accum steps.
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=0.03,
            optim="adamw_torch",
            bf16=(device == "cuda") and torch.cuda.is_bf16_supported(),
            # Recompute activations in the backward pass: slower, but fits long texts.
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=10,
            save_strategy="no",
            report_to="none",
        )
    return Trainer(
        model=model,
        train_dataset=train_dataset,
        data_collator=data_collator,
        args=args
    )