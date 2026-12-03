"""Train a LoRA adapter from chat-format JSONL on a CUDA machine."""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

BASE = "Qwen/Qwen3-0.6B"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="One messages array per JSONL line")
    parser.add_argument("--output", default="outputs/adapter")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This training recipe needs a CUDA runner.")
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    rows = []
    for line in args.data.read_text().splitlines():
        messages = json.loads(line)
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompt_ids = tokenizer(prefix, add_special_tokens=False).input_ids
        answer = messages[-1]["content"] + tokenizer.eos_token
        answer_ids = tokenizer(answer, add_special_tokens=False).input_ids
        if len(prompt_ids) + len(answer_ids) > 2048:
            parser.error("An example exceeds the 2048-token training budget.")
        rows.append({"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids})
    if not rows:
        parser.error("The dataset is empty.")

    def collate(batch):
        # The microbatch is one. Trainer handles accumulation between microbatches.
        row, = batch
        return {key: torch.tensor([value]) for key, value in row.items()}

    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    ))
    trainer = Trainer(
        model=model, train_dataset=rows, data_collator=collate,
        args=TrainingArguments(
            output_dir=args.output, per_device_train_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=1e-4, num_train_epochs=2, bf16=True, report_to=[], save_strategy="no",
        ),
    )
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
