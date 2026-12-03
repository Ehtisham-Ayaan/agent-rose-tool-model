"""Train a LoRA adapter from chat-format JSONL."""
import argparse
import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

BASE = "LiquidAI/LFM3-1.7B"
BASE_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
MAX_TOKENS = 2048


def encode_example(tokenizer, messages):
    if len(messages) < 2 or messages[-1]["role"] != "assistant":
        raise ValueError("Each example must end with an assistant proposal.")
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    prompt_ids = tokenizer(prefix, add_special_tokens=False).input_ids
    proposal = messages[-1]["content"]
    answer_ids = tokenizer(proposal, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
    if len(prompt_ids) + len(answer_ids) > MAX_TOKENS:
        raise ValueError(f"Example exceeds the {MAX_TOKENS}-token training budget.")
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def collate(batch):
    # The microbatch is one. Trainer handles accumulation between microbatches.
    row, = batch
    return {key: torch.tensor([value]) for key, value in row.items()}


def select_device(requested):
    if requested == "auto":
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        raise ValueError("CUDA training requires an NVIDIA GPU with BF16 support.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS training requires an Apple Silicon Mac with an MPS-enabled PyTorch build.")
    return requested


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="One messages array per JSONL line")
    parser.add_argument("--output", default="outputs/adapter")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--max-steps", type=int, help="Override the two-epoch schedule for a short run")
    args = parser.parse_args()
    try:
        device = select_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be positive.")
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION, trust_remote_code=True)
    rows = []
    with args.data.open(encoding="utf-8") as dataset:
        for line_number, line in enumerate(dataset, start=1):
            if not line.strip():
                continue
            try:
                rows.append(encode_example(tokenizer, json.loads(line)))
            except (ValueError, TypeError, KeyError) as error:
                parser.error(f"{args.data}:{line_number}: {error}")
    if not rows:
        parser.error("The dataset is empty.")

    print(f"Training {BASE} on {device} with {len(rows)} examples.", flush=True)
    model_options = {"revision": BASE_REVISION, "trust_remote_code": True, "dtype": torch.bfloat16}
    if device == "mps":
        model_options["attn_implementation"] = "eager"
    model = AutoModelForCausalLM.from_pretrained(BASE, **model_options)
    model.config.use_cache = False
    adapter = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj", "w1", "w2", "w3"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, adapter, revision=BASE_REVISION)
    trainer = Trainer(
        model=model, train_dataset=rows, data_collator=collate,
        args=TrainingArguments(
            output_dir=args.output, per_device_train_batch_size=1, gradient_accumulation_steps=8,
            learning_rate=1e-4, num_train_epochs=2, max_steps=args.max_steps or -1,
            use_cpu=device == "cpu", bf16=device == "cuda",
            gradient_checkpointing=device != "cuda",
            gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=1, report_to=[], save_strategy="no",
        ),
    )
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
