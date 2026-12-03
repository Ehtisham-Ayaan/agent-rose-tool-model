"""Run a chat-first LFM3 QLoRA smoke experiment on Apple Silicon."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
from threading import Event, Thread
from types import SimpleNamespace

import mlx.core as mx
import mlx_lm.models
from mlx_lm import generate, load
from mlx_lm.lora import CONFIG_DEFAULTS, train_model
import numpy as np

from rose_dataset import examples
from rose_lfm_dataset import additional_tool_train, chat_train, held_out, tool_train

ROOT = Path(__file__).resolve().parent / "outputs" / "lfm3"
BASE = ROOT / "base"
mlx_lm.models.__path__.append(str(ROOT))
mx.set_memory_limit(3_500_000_000)
mx.set_cache_limit(128_000_000)
np.random.seed(7)

stop = Event()

def monitor():
    while not stop.wait(0.1):
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >= 4_000_000_000:
            print("Stopped at the 4 GB process memory budget.", flush=True)
            os._exit(2)

Thread(target=monitor, daemon=True).start()

class Dataset(list):
    def process(self, example):
        return example

def prefix(tokenizer, messages):
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, return_dict=False)

def evaluate(name, model, tokenizer):
    cases = []
    for task, messages in held_out():
        expected = messages[-1]["content"]
        output = generate(model, tokenizer, prompt=prefix(tokenizer, messages[:-1]), max_tokens=96).strip()
        case = dict(task=task, prompt=messages[-2]["content"], expected=expected, output=output)
        if task in ("selected", "plugin", "calendar", "message"):
            try:
                cleaned = output.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                case["exact"] = json.loads(cleaned) == json.loads(expected)
            except ValueError:
                case["exact"] = False
        if task == "skill":
            marker = "AGENT_ROSE_SKILL "
            try:
                case["exact"] = output.startswith(marker) and (
                    json.loads(output[len(marker):]) == json.loads(expected[len(marker):])
                )
            except ValueError:
                case["exact"] = False
        cases.append(case)
    (ROOT / f"evaluation-{name}.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n")
    structured = [case for case in cases if "exact" in case]
    print(f"{name}: {sum(case['exact'] for case in structured)}/{len(structured)} exact tool responses", flush=True)

def train(name, model, tokenizer, examples, epochs, resume=None, learning_rate=2e-5):
    dataset = Dataset()
    for messages in examples:
        prompt = prefix(tokenizer, messages[:-1])
        reply = tokenizer.encode(messages[-1]["content"] + "<|im_end|>", add_special_tokens=False)
        if len(prompt) + len(reply) > 1024:
            raise ValueError("Training example exceeds the sequence budget")
        dataset.append((prompt + reply, len(prompt)))
    steps = len(dataset) * epochs
    accum = 4
    steps = ((steps + accum - 1) // accum) * accum
    args = SimpleNamespace(**{
        **CONFIG_DEFAULTS,
        "model": "LiquidAI/LFM3-1.7B-MLX-4bit",
        "train": True,
        "mask_prompt": True,
        "seed": 7,
        "num_layers": 12,
        "lora_parameters": {"rank": 8, "scale": 2.0, "dropout": 0.0,
                            "keys": ["self_attn.q_proj", "self_attn.v_proj", "feed_forward.w2"]},
        "batch_size": 1,
        "iters": steps,
        "grad_accumulation_steps": accum,
        "grad_checkpoint": True,
        "max_seq_length": 1024,
        "learning_rate": learning_rate,
        "data": "rose_lfm_dataset.py",
        "steps_per_report": 4,
        "save_every": min(steps, 40),
        "adapter_path": str(ROOT / f"adapter-{name}"),
        "resume_adapter_file": str(resume) if resume else None,
    })
    print(f"Training {name}: {len(dataset)} examples, {steps} microbatches", flush=True)
    train_model(args, model, dataset, [])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=Path, help="Resume from an MLX adapter's safetensors file")
    args = parser.parse_args()
    if not (BASE / "model.safetensors").is_file() or not (ROOT / "lfm3.py").is_file():
        parser.error("Prepare the pinned MLX checkpoint and implementation as described in README.md.")
    if args.resume and not args.resume.is_file():
        parser.error("The requested adapter file does not exist.")
    lock = (ROOT / "train.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another LFM3 training process is already active.")

    model, tokenizer = load(BASE)
    if args.resume is None:
        evaluate("base", model, tokenizer)
        decoder = type(model.layers[0])
        original_call = decoder.__call__
        train("chat", model, tokenizer, list(chat_train()), 1)
        decoder.__call__ = original_call
        evaluate("chat", model, tokenizer)
        del model
        mx.clear_cache()
        model, tokenizer = load(BASE)

    resume = args.resume or ROOT / "adapter-chat" / "adapters.safetensors"
    combined = [*chat_train(), *tool_train(), *additional_tool_train(), *examples("train")]
    train("chat-and-tools", model, tokenizer, combined, 2, resume, learning_rate=4e-5)
    evaluate("chat-and-tools", model, tokenizer)
    stop.set()
    print(f"Peak MLX allocation: {mx.get_peak_memory():,} bytes", flush=True)
    print(f"Peak process RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss:,} bytes", flush=True)


if __name__ == "__main__":
    main()
