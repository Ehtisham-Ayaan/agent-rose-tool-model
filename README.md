# Agent Rose tool model

This project fine-tunes [Liquid AI's LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) to propose one dynamically discovered Composio action and its arguments. Agent Rose remains responsible for validation, user review, and execution.

The synthetic split is a smoke test. Before training a model for deployment, expand it with consented or synthetic examples across integrations, with whole tool families held out. Include ambiguous requests, missing arguments, and requests that should return a null tool.

## Training

Run the training script from this repository with Python 3.12. The first run downloads the upstream BF16 checkpoint and loads its custom Transformers implementation from a pinned Hugging Face revision. The model weights are covered by the [LFM Open License](https://www.liquid.ai/lfm-license).

```sh
python -m pip install -r requirements.txt
mkdir -p outputs
python -c 'from rose_dataset import examples; import json; print("\n".join(json.dumps(row) for row in examples("train")))' > outputs/train.jsonl
python train.py --data outputs/train.jsonl --device auto
```

Device selection prefers BF16-capable NVIDIA CUDA, then Apple Metal (MPS), then CPU. The script saves the LoRA adapter and tokenizer to `outputs/adapter`. The 1 GB limit applies to the deployed GGUF.

### Apple Silicon

Use macOS 14 or later and an arm64 Python installation with the MPS-enabled PyTorch wheel. Start with one optimizer step to check compatibility and memory use on your Mac.

```sh
python train.py --data outputs/train.jsonl --device mps --max-steps 1 --output outputs/mac-smoke
```

Omit `--max-steps` for the two-epoch run. If PyTorch reports an unsupported MPS operation, retry with `PYTORCH_ENABLE_MPS_FALLBACK=1` or use `--device cpu`. CPU training can be substantially slower. MPS training uses BF16 weights and is pending verification on Apple hardware.

## Evaluation and export

Evaluate the untuned baseline and tuned GGUF against the same held-out examples. Serve each with an LFM3-compatible version of llama.cpp or an equivalent OpenAI-compatible endpoint that supports JSON Schema responses and `enable_thinking: false`. The evaluator constrains proposals to the available tools plus the null option, and checks exact arguments and correct abstentions.

```sh
python evaluate.py --model MODEL_ALIAS
```

For backend deployment, merge the adapter into the pinned BF16 checkpoint and export it with an LFM3-compatible GGUF converter. Start with `IQ4_XS`. The [untuned reference GGUF](https://huggingface.co/bartowski/LFM3-1.7B-GGUF/blob/main/LFM3-1.7B-IQ4_XS.gguf) is 997,303,872 bytes. Verify the tuned file separately and keep it below 1,000,000,000 bytes. Runtime RAM also includes context and inference buffers.
