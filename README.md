# Agent Rose tool model

This project prepares a Qwen3-0.6B adapter for choosing and filling one dynamically discovered Composio action at a time. Agent Rose remains responsible for validation, user review, and execution.

The synthetic split is a smoke test. Before training a model for deployment, expand it with consented or synthetic examples across integrations, with whole tool families held out. Include ambiguous requests, missing arguments, and requests that should return a null tool.

## Training

On a CUDA machine with BF16 support, install the training dependencies. Export the starter data and run the adapter training recipe.

```sh
python -m pip install -r requirements.txt
mkdir -p outputs
python -c 'from rose_dataset import examples; import json; print("\n".join(json.dumps(row) for row in examples("train")))' > outputs/train.jsonl
python train.py --data outputs/train.jsonl
```

Evaluate the untuned baseline and the tuned quantized checkpoint against the same held-out examples. Serve each through an OpenAI-compatible local endpoint that supports disabling Qwen thinking. Compare correct tool selections, exact arguments, and correct abstentions.

```sh
python evaluate.py --model MODEL_ALIAS
```

For backend deployment, merge the adapter, export a GGUF, and compare Q5_K_M and Q8_0 on the same evaluation. Verify that the chosen file is below 1,000,000,000 bytes. The 1 GB cap covers the deployed weights. Runtime RAM also includes context and inference buffers.
