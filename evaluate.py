"""Score a local OpenAI-compatible checkpoint on tools held out from training."""
import argparse
import json
from urllib.request import Request, urlopen

from rose_dataset import evaluation_examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    total = tool_correct = exact = rejected = no_match = 0
    for row, schema in evaluation_examples():
        expected = json.loads(row[-1]["content"])
        no_match += expected["tool"] is None
        payload = {
            "model": args.model,
            "messages": row[:-1],
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "tool_proposal", "strict": True, "schema": schema},
            },
        }
        request = Request(args.endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=120) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
        try:
            actual = json.loads(content)
        except (ValueError, TypeError):
            actual = {}
        if not isinstance(actual, dict):
            actual = {}
        total += 1
        tool_correct += "tool" in actual and actual["tool"] == expected["tool"]
        exact += actual == expected
        rejected += expected["tool"] is None and actual == expected
    print(json.dumps({"total": total, "tool_correct": tool_correct, "exact": exact,
                      "no_match_total": no_match, "no_match_correct": rejected}, indent=2))


if __name__ == "__main__":
    main()
