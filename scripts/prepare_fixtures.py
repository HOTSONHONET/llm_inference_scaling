"""Prepare exact-token synthetic benchmark prompts; do not load model weights."""

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARKER = "SYNTHETIC_FIXTURE_CONTENT_8f43b9"
SAMPLE_TEXT = (
    "The client sends a request to the service. The scheduler validates "
    "the task, allocates memory, runs the model, and returns a result. "
    "Parallel workers measure throughput, latency, errors, and resource use. "
    "A benchmark records input tokens, output tokens, queue time, and "
    "completion status across many distinct requests."
)


def prepare_template(tokenizer, enable_thinking=False):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": MARKER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    if rendered.count(MARKER) != 1:
        raise ValueError("Expected one content marker in chat template")
    before, after = rendered.split(MARKER)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    prefix, suffix = encode(before), encode(after)
    special = set(tokenizer.all_special_ids)
    pool = sorted(set(encode(SAMPLE_TEXT)) - special)
    if len(pool) < 2:
        raise ValueError("Synthetic token pool is too small")
    return prefix, suffix, pool


def fixture_rows(tokenizer, profile, workload, count, seed, id_start=0, enable_thinking=False):
    if count <= 0 or id_start < 0:
        raise ValueError("count must be positive and id_start non-negative")
    if profile["output_tokens"] <= 0:
        raise ValueError("output_tokens must be positive")
    prefix, suffix, pool = prepare_template(tokenizer, enable_thinking)
    content_len = profile["input_tokens"] - len(prefix) - len(suffix)
    if content_len <= 0:
        raise ValueError("input_tokens must exceed template overhead")

    for request_id in range(id_start, id_start + count):
        rng = random.Random(f"{seed}:{workload}:{request_id}")
        content = [rng.choice(pool) for _ in range(content_len)]
        prompt = prefix + content + suffix
        yield {
            "request_id": request_id,
            "workload": workload,
            "prompt": prompt,
            "input_tokens": len(prompt),
            "max_tokens": profile["output_tokens"],
        }


def main():
    workloads = json.loads((ROOT / "configs/workloads.json").read_text())
    model = json.loads((ROOT / "configs/model.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", choices=workloads["profiles"], required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--id-start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=workloads["seed"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = workloads["profiles"][args.workload]
    if args.count <= 0 or args.id_start < 0:
        parser.error("--count must be positive and --id-start non-negative")
    if args.output.exists():
        parser.error("output already exists; choose a new path")
    if profile["input_tokens"] + profile["output_tokens"] > model["max_model_len"]:
        parser.error("workload exceeds model context limit")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model["model_id"], revision=model["revision"])
    rows = fixture_rows(
        tokenizer, profile, args.workload, args.count, args.seed, args.id_start,
        enable_thinking=model["enable_thinking"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    # Exclusive creation prevents accidental replacement of existing fixtures.
    with args.output.open("xb") as output:
        try:
            for row in rows:
                line = (json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8")
                output.write(line)
                digest.update(line)
        except BaseException:
            output.close()
            args.output.unlink()
            raise
    print(f"Generated {args.count} records: {args.output}")
    print(f"SHA-256: {digest.hexdigest()}")


if __name__ == "__main__":
    main()
