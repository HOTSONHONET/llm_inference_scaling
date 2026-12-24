import json
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from fastapi import FastAPI, Request, HTTPException
from contextlib import asynccontextmanager, suppress
from pydantic import BaseModel
import uvicorn
import asyncio
from dataclasses import dataclass


########## Config ##########
ROOT_DIR = Path(__file__).resolve().parents[2]

DTYPES = {
    "float": torch.float32,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


########## Helper functions ##########
def load_config(path: Path) -> dict:
    with open(path, "r") as file:
        return json.load(file)


def load_model(config: dict):
    model_id = config["model_id"]
    revision = config["revision"]
    device = torch.device(config["device"])
    dtype = DTYPES[config["dtype"]]

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    if config["quantization"] is not None:
        raise NotImplementedError("Quantization is not supported in our baseline yet")

    print(f"Loading model: {model_id}")
    print(f"Device: {device}")
    print(f"Dtype {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
    )

    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map={"": str(device)},
    )
    model.eval()
    return model, tokenizer


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    model_config: dict,
    workload_config: dict,
    max_new_tokens: int | None = None,
):
    if max_new_tokens is None:
        profile = workload_config["profiles"]["short"]
        max_new_tokens = profile["output_tokens"]

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")

    texts = []
    for prompt in prompts:
        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=model_config["enable_thinking"],
        )
        texts.append(text)

    inputs = tokenizer(
        texts,
        padding=True,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(model.device)

    input_tokens = inputs["input_ids"].shape[1]

    if input_tokens + max_new_tokens > model_config["max_model_len"]:
        raise ValueError("Request exceeds maximum context length")

    generation_config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        min_new_tokens=(
            max_new_tokens if workload_config["sampling"]["ignore_eos"] else 0
        ),
        do_sample=False,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            generation_config=generation_config,
        )

    if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)

    elapsed = time.perf_counter() - start

    padded_width = inputs["input_ids"].shape[1]
    input_lengths = inputs["attention_mask"].sum(dim=1).tolist()

    generated_ids = outputs[:, padded_width:]
    generated_tokens = generated_ids.tolist()

    responses = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

    eos_ids = generation_config.eos_token_id

    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    eos_ids = set(eos_ids or [])

    results = []
    for i, response in enumerate(responses):
        output_tokens = len(generated_tokens[i])

        # Exclude padding after the first generated EOS token
        for j, token in enumerate(generated_tokens[i]):
            if token in eos_ids:
                output_tokens = j + 1
                break

        results.append(
            {
                "response": response,
                "input_tokens": input_lengths[i],
                "output_tokens": output_tokens,
                "elapsed": elapsed,
            }
        )

    total_input_tokens = sum(input_lengths)
    total_output_tokens = sum(r["output_tokens"] for r in results)

    print("\n--- Batch Inference Statistics ---")
    print(f"Batch size:         {len(prompts)}")
    print(f"Input tokens:       {total_input_tokens}")
    print(f"Output tokens:      {total_output_tokens}")
    print(f"Inference time:    {elapsed:.4f} seconds")
    print(f"Output throughput: {total_output_tokens / elapsed:.2f} tokens/s")

    if model.device.type == "cuda":
        peak_vram = torch.cuda.max_memory_allocated(model.device) / 1024**3
        print(f"Peak allocated:    {peak_vram:.2f} GiB")

    return results


########## Schema ##########
class RoleBasedPrompt(BaseModel):
    role: str
    content: str


class PredictRequest(BaseModel):
    model: str
    messages: list[RoleBasedPrompt]
    max_tokens: int
    stream: bool


@dataclass
class PendingRequest:
    prompt: str
    max_tokens: int
    future: asyncio.Future


########## Batch generator ##########
async def collect_batch(
    queue: asyncio.Queue,
    batch_size: int,
    max_wait_ms: float,
):
    first_request = await queue.get()
    batch = [first_request]

    loop = asyncio.get_running_loop()
    deadline = loop.time() + max_wait_ms / 1000  # in seconds

    while len(batch) < batch_size:
        remaining = deadline - loop.time()

        if remaining <= 0:
            break

        try:
            pending = await asyncio.wait_for(
                queue.get(),
                timeout=remaining,
            )
            batch.append(pending)
        except asyncio.TimeoutError:
            break

    return batch


########## Factory ##########
def factory(batch_size: int):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model_config = load_config(ROOT_DIR / "configs/model.json")

        app.state.workload_config = load_config(ROOT_DIR / "configs/workloads.json")

        app.state.model, app.state.tokenizer = load_model(app.state.model_config)

        app.state.queue = asyncio.Queue()

        worker = asyncio.create_task(batch_worker())

        print("[INFO] Model and tokenizer loaded")
        print(f"[INFO] Batch size: {batch_size}")

        try:
            yield
        finally:
            worker.cancel()

            with suppress(asyncio.CancelledError):
                await worker

            del app.state.model
            del app.state.tokenizer

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def healthcheck():
        return "I am alive"

    @app.post("/v1/chat/completions")
    async def predict(body: PredictRequest, request: Request):
        state = request.app.state

        # Validating requests
        if body.model != state.model_config["model_id"]:
            raise HTTPException(400, "Unsupported model")

        if body.stream:
            raise HTTPException(400, "Streaming not supported yet")

        if len(body.messages) != 1 or body.messages[0].role != "user":
            raise HTTPException(400, "Expected a single user message")

        if body.max_tokens <= 0:
            raise HTTPException(400, "max_tokens must be positive")

        future = asyncio.get_running_loop().create_future()

        pending = PendingRequest(
            prompt=body.messages[0].content,
            max_tokens=body.max_tokens,
            future=future,
        )
        await state.queue.put(pending)
        return await future

    async def batch_worker():
        state = app.state

        while True:
            batch = await collect_batch(
                queue=state.queue,
                batch_size=batch_size,
                max_wait_ms=10,
            )

            # Group requests by maximum output length
            groups = {}

            for pending in batch:
                groups.setdefault(pending.max_tokens, []).append(pending)

            for max_tokens, group in groups.items():
                prompts = [pending.prompt for pending in group]

                try:
                    results = await asyncio.to_thread(
                        generate_batch,
                        state.model,
                        state.tokenizer,
                        prompts,
                        state.model_config,
                        state.workload_config,
                        max_tokens,
                    )

                    for pending, result in zip(group, results):
                        if not pending.future.done():
                            pending.future.set_result(result)

                except Exception as exc:
                    print(f"[ERROR] Batch inference failed: {exc}")
                    for pending in group:
                        if not pending.future.done():
                            pending.future.set_exception(
                                HTTPException(500, "Batch inference failed")
                            )

    return app


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    args = parser.parse_args()

    app = factory(batch_size=args.batch_size)

    uvicorn.run(app, port=8080)
