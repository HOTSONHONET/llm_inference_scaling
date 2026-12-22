import json
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from argparse import ArgumentParser

ROOT_DIR = Path(__file__).resolve().parents[2]

DTYPES = {
    "float": torch.float32,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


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

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        device_map={"": str(device)},
    )
    model.eval()
    return model, tokenizer


def generate(
    model,
    tokenizer,
    prompt: str,
    model_config: dict,
    workload_config: dict,
    max_new_tokens: int | None = None,
):
    if max_new_tokens is None:
        profile = workload_config["profiles"]["short"]
        max_new_tokens = profile["output_tokens"]

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")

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
    inputs = tokenizer(
        text,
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
    generated_ids = outputs[0, input_tokens:]
    output_tokens = generated_ids.shape[0]
    response = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    print("\nResponse:")
    print(response)

    print("\n--- Inference Statistics ---")
    print(f"Input tokens:       {input_tokens}")
    print(f"Output tokens:      {output_tokens}")
    print(f"Inference time:    {elapsed:.4f} seconds")
    print(f"Output throughput: {output_tokens / elapsed:.2f} tokens/s")

    if model.device.type == "cuda":
        peak_vram = torch.cuda.max_memory_allocated(model.device) / 1024**3
        print(f"Peak allocated:    {peak_vram:.2f} GiB")

    return {
        "response": response,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "elapsed": elapsed,
    }


def main():
    model_config = load_config(ROOT_DIR / "configs/model.json")

    workload_config = load_config(ROOT_DIR / "configs/workloads.json")

    model, tokenizer = load_model(model_config)

    # Warm-up requests
    for _ in range(3):
        generate(
            model,
            tokenizer,
            prompt="Describe dark triad",
            model_config=model_config,
            workload_config=workload_config,
        )

    inference_runs = []
    for _ in range(10):
        inference_runs.append(
            generate(
                model,
                tokenizer,
                prompt="What is the difference between triton and cuda and webgl",
                model_config=model_config,
                workload_config=workload_config,
            )
        )

    total_output_tokens = sum(d["output_tokens"] for d in inference_runs)

    total_elapsed = sum(d["elapsed"] for d in inference_runs)

    throughput = total_output_tokens / total_elapsed

    print("\n--- Aggregate Benchmark ---")
    print(f"Total requests:     {len(inference_runs)}")
    print(f"Total output tokens: {total_output_tokens}")
    print(f"Total inference time: {total_elapsed:.4f} s")
    print(f"Output throughput:  {throughput:.2f} tokens/s")
    print(f"Request throughput: {len(inference_runs) / total_elapsed:.2f} req/s")
    print(f"Average latency:    {total_elapsed / len(inference_runs):.4f} s")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--mode", choices=["quick-test", "server"], default="server")

    args = parser.parse_args()

    if args.mode == "quick-test":
        main()
    else:
        from fastapi import FastAPI, Request, HTTPException
        from contextlib import asynccontextmanager
        from pydantic import BaseModel
        import uvicorn
        from threading import Lock

        class RoleBasedPrompt(BaseModel):
            role: str
            content: str

        class PredictRequest(BaseModel):
            model: str
            messages: list[RoleBasedPrompt]
            max_tokens: int
            stream: bool

        inference_lock = Lock()

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            app.state.model_config = load_config(ROOT_DIR / "configs/model.json")

            app.state.workload_config = load_config(ROOT_DIR / "configs/workloads.json")

            app.state.model, app.state.tokenizer = load_model(app.state.model_config)

            print("[INFO] Model and tokenizer loaded")

            yield

            del app.state.model
            del app.state.tokenizer

        app = FastAPI(lifespan=lifespan)

        @app.get("/health")
        async def healthcheck():
            return "I am alive"

        @app.post("/v1/chat/completions")
        def predict(body: PredictRequest, request: Request):
            state = request.app.state

            if body.model != state.model_config["model_id"]:
                raise HTTPException(400, "Unsupported model")

            if body.stream:
                raise HTTPException(400, "Streaming not supported yet")

            if len(body.messages) != 1 or body.messages[0].role != "user":
                raise HTTPException(400, "Expected a single user message")

            try:
                with inference_lock:
                    result = generate(
                        model=state.model,
                        tokenizer=state.tokenizer,
                        prompt=body.messages[0].content,
                        model_config=state.model_config,
                        workload_config=state.workload_config,
                        max_new_tokens=body.max_tokens,
                    )
            except ValueError as e:
                raise HTTPException(400, str(e)) from e

            return result

        uvicorn.run(app, port=8080)
