# LLM Inference Scaling

An inference engineering experiment: how far can a single consumer GPU scale LLM serving?

The goal is to progressively optimize a reproducible inference server, then serve **1,000,000 successful inference requests** on Beast, using Acer and Legion as distributed load generators. The target is one million completed requests in total, not one million simultaneous requests or requests per second.

This project builds the serving and benchmarking mechanisms incrementally, starting with a deliberately simple PyTorch baseline rather than an optimized inference engine.

## Current progress (2026-12-24)

- [x] Pin the model and define workload configurations.
- [x] Establish single-request PyTorch inference and an HTTP serving baseline.
- [x] Implement a Go HTTP client, sequential benchmark and fixed-size concurrent worker pool.
- [x] Add a load-generator CLI, warm-up runs, token accounting, latency metrics and progress reporting.
- [x] Demonstrate dynamic request batching with static batched generation (local experiment).
- [x] Measure batch sizes 4 and 8 locally with 100 successful requests per run.
- [ ] Commit the working batching implementation and complete the batch-size sweep.
- [ ] Add batch-level metrics, latency percentiles and reproducible saved benchmark results.
- [ ] Implement open-loop/rate-limited load generation.
- [ ] Explore continuous batching, KV-cache management, and quantization.
- [ ] Deploy the Go load generators on Acer and Legion and measure multi-machine serving.
- [ ] Complete and document the one-million-request run.

> **Code status:** The working batch scheduler and its benchmark results were demonstrated in a local working tree. At the time of writing, `master` contains the initial `batch_inference.py` scaffold, not the completed scheduler. The batching commands below describe the locally tested implementation and will be reproducible from a clean checkout once that implementation is committed.

## Test environment

| Component | Configuration |
| --- | --- |
| Inference host | Beast |
| GPU | NVIDIA GeForce RTX 5070 Ti (16 GB VRAM) |
| CPU | AMD Ryzen 9 9950X3D |
| System memory | 64 GB |
| Environment | WSL2 / Ubuntu 24.04 |
| Model | Qwen/Qwen3-4B |
| Model revision | `1cfa9a7208912126459214e8b04321603b3df60c` |
| Precision | BF16; no quantization |
| Configured context limit | 2,048 tokens |
| Generation | Greedy, thinking disabled; fixed output length for benchmarks |
| Load generator | Go (1.26), HTTP client |

See [model configuration](configs/model.json) and [workload configuration](configs/workloads.json). The benchmarks below use explicit prompts and output token limits, not the configured synthetic workload input-token targets.

## Architecture

```text
Acer / Legion / Beast (Go load generator)
    |
    | POST /v1/chat/completions
    v
Beast (FastAPI server)
    |
    +-- Serialized baseline: inference lock -> model.generate()
    |
    +-- Local batching experiment:
        request queue -> batch scheduler -> model.generate(batch)
                       -> ordered responses to individual HTTP callers
```

The Go client supports sequential requests and a fixed-size concurrent worker pool. Increasing the number of clients alone does not remove the server's inference lock. Batching instead combines compatible requests into one model generation call.

## Measured results

All results are local experiments on Beast, using Qwen3-4B BF16. They are not production capacity guarantees.

### Serialized baseline: 32 output tokens per request

Each run sent 100 measured requests with the prompt `Explain CUDA threads`; warm-up requests were excluded from the benchmark duration.

| Mode | Client concurrency | Successful / attempted | Wall time (s) | Requests/s | Output tokens/s | Mean client latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential | 1 | 100/100 | 53.47 | 1.87 | 59.85 | 0.535 |
| Concurrent | 4 | 100/100 | 52.60 | 1.90 | 60.84 | 2.072 |

The server remained serialized. Four concurrent clients increased mean latency about 3.9× with little change in throughput.

### Local dynamic batching: 128 output tokens per request

Both runs used the same prompt (`Explain GPU memory hierarchy`), 100 measured requests, concurrency 8, and 128 generated tokens per request (12,800 total output tokens).

| Max batch size | Client concurrency | Successful / attempted | Wall time (s) | Requests/s | Output tokens/s | Mean client latency (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 8 | 100/100 | 54.89 | 1.82 | 233.21 | 4.30 |
| 8 | 8 | 100/100 | 28.84 | 3.47 | 443.90 | 2.16 |

Doubling the maximum batch size from 4 to 8 increased end-to-end throughput by **1.90×** and roughly halved average client latency, with no failed requests in either run.

### Individual server generation samples: 128 output tokens per sequence

| Actual batch size | Generated tokens | Generation time (s) | Output tokens/s | Peak allocated VRAM (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 128 | 2.2037 | 58.08 | 7.54 |
| 4 | 512 | 2.1513 | 238.00 | 7.62 |
| 8 | 1,024 | 2.1392 | 478.68 | 7.70 |

The observed full batch of eight delivered **8.24×** the output throughput of the single-request generation sample at a similar generation time. These are individual server-log measurements, not averaged batch-size sweeps. Peak allocated VRAM is the PyTorch allocation metric, not total device memory reported by `nvidia-smi`.

### Measurement notes

- Request throughput = successful requests / benchmark wall-clock seconds.
- Output throughput = generated output tokens / benchmark wall-clock seconds.
- Mean client latency = summed successful-request end-to-end latencies / successful requests.
- Server generation time measures the timed `model.generate()` region, not total HTTP response latency.
- In batched serving, each response can report the same batch generation duration. Summing these durations across requests does **not** measure the total elapsed GPU/batch execution time. Use wall-clock duration for aggregate throughput; batch-level accounting remains a planned improvement.
- Compare results only for equivalent workloads. The 32-token and 128-token HTTP experiments are separate; request throughput is sensitive to prompt and output length.

## Quick start

Prerequisites: Go 1.26, Python 3.13+, `uv`, and a CUDA-capable PyTorch environment on the inference host. The first model load downloads the pinned weights if they are not already cached.

### Start the serialized baseline server

From the repository root, in one terminal:

```bash
cd server/baseline
uv sync
uv run python -c "import torch; print(torch.cuda.is_available())"
uv run python inference.py --mode server
```

The CUDA check should print `True`; ensure that the installed PyTorch build supports your GPU before starting the server.

In a second terminal, check the service:

```bash
curl http://localhost:8080/health
```

The server currently accepts a single user message, non-streaming generation, and the configured model ID at `/v1/chat/completions`. It uses an OpenAI-style request envelope but returns a custom response format.

### Run the Go load generator

From the repository root:

```bash
go run ./cmd/loadgen --help

go run ./cmd/loadgen \
    --mode sequential --requests 100 --warmup 10 \
    --max-tokens 32 --prompt "Explain CUDA threads"

go run ./cmd/loadgen \
    --mode concurrent --requests 100 --warmup 10 \
    --concurrency 4 --max-tokens 32 \
    --prompt "Explain CUDA threads"
```

### Reproduce the local batching experiment (after the scheduler implementation is committed)

Stop the serialized server before starting the batching server on the same port. Run from `server/baseline`:

```bash
uv run python batch_inference.py --batch-size 8
```

From the repository root:

```bash
go run ./cmd/loadgen \
    --mode concurrent --requests 100 --warmup 10 \
    --concurrency 8 --max-tokens 128 \
    --prompt "Explain GPU memory hierarchy"
```

Restart the batching server with `--batch-size 4` to repeat the other run under the same client configuration.

### Next experiment

Sweep maximum batch sizes 1, 2, 4, 8 and 16 with the same model, prompt, token budget and client concurrency. Warm up full batches, measure wall-clock throughput and latency, and increase the batch size further only while memory permits. After identifying the throughput/latency tradeoff, move to continuous batching.

The final distributed test will use Acer and Legion to generate requests against Beast over the local network. LAN access, overload handling, and the million-request endurance run are not yet implemented or measured.
