# Single-GPU LLM Inference Scaling

An engineering experiment to complete one million real LLM inference requests on a single RTX 5070 Ti. The 24-hour target (11.57 successful requests/s averaged over the run) is a hypothesis, not a reported benchmark.

## Architecture

```mermaid
flowchart LR
    L[Legion: Go load generator] -->|HTTP/SSE| B[Beast: inference API]
    A[Acer: Go load generator] -->|HTTP/SSE| B
    B --> G[RTX 5070 Ti: Qwen3-4B]
    L -. metrics .-> M[Acer: Prometheus/Grafana]
    A -. metrics .-> M
    B -. metrics .-> M
```

The two clients generate requests; only Beast executes inference. The initial baseline will serialize requests, then we will measure the effect of batching and other optimizations.

## Current checkpoint: Phase 1

- [x] Repository created
- [x] Project and benchmark contract documented
- [x] Model revision and workload profiles defined
- [x] Deterministic synthetic fixture generator and unit tests added
- [ ] Run the generator with the real pinned tokenizer on Beast
- [ ] Verify actual GPU/CUDA environment and LAN reachability (Phase 2)
- [ ] Implement the sequential model server (Phase 3)

There is no inference server, Go load generator, or measured throughput yet.

## Repository layout

```text
configs/                    Reference model and workload configuration
docs/                       Benchmark protocol and manifest template
plan/                       Full implementation roadmap
scripts/                    Deterministic fixture preparation
tests/                      Fixture generator unit tests
```

Later: `server/baseline/`, `cmd/loadgen/`, `internal/`, `monitoring/`, and `results/` as their phases arrive. Empty placeholder packages are deliberately avoided.

## First local verification (on Beast / WSL)

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m pip install -r requirements-fixtures.txt
python scripts/prepare_fixtures.py --workload short --count 100 \
  --output fixtures/short-100.jsonl
```

The test suite uses a fake tokenizer and does not require network access or a GPU. The final command downloads tokenizer files from the pinned model revision, not the 4B model weights. Expected output: 100 records and their SHA-256 digest. Every record contains exactly 256 input token IDs, a 32-token generation target and a distinct request ID. Treat the real-tokenizer run as pending until you see that result.

```bash
head -c 500 fixtures/short-100.jsonl
wc -l fixtures/short-100.jsonl
```

The generator refuses to overwrite an existing fixture file. Record its SHA-256 in the run manifest for reproducibility; reuse the same file for comparisons. Synthetic token-ID prompts measure systems performance, not response quality.

## References

- [Full implementation plan](plan/LLM_Inference_Scaling_Plan.md)
- [Benchmark protocol](docs/benchmark_protocol.md)
- [Run manifest template](docs/run_manifest.example.json)
- [Pinned Qwen3-4B revision](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)
