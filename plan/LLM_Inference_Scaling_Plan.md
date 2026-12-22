# Scaling a 4B LLM to 1 Million Requests — Implementation Plan

**Working project name:** Single-GPU Inference Lab  
**Objective:** Build, benchmark, and progressively optimize an LLM inference service on one consumer GPU, driven by distributed load generators on two other machines. Complete one million real inference requests and turn the engineering journey into a YouTube video.

## 0. Project contract

### Hardware and topology

| Machine | Resources | Role |
| --- | --- | --- |
| Beast | Ryzen 9 9950X3D, RTX 5070 Ti 16 GB, 64 GB RAM, Windows + WSL2 | Inference server and GPU telemetry |
| Legion | RTX 3060 6 GB, 16 GB RAM | Primary Go HTTP load generator |
| Acer / fly-high | Ubuntu home server, 8 GB RAM | Secondary Go load generator, Prometheus, Grafana and run coordination |

The Legion and Acer GPUs are not inference workers in this experiment. The target is one inference GPU, not distributed model execution.

```mermaid
flowchart LR
    L[Legion: Go loadgen] -->|HTTP / SSE| B[Beast: inference API]
    A[Acer: Go loadgen] -->|HTTP / SSE| B
    B --> Q[Request scheduler]
    Q --> G[RTX 5070 Ti: 4B model]
    G --> Q
    Q --> B
    B -->|Streaming responses| L
    B -->|Streaming responses| A
    L -. metrics .-> P[Acer: Prometheus]
    A -. metrics .-> P
    B -. GPU and engine metrics .-> P
    P --> F[Grafana]
```

**Request lifecycle:** load generator schedules a request with a unique ID → HTTP server validates it → inference scheduler admits it or rejects it under overload → prompt prefill and autoregressive decode on Beast → response tokens stream back → client records completion, token counts, latency and status. Metrics are scraped separately, not placed on the inference critical path.

### Targets and boundaries

- [ ] **T00.1** Set the primary target: 1,000,000 distinct, successfully completed LLM inference requests. Aim for 24 hours as a stretch target, not a performance guarantee.
- [ ] **T00.2** Record the required sustained throughput: 1,000,000 / 86,400 = 11.57 successful requests/sec for a 24-hour run. Allow headroom above that for interruptions and latency.
- [ ] **T00.3** Freeze a primary benchmark workload and provisional latency SLO: p95 client TTFT ≤ 2 s, p95 full latency ≤ 10 s, ≥ 99% first-attempt success. Revise these after the baseline if necessary, document the revision, then freeze them before comparisons.
- [ ] **T00.4** Define success as a valid response with the expected completion condition; for a fixed-token performance workload enforce the chosen output length. Do not count HTTP acknowledgements, malformed or incomplete streams, error responses, health checks, or cached full responses as completed inferences.
- [ ] **T00.5** Define MVP scope: one model, one inference GPU, OpenAI-compatible HTTP, distributed Go clients, reproducible benchmarks and dashboard. Defer Kubernetes, Redis queues, multi-GPU inference, cloud deployment, speculative decoding and a full custom production engine until the core experiment works.

**Alternative targets:** 100k requests/day = 1.16 req/s; 500k/day = 5.79 req/s; 1M/day = 11.57 req/s. The million-per-second HTTP target of the reference video is NOT the target for this single-GPU LLM experiment.

## 1. Initialize repository and experiment protocol (P0)

- [ ] **T01.1** Create a new Git repository (suggested name: `single-gpu-inference-lab`). Keep it separate from the existing Go task queue.
- [ ] **T01.2** Create a thin repository skeleton:

```text
single-gpu-inference-lab/
  cmd/loadgen/main.go
  internal/loadgen/          # scheduling, workers, requests
  internal/client/           # HTTP/SSE and API contracts
  internal/metrics/          # counters, histograms, run summaries
  server/baseline/           # Python + Transformers/FastAPI
  configs/                   # model, workload and benchmark configs
  scripts/                   # deployment and reproducible runs
  monitoring/                # Prometheus and Grafana config
  tests/                     # integration fixtures
  results/                   # summaries and plots, no large raw logs in Git
  docs/                      # experiment ledger and architecture decisions
  README.md
  .gitignore
```

- [ ] **T01.3** Create an experiment ledger recording run ID, commit SHA, machine, model ID and revision, engine/version, driver/CUDA version, precision, context limit, batch settings, dataset seed, prompt/output lengths, concurrency, arrival rate, warmup/measurement windows and caching options.
- [ ] **T01.4** Choose a single dense text model: suggested `Qwen/Qwen3-4B`. Pin its exact revision; use non-thinking generation for the primary workload and verify that the prompt/template actually disables thinking. Do not silently switch to another architecture midway.
- [ ] **T01.5** Start with BF16 weights (approximately 8 GB decimal for 4B parameters alone). Use conservative context limits and validate actual VRAM. The rest is needed for KV cache, activations and engine overhead.
- [ ] **T01.6** Prepare deterministic fixtures and workload config:

| Workload | Input tokens | Target output tokens | Purpose |
| --- | ---: | ---: | --- |
| A — primary short workload | 256 | 32 | Controlled comparison; million-request candidate |
| B — extraction | 512 | 64 | Moderate output and prefill |
| C — chat | 1024 | 128 | More expensive inference |
| D — mixed lengths (optional) | Varies | Varies | Realistic tail-latency / scheduler stress |

Use the model's tokenizer to count actual input tokens (including templates). For synthetic tests, force a fixed output length using supported engine options, verify actual usage, and document any differences. For semantic tests, allow EOS naturally and report actual token lengths. Use many distinct prompts, deterministic sampling, and disjoint ID ranges per client. Disable full-response caching throughout; prefix caching is off until its dedicated experiment.

- [ ] **T01.7** Define data format for each run: manifest JSON, client request event rows or histograms, merged summary CSV and GPU telemetry. Keep raw logs compressed/rotated outside Git to avoid disk growth.
- [ ] **T01.8** Write benchmark rules: warm up before measuring; same workload, precision and output policy for comparable tests; ≥3 repetitions for short benchmarks; one changed variable at a time; record cold starts separately. Do not cherry-pick only the best run.

**Exit gate:** README, versioned workload config and experiment ledger exist; no performance claim yet.

## 2. Validate home-lab networking (P0)

- [ ] **T02.1** On Beast, capture `nvidia-smi`, CUDA capability, OS, Python/PyTorch versions and available VRAM. Stop competing GPU processes before tests.
- [ ] **T02.2** Confirm Acer → Beast and Legion → Beast LAN reachability. Record addresses/hostnames, latency and throughput using ping and iperf3. Prefer wired LAN when practical.
- [ ] **T02.3** Verify Windows/WSL2 networking: a server inside WSL must actually be reachable from remote LAN clients. Configure the required listener/forwarding and Windows firewall for trusted LAN clients only. Do not expose the model endpoint publicly.
- [ ] **T02.4** Run a minimal HTTP health endpoint on Beast. Reach it from both machines; test failure behavior when Beast is stopped.
- [ ] **T02.5** Synchronize machine clocks for cross-host event correlation. Use local monotonic clocks for request durations.
- [ ] **T02.6** Run a lightweight mock HTTP endpoint and measure maximum client throughput from Acer and Legion separately and together. Confirm clients/network are not limiting later GPU measurements.

**Exit gate:** both remote clients can send successful HTTP requests to Beast; network and hardware baseline recorded.

## 3. Build the naive inference server (P0)

- [ ] **T03.1** Create an isolated Python environment on Beast and load the pinned model with Hugging Face Transformers. Confirm a local prompt generates a valid continuation.
- [ ] **T03.2** Implement a single generation function using inference mode; tokenize input, generate with fixed parameters, decode output, return usage. Do not reload weights per request.
- [ ] **T03.3** Add FastAPI endpoints: `GET /health` and `POST /v1/chat/completions` (or `/v1/completions`, choose one and use consistently). Match the request/response subset needed by the Go benchmark client and future engines.
- [ ] **T03.4** Add streaming SSE with a terminal completion event and error handling, in addition to non-streaming responses. Verify concurrency=1 and that a disconnected client releases resources.
- [ ] **T03.5** Explicitly serialize GPU inference with a bounded single-worker queue or equivalent. Keep the event loop responsive; do not use a blocking model call directly inside an async route.
- [ ] **T03.6** Validate input size, request timeout, maximum output tokens, authentication/trusted-network restriction, and return clear overload/error codes.
- [ ] **T03.7** Compare output/token counts with direct model generation on a small fixed set of prompts.
- [ ] **T03.8** Capture the first remote sequential baseline of 100–1,000 requests: throughput, TTFT, full latency, token rate, VRAM and GPU utilization.

**Exit gate:** one end-to-end remote real inference request works; 100-request sequential run completes with valid results. Tag `v0.1.0`.

**Video moment:** the first bottleneck — concurrent HTTP connections do not automatically mean concurrent GPU inference.

## 4. Build a reusable Go load generator (P0)

- [ ] **T04.1** Add flags/config: `--target`, `--model`, `--num-requests`, `--concurrency`, `--rps`, `--mode`, `--workload`, `--seed`, `--run-id`, `--id-start`, `--timeout`, `--metrics-port`, `--output`.
- [ ] **T04.2** Implement the smallest vertical slice: read one prompt, send HTTP request, parse completion, emit one structured result. Use Go's standard HTTP client and a reused transport/connection pool.
- [ ] **T04.3** Implement robust SSE parsing: distinguish first content token from the first protocol event; handle chunks, [DONE], usage, malformed data, premature EOF, and context cancellation. Never treat an HTTP 200 alone as a success.
- [ ] **T04.4** Implement a bounded goroutine worker pool and closed-loop concurrency mode (N in-flight requests; a new one starts after completion).
- [ ] **T04.5** Implement open-loop arrival-rate mode (schedule arrivals independently of response completion). Record scheduled vs actual send time, offered vs admitted load, client queue delay, in-flight count, and dropped/late arrivals. Bound local pending work to avoid creating millions of goroutines.
- [ ] **T04.6** Record per-attempt request ID, host ID, workload, timing, token counts, HTTP status and success/failure reason. Record client TTFT from request send to first generated content and E2E from scheduled arrival to completion for overload analysis; also keep send-to-completion latency.
- [ ] **T04.7** Track p50/p95/p99 latency, TTFT, inter-token timing when available, aggregate output tokens/sec, input tokens/sec, completed req/sec, and goodput (successful requests meeting the frozen SLO). Treat unavailable metrics as unavailable.
- [ ] **T04.8** Implement graceful cancellation/shutdown and result flushing. Use no automatic retries in performance tests (so overload isn't hidden). If retry support is later enabled for the endurance run, record attempts separately, use bounded backoff, and deduplicate by logical request ID.
- [ ] **T04.9** Add table-driven tests for parser, request generation, scheduler, accounting, duplicate IDs and errors. Use a mock HTTP/SSE server with response delay, malformed events, 429/503 and early disconnect.
- [ ] **T04.10** Run `gofmt -w .`, `go test ./...`, `go vet ./...`, and `go test -race ./...`. Validate client throughput against the mock endpoint.

**Example command contract (implement these flags; not existing software):**

```bash
go run ./cmd/loadgen --target http://BEAST_LAN_IP:8000 \
  --model Qwen/Qwen3-4B --mode closed \
  --workload configs/short.json --num-requests 1000 \
  --concurrency 1 --run-id baseline-001 --id-start 0
```

**Exit gate:** Go client can test both the Python baseline and future OpenAI-compatible engines; tests pass and request accounting balances. Tag `v0.2.0`.

## 5. Multi-machine load and monitoring (P0)

- [ ] **T05.1** Cross-compile/build the Go generator for Legion and Acer's actual platforms; distribute the same commit and config files.
- [ ] **T05.2** Launch a small run on both clients with a shared run ID and disjoint request-ID ranges. Verify all IDs are accounted for; sum counts, combine histograms/events, never average two machines' percentiles.
- [ ] **T05.3** Run Prometheus and Grafana on Acer. Configure client metrics endpoints and server metrics; avoid using per-request IDs as Prometheus labels.
- [ ] **T05.4** Record GPU utilization, memory, temperature, power and clock behavior (e.g. NVIDIA telemetry); record CPU/RAM and network utilization on each host.
- [ ] **T05.5** Create dashboard panels: offered/sent/completed RPS; 4xx/5xx/timeouts; input/output tok/s; p50/p95/p99 TTFT/E2E; queue depth and wait time; GPU utilization/VRAM; cache usage when supported; power/temperature; completed unique requests.
- [ ] **T05.6** Write a script or lightweight coordinator for synchronized starts, configuration capture, run duration, summary merging and disconnect detection. Use a manual two-terminal start first if easier.
- [ ] **T05.7** Do a closed-loop sweep at concurrency 1, 2, 4, 8, 16, 32, 64, stopping when latency/errors/queues become unacceptable. Then do open-loop tests at combined 1, 2, 5, 10, 15, 20 req/s, adjusting based on measured capacity.
- [ ] **T05.8** Verify one overload scenario: increase offered rate beyond capacity temporarily, observe queue growth/rejections, then reduce rate and watch recovery.

**Exit gate:** distributed load and dashboard work, clients are not the bottleneck, merged accounting is accurate. Tag `v0.3.0`.

## 6. Optimize the baseline: static batching (P1)

- [ ] **T06.1** Implement a simple microbatch scheduler in the Python server: buffer requests up to a bounded max batch size or short max wait; handle cancellation and shutdown.
- [ ] **T06.2** Batch prompt tokenization with appropriate padding and attention masks for the model, then run one batched generation call on GPU. Return each request's own result.
- [ ] **T06.3** Check outputs against sequential generation on fixed short prompts; record actual token counts and any quality changes.
- [ ] **T06.4** Sweep batch sizes 1, 2, 4, 8, 16, 32 (only where memory allows), and batching windows such as 0, 5, 20 ms. Keep other settings fixed.
- [ ] **T06.5** Measure throughput, latency, padding overhead, GPU utilization and peak memory. If your static-batch implementation returns only at completion, do not compare its TTFT to streaming engines; either support streaming or report TTFT as N/A.
- [ ] **T06.6** Use the mixed-length workload to demonstrate how early completions can leave inactive positions within a fixed batch.
- [ ] **T06.7** Plot sequential vs static batch throughput and latency. Explain weight reuse, matrix-vector vs matrix-matrix computation, padding and batching-window trade-offs.

**Exit gate:** independently verified static batching baseline and speedup/trade-off chart. Tag `v0.4.0`.

## 7. Continuous batching and vLLM (P1)

- [ ] **T07.1** Study prefill versus decode, per-request KV cache, continuous batching and paged KV memory. Draw the timeline for one request joining while another finishes.
- [ ] **T07.2** Optional educational PoC: build a tiny scheduler simulator that admits/removes sequences on each token step, and compare batch-slot utilization with fixed batching. Do not spend weeks writing an entire custom production KV cache.
- [ ] **T07.3** Install a pinned vLLM build compatible with Beast's GPU/CUDA; deploy the same model revision and precision behind the API. Use conservative memory/context settings and verify actual available VRAM. If memory is insufficient at the comparable BF16 settings, record it as an infeasible configuration.
- [ ] **T07.4** Disable prefix caching for the primary comparison. Match workload, sampling, context constraints and output-length policy to the baseline.
- [ ] **T07.5** Collect vLLM metrics: running/waiting requests, KV-cache usage, preemptions if exposed, token throughput, latency and failures. Keep the same Go client and monitoring dashboard.
- [ ] **T07.6** Sweep engine concurrency and token-budget controls (`max_num_seqs`, `max_num_batched_tokens` or equivalent for your pinned version), changing one parameter at a time.
- [ ] **T07.7** Re-run benchmark workloads A, B and mixed lengths. Compare with static batching at equivalent offered rates and SLOs, not only maximum throughput. Use the same warmup and measurement rules.
- [ ] **T07.8** Optional: run Nsight Systems on a short representative workload (not the long endurance run) to investigate CPU scheduling gaps, kernel launches and GPU work. Publish only measured bottleneck claims.

**Exit gate:** reproducible comparison of sequential/static batching vs a production inference engine with workload, precision, latency and resource use visible. Tag `v0.5.0`.

**Video moment:** why token-level scheduling and memory management matter beyond an ordinary thread pool. Differences between engines also include kernel and runtime optimizations; don't attribute the whole speedup to batching alone.

## 8. Quantization and targeted optimizations (P1)

- [ ] **T08.1** Establish the best feasible BF16 configuration as the reference. Measure weight memory, cache capacity and throughput.
- [ ] **T08.2** Test one or more compatible prequantized variants of the same model (e.g. AWQ INT4 or FP8), verifying quantization support for the RTX 5070 Ti and pinned runtime. Record model revision/quantizer and actual dtype; do not assume quantized inference is always faster.
- [ ] **T08.3** Evaluate a fixed non-synthetic quality set (e.g. 100–500 classification/extraction questions with labels). Report accuracy/exact-match or structured-output validity before claiming acceptable quantization trade-offs.
- [ ] **T08.4** Compare performance at the same prompt and decode lengths; then separately test larger feasible concurrency/contexts enabled by reduced memory.
- [ ] **T08.5** Run a separate prefix-cache experiment: cold cache, shared long prefix with varied suffixes, and unrelated prompts. Record hit rate, TTFT and end-to-end goodput. Prefix KV reuse is valid; full-response caching isn't part of this target.
- [ ] **T08.6** Test chunked-prefill / scheduler settings if available using short and long mixed prompts. Check whether throughput gains harm tail latency.
- [ ] **T08.7** Optional after the core milestone: compare llama.cpp with a matched-model GGUF quantization and/or SGLang; disclose precision/kernel differences. Optionally test compatible speculative decoding and measure accepted draft tokens and end-to-end throughput.
- [ ] **T08.8** Choose the winning configuration based on goodput, quality, stability, peak memory and actual throughput—not simply the highest token/sec value. Record rejected configurations and why.

**Exit gate:** selected final configuration reproducibly beats or explains trade-offs against the baseline. Tag `v0.6.0`.

## 9. Failure testing and endurance preparation (P1)

- [ ] **T09.1** Make accounting explicit: planned logical IDs, offered/scheduled, sent attempts, unique successful completions, failed logical requests, retries, in-flight and dropped-before-send. Ensure no ID can count twice.
- [ ] **T09.2** For long runs, persist client outcomes durably in append-only logs or a local database with uniqueness constraints. Persist a run manifest and checkpoint ranges, not just a counter in RAM.
- [ ] **T09.3** On resume, replay only unresolved logical IDs; preserve previous run records, attempt counters, and wall-clock elapsed time including downtime. If an attempt completed on Beast but its response was lost, a retry might actually execute twice; never claim exactly-once model execution. Count confirmed valid results once per logical ID.
- [ ] **T09.4** Test a client disconnect, server restart, malformed request, timeout, and an overloaded queue. Verify the system recovers or terminates cleanly, and failure metrics remain accurate.
- [ ] **T09.5** Run a 10,000-request validation using the chosen config. Check correctness of accounting, latency SLO, memory stability, load generator CPU/network headroom and metrics.
- [ ] **T09.6** Run a 100,000-request soak or a multi-hour sustained test. Check thermal behavior, memory/log growth, dashboard/telemetry continuity and successful request rate.
- [ ] **T09.7** Estimate final runtime and electrical energy from observed throughput and average whole-system power (if measured). GPU-reported power alone is not whole-machine consumption.

```text
Estimated hours = 1,000,000 / (measured successful req/sec * 3600)
Energy (kWh)    = mean measured system power (W) * hours / 1000
```

**Exit gate:** soak test completes with stable resources and correct accounting; recovery procedure tested. Choose a safe sustained offered rate with margin below the observed overload point.

## 10. The final one-million-request experiment (P0 final milestone)

- [ ] **T10.1** Freeze hardware, software, model, workload, SLO, engine settings, request rate and concurrency in a final manifest. Label synthetic workload separately from real-task quality evaluation.
- [ ] **T10.2** Allocate disjoint request IDs 0–499,999 to Legion and 500,000–999,999 to Acer (split differently if client capacity demands it; document the actual ranges).
- [ ] **T10.3** Start Prometheus/Grafana and telemetry, capture initial GPU state, warm up with extra IDs that do not count toward the target, start both clients and mark wall-clock start.
- [ ] **T10.4** Monitor completed vs offered rate, unique IDs, failures, SLO goodput, temperatures/power, cache usage, and disk/queue growth. Stop or lower load if unsafe conditions or unrecoverable errors appear; log any rate changes.
- [ ] **T10.5** Continue until one million distinct logical IDs have valid confirmed responses. If not all finish within 24 hours, report the actual duration and remaining IDs; don't manufacture a pass by counting attempts.
- [ ] **T10.6** Merge outputs and prove: exactly 1M unique successful IDs, no gaps/duplicates in target ID space, attempts and failures reconciled, total generated tokens and elapsed time measured. Record first-attempt success separately from eventual completion.
- [ ] **T10.7** Publish run manifest, aggregate results, latency/throughput plots, peak VRAM, quality check, SLO goodput, power/energy if measured, and honest replication instructions; retain raw run evidence and git tag.

**Exit gate:** a verified million-request result, or an honest report of the highest stable capacity and why the target was not met. Tag `v1.0.0` only after finishing the reproducible demo.

## 11. Video and portfolio package (P2)

- [ ] **T11.1** Record an initial shot showing all three machines and the LAN topology.
- [ ] **T11.2** Capture terminal demos and dashboard footage at each milestone; preserve baseline/optimized chart data rather than simulating results.
- [ ] **T11.3** Explain the difference between request rate, token throughput, concurrency, latency and goodput. Use the same primary workload throughout comparative charts.
- [ ] **T11.4** Show a failure case and recovery: request rate rises, saturation occurs, queues grow, and the measured improvement or backpressure restores stability.
- [ ] **T11.5** Make the final video story: naive baseline → concurrency bottleneck → static batch → continuous scheduling/PagedAttention → quantization and selective optimizations → million-request attempt → lessons.
- [ ] **T11.6** Publish repository README, architecture, reproducible commands, benchmark methodology, result plots and known limitations. Keep credentials/private LAN details and full raw prompts out of public footage.
- [ ] **T11.7** Write measured resume bullets only after obtaining results: "Built a distributed Go load-testing harness across three hosts; evaluated single-GPU inference serving with [verified throughput], [verified latency] and [verified completed requests]."

**Possible title:** Can a Single GPU Handle 1 Million LLM Requests?  
**Alternative if the target isn't reached:** I Stress Tested a 4B LLM on a Single RTX 5070 Ti.

## Benchmark ledger template

| Run ID | Workload | Engine | Dtype | Client mode / rate | Concurrency | Successful req/s | Output tok/s | p95 TTFT | p95 E2E | SLO goodput | Peak VRAM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline-001 | A | Transformers | BF16 | closed | 1 | TBD | TBD | TBD | TBD | TBD | TBD | |
| static-001 | A | Transformers | BF16 | closed | TBD | TBD | TBD | TBD | TBD | TBD | TBD | |
| vllm-001 | A | vLLM | BF16 | open / TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | |
| quant-001 | A | vLLM | TBD | open / TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | |

Report median and run-to-run variation for short repeats; for each run compute percentiles across all eligible requests from both clients; retain underlying histograms or samples. State if lengths, sampling, hardware settings or precision differ.

## First implementation session — stop after a working vertical slice

Do not start with Grafana, Redis or a complicated distributed coordinator.

- [ ] Create repo and workload config (Phase 1).
- [ ] Verify WSL2/LAN access from both clients (Phase 2).
- [ ] Serve the pinned model on Beast and generate one valid remote response (Phase 3).
- [ ] Implement a minimal Go client that sends one prompt from Legion and one from Acer (early Phase 4).
- [ ] Capture sequential throughput with 100 requests and commit the result.

Then return to Phase 4 and build the robust load generator. Implement the core path before expanding the infrastructure.

## Reference material

- Inspiration: [Cododev — Let's Handle 1 Million Requests per Second](https://youtu.be/W4EwfEU8CGA) (HTTP scaling, not LLM inference).
- Model: [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B).
- Benchmark cross-check: [vLLM serving benchmark documentation](https://docs.vllm.ai/en/stable/cli/bench/serve/).
- Metrics: [vLLM production metrics](https://docs.vllm.ai/en/stable/usage/metrics/).
- Alternative runtime: [llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

Pin exact versions and check their documentation before invoking version-dependent engine options. All performance targets and proposed hardware capacities in this plan are hypotheses until measured on Beast.
