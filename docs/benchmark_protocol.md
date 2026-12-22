# Benchmark contract (v1)

## Purpose

Establish the sequential baseline, compare one optimization at a time, and measure the sustained rate at which Beast completes valid inference requests. One million completed logical IDs is the milestone; 24 hours is a stretch target, not a guarantee.

## Workload

- Primary: 256 prompt tokens (including the serialized chat template), 32 output tokens.
- Additional controlled profiles: 512/64 and 1024/128 input/output tokens.
- Synthetic benchmark prompts are token ID lists sent to an OpenAI-compatible `/v1/completions` endpoint. The prompt is already serialized with the non-thinking template; the server must not add another template or extra special tokens. Verify actual prompt usage before accepting a comparison. Raw token ID input support is part of our future baseline API contract.
- Fixed-length synthetic generation uses greedy sampling and suppresses EOS stopping; each successful response must report the intended number of generated tokens. This is not a model-quality evaluation. Use normal EOS/sampling for a separate semantic quality set.
- Keep all response caching off; switch prefix caching on only for a dedicated comparison.
- Reuse identical fixtures across engines/repeats. Use disjoint ID ranges across clients and separate IDs for warmup; record fixture SHA-256, model and tokenizer revisions, Python/dependency versions.

## What counts as a completed request?

A unique logical request ID that returns a valid completed inference and the expected generation length. HTTP 200 alone, health checks, queue acknowledgements, incomplete SSE streams, errors and retries are not successful logical requests. An individual request may execute more than once if retried after a lost response; deduplicate confirmed logical results without claiming exactly-once execution.

## Measurement protocol

1. Record code revision, model revision, runtime/precision/config, hardware and software versions, input/output length, fixture digest, client mode and offered request rate.
2. Start with one in-flight request, warm up outside the measurement window, then measure 100 requests.
3. Repeat short configurations at least 3 times; report median throughput and run-to-run variation. Sweep closed-loop concurrency and then open-loop rate separately. On overload, record client delays/rejections instead of silently reducing the arrival rate.
4. Record elapsed time from scheduling of the first measured request to terminal completion of the final measured request (including drain time). Record offered, sent, completed, failed, timed out, dropped and in-flight counts; use disjoint IDs and merged request-level events/histograms.
5. Report successful requests/s, aggregate generated tokens/s, aggregate input tokens/s, p50/p95/p99 full latency, TTFT measured from send to first generated content, peak VRAM and utilization. A streaming chunk is not necessarily one token; don't calculate inter-token timing from chunk counts without validating the mapping. Report unavailable metrics as N/A.
6. Provisional SLO: p95 TTFT <= 2 seconds, p95 scheduled-arrival-to-completion latency <= 10 seconds, and >=99% first-attempt success. Freeze these after the baseline or explicitly version a revision. Per-request goodput counts valid requests satisfying both latency bounds per elapsed second.
7. Store a manifest and results under an ignored run directory. Commit only reviewed aggregate summaries and reproducible config files. Do not publish credentials, local IP addresses, or raw private prompts.

## Initial commands to run after Phase 1

On Beast: capture `nvidia-smi`, Python and OS versions. On Acer/Legion: measure LAN latency and verify a simple HTTP health endpoint in Phase 2. Do not run an endurance benchmark until the real model server, client, metrics and accounting pass their exit gates.
