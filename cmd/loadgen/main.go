package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"time"

	"github.com/HOTSONHONET/llm_inference_scaling/internal/client"
	"github.com/HOTSONHONET/llm_inference_scaling/internal/loadgen"
)

func main() {
	mode := flag.String(
		"mode", "sequential", "Benchmark mode: sequential or concurrent",
	)

	serverURL := flag.String(
		"url", "http://localhost:8080", "Inference server URL",
	)

	model := flag.String(
		"model", "Qwen/Qwen3-4B", "Model ID",
	)

	totalRequests := flag.Int(
		"requests", 100, "Total benchmark requests",
	)

	warmupRequests := flag.Int(
		"warmup", 10, "Number of warm-up requests",
	)

	concurrency := flag.Int(
		"concurrency", 1, "Number of concurrent workers",
	)

	maxTokens := flag.Int(
		"max-tokens", 32, "Maximum output tokens per request",
	)

	timeout := flag.Duration(
		"timeout", 60*time.Second, "HTTP request timeout",
	)

	prompt := flag.String(
		"prompt", "Explain CUDA threads", "Inference prompt",
	)

	flag.Parse()

	if *totalRequests <= 0 {
		log.Fatal("requests must be greater than zero")
	}

	if *warmupRequests < 0 {
		log.Fatal("warmup cannot be negative")
	}

	if *concurrency <= 0 {
		log.Fatal("concurrency must be greater than zero")
	}

	if *maxTokens <= 0 {
		log.Fatal("max-tokens must be greater than zero")
	}

	if *timeout <= 0 {
		log.Fatal("timeout must be greater than zero")
	}

	inferenceClient := client.NewInferenceClient(
		*serverURL,
		*timeout,
	)

	ctx := context.Background()

	request := client.PredictRequest{
		Model: *model,
		Messages: []client.RoleBasedPrompt{
			{
				Role:    "user",
				Content: *prompt,
			},
		},
		MaxTokens: *maxTokens,
		Stream:    false,
	}

	benchmarkConfig := loadgen.BenchmarkConfig{
		TotalRequests:  *totalRequests,
		WarmupRequests: *warmupRequests,
		Concurrency:    *concurrency,
	}

	var result *loadgen.BenchmarkResult
	var err error

	switch *mode {
	case "sequential":
		benchmarkConfig.Concurrency = 1

		result, err = loadgen.RunSequential(
			ctx,
			inferenceClient,
			request,
			benchmarkConfig,
		)

	case "concurrent":
		result, err = loadgen.RunConcurrent(
			ctx,
			inferenceClient,
			request,
			benchmarkConfig,
		)

	default:
		log.Fatalf("unsupported benchmark mode: %s", *mode)
	}

	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("%+v\n", result)
}
