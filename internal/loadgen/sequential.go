package loadgen

import (
	"context"
	"fmt"
	"os"
	"time"

	"github.com/HOTSONHONET/llm_inference_scaling/internal/client"
	"github.com/schollz/progressbar/v3"
)

func RunSequential(
	ctx context.Context,
	inferenceClient *client.InferenceClient,
	request client.PredictRequest,
	config BenchmarkConfig,
) (*BenchmarkResult, error) {

	if config.Concurrency <= 0 {
		return nil, fmt.Errorf("concurrency must be greater than zero")
	}

	if config.TotalRequests <= 0 {
		return nil, fmt.Errorf("total requests must be greater than zero")
	}

	if config.WarmupRequests < 0 {
		return nil, fmt.Errorf("warmup requests cannot be negative")
	}

	// Performing warm-up requests
	for range config.WarmupRequests {
		_, err := inferenceClient.Generate(ctx, request)
		if err != nil {
			return nil, fmt.Errorf("warmup request failed: %w", err)
		}
	}

	// Performing sequential load
	bar := progressbar.NewOptions(
		config.TotalRequests,
		progressbar.OptionSetDescription("Sequential benchmark"),
		progressbar.OptionSetWriter(os.Stderr),
		progressbar.OptionSetWidth(30),
		progressbar.OptionShowCount(),
		progressbar.OptionShowIts(),
		progressbar.OptionSetItsString("req"),
		progressbar.OptionSetPredictTime(true),
		progressbar.OptionThrottle(200*time.Millisecond),
	)

	result := BenchmarkResult{}

	start := time.Now()
	for range config.TotalRequests {

		requestStart := time.Now()
		prediction, err := inferenceClient.Generate(ctx, request)
		clientLatency := time.Since(requestStart)

		result.TotalRequests++
		_ = bar.Add(1)
		if err != nil {
			result.FailedRequests++
			continue
		}

		result.SuccessfulRequests++
		result.TotalInputTokens += prediction.InputTokens
		result.TotalOutputTokens += prediction.OutputTokens
		result.TotalInferenceTime += time.Duration(prediction.Elapsed * float64(time.Second))
		result.TotalClientLatency += clientLatency

	}

	result.Duration = time.Since(start)
	fmt.Fprintln(os.Stderr)

	return &result, nil
}
