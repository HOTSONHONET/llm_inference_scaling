package loadgen

import (
	"context"
	"fmt"
	"os"
	"sync"
	"time"

	"github.com/HOTSONHONET/llm_inference_scaling/internal/client"
	"github.com/schollz/progressbar/v3"
)

type ConcurrentResponse struct {
	clientLatency time.Duration
	prediction    *client.PredictResponse
	err           error
}

func RunConcurrent(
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
		progressbar.OptionSetDescription("Concurrent benchmark"),
		progressbar.OptionSetWriter(os.Stderr),
		progressbar.OptionSetWidth(30),
		progressbar.OptionShowCount(),
		progressbar.OptionShowIts(),
		progressbar.OptionSetItsString("req"),
		progressbar.OptionSetPredictTime(true),
		progressbar.OptionThrottle(200*time.Millisecond),
	)

	var wg sync.WaitGroup

	jobs := make(chan client.PredictRequest, config.Concurrency)
	predictions := make(chan ConcurrentResponse, config.Concurrency)

	start := time.Now()
	result := BenchmarkResult{}

	wg.Add(config.Concurrency)

	for range config.Concurrency {
		go func() {
			defer wg.Done()
			for req := range jobs {
				// Measure request start time
				requestStart := time.Now()

				// Call inferenceClient.Generate(ctx, req)
				prediction, err := inferenceClient.Generate(ctx, req)

				// Calculate client latency
				clientLatency := time.Since(requestStart)

				// Send ConcurrentResponse to predictions
				predictions <- ConcurrentResponse{
					clientLatency: clientLatency,
					prediction:    prediction,
					err:           err,
				}
			}
		}()
	}

	go func() {
		defer close(jobs)

		for range config.TotalRequests {
			jobs <- request
		}
	}()

	go func() {
		wg.Wait()
		close(predictions)
	}()

	for pred := range predictions {
		// Increment total requests
		result.TotalRequests++

		// Update progress bar
		_ = bar.Add(1)

		// Handle errors
		if pred.err != nil {
			result.FailedRequests++
			continue
		}

		// Accumulate metrics
		result.SuccessfulRequests++
		result.TotalInputTokens += pred.prediction.InputTokens
		result.TotalOutputTokens += pred.prediction.OutputTokens
		result.TotalInferenceTime += time.Duration(pred.prediction.Elapsed * float64(time.Second))
		result.TotalClientLatency += pred.clientLatency
	}

	result.Duration = time.Since(start)
	fmt.Fprintln(os.Stderr)

	return &result, nil
}
