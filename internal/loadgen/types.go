package loadgen

import "time"

type BenchmarkConfig struct {
	TotalRequests  int
	WarmupRequests int
	Concurrency    int
}

type BenchmarkResult struct {
	TotalRequests      int
	SuccessfulRequests int
	FailedRequests     int

	TotalInputTokens  int
	TotalOutputTokens int

	Duration           time.Duration
	TotalInferenceTime time.Duration
	TotalClientLatency time.Duration
}
