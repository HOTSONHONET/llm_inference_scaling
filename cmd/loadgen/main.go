package main

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/HOTSONHONET/llm_inference_scaling/internal/client"
	"github.com/HOTSONHONET/llm_inference_scaling/internal/loadgen"
)

func main() {
	inference_client := client.NewInferenceClient(
		"http://localhost:8080/",
		60*time.Second,
	)

	ctx := context.Background()
	request := client.PredictRequest{
		Model: "Qwen/Qwen3-4B",
		Messages: []client.RoleBasedPrompt{
			{
				Role:    "user",
				Content: "Explain CUDA threads",
			},
		},
		MaxTokens: 32,
		Stream:    false,
	}

	benchmarkConfig := loadgen.BenchmarkConfig{
		TotalRequests:  100,
		WarmupRequests: 10,
		Concurrency:    1,
	}

	sequentialBencmarkRes, err := loadgen.RunSequential(
		ctx,
		inference_client,
		request,
		benchmarkConfig,
	)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println(sequentialBencmarkRes)
}
