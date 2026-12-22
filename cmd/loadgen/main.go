package main

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/HOTSONHONET/llm_inference_scaling/internal/client"
)

func main() {
	inference_client := client.NewInferenceClient(
		"http://localhost:8080/",
		60*time.Second,
	)

	ctx := context.Background()
	response, err := inference_client.Generate(ctx, client.PredictRequest{
		Model: "Qwen/Qwen3-4B",
		Messages: []client.RoleBasedPrompt{
			{
				Role:    "user",
				Content: "Explain CUDA threads",
			},
		},
		MaxTokens: 32,
		Stream:    false,
	})
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println(response)
}
