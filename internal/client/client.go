package client

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

func NewInferenceClient(baseURL string, timeout time.Duration) *InferenceClient {
	cleanURL := strings.TrimRight(baseURL, "/")
	if timeout == 0 {
		timeout = 60 * time.Second
	}
	return &InferenceClient{
		BaseURL: cleanURL,
		HTTPClient: &http.Client{
			Timeout: timeout,
		},
	}
}

func (c *InferenceClient) Generate(
	ctx context.Context,
	request PredictRequest,
) (*PredictResponse, error) {

	body, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal the request: %w", err)
	}

	req, err := http.NewRequestWithContext(
		ctx,
		http.MethodPost,
		c.BaseURL+"/v1/chat/completions",
		bytes.NewBuffer(body),
	)

	if err != nil {
		return nil, fmt.Errorf("failed to create request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errorBody, _ := io.ReadAll(
			io.LimitReader(resp.Body, 4096),
		)

		return nil, fmt.Errorf(
			"HTTP %d: %s",
			resp.StatusCode,
			string(errorBody),
		)
	}

	var prediction PredictResponse
	if err = json.NewDecoder(resp.Body).Decode(&prediction); err != nil {
		return nil, fmt.Errorf("failed to decode response: %w", err)
	}

	return &prediction, nil
}
