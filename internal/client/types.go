package client

import (
	"net/http"
)

type InferenceClient struct {
	BaseURL    string
	HTTPClient *http.Client
}

type RoleBasedPrompt struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type PredictRequest struct {
	Model     string            `json:"model"`
	Messages  []RoleBasedPrompt `json:"messages"`
	MaxTokens int               `json:"max_tokens"`
	Stream    bool              `json:"stream"`
}

type PredictResponse struct {
	Response     string  `json:"response"`
	InputTokens  int     `json:"input_tokens"`
	OutputTokens int     `json:"output_tokens"`
	Elapsed      float64 `json:"elapsed"`
}
