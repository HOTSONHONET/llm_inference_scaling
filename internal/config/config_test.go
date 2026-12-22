package config

import (
	"os"
	"path/filepath"
	"testing"
)

func validModelConfig() ModelConfig {
	return ModelConfig{
		ModelID:        "Qwen/Qwen3-4B",
		Revision:       "1cfa9a7208912126459214e8b04321603b3df60c",
		Device:         "cuda",
		Dtype:          "bfloat16",
		MaxModelLen:    2048,
		Quantization:   nil,
		EnableThinking: false,
	}
}

func TestModelConfigValidation(t *testing.T) {
	tests := []struct {
		name    string
		modify  func(*ModelConfig)
		wantErr bool
	}{
		{
			name:    "Valid configuration",
			modify:  func(c *ModelConfig) {},
			wantErr: false,
		},
		{
			name:    "Empty model ID",
			modify:  func(c *ModelConfig) { c.ModelID = "" },
			wantErr: true,
		},
		{
			name:    "Empty revision",
			modify:  func(c *ModelConfig) { c.Revision = "" },
			wantErr: true,
		},
		{
			name:    "Empty device",
			modify:  func(c *ModelConfig) { c.Device = "" },
			wantErr: true,
		},
		{
			name:    "Invalid device",
			modify:  func(c *ModelConfig) { c.Device = "unknown" },
			wantErr: true,
		},
		{
			name:    "Invalid dtype",
			modify:  func(c *ModelConfig) { c.Dtype = "invalid" },
			wantErr: true,
		},
		{
			name:    "Zero context length",
			modify:  func(c *ModelConfig) { c.MaxModelLen = 0 },
			wantErr: true,
		},
		{
			name:    "Negative context length",
			modify:  func(c *ModelConfig) { c.MaxModelLen = -1024 },
			wantErr: true,
		},
		{
			name:    "Thinking mode enabled",
			modify:  func(c *ModelConfig) { c.EnableThinking = true },
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := validModelConfig()
			tt.modify(&config)

			err := config.Validate()

			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr = %v",
					err, tt.wantErr)
			}
		})
	}
}

func validWorkloadConfig() WorkloadConfig {
	return WorkloadConfig{
		Seed: 42,
		Sampling: SamplingConfig{
			Strategy:  "greedy",
			IgnoreEOS: true,
		},
		Profiles: map[string]WorkloadProfile{
			"short": {
				InputTokens:  256,
				OutputTokens: 32,
			},
			"medium": {
				InputTokens:  512,
				OutputTokens: 64,
			},
			"long": {
				InputTokens:  1024,
				OutputTokens: 128,
			},
		},
	}
}

func TestWorkloadConfigValidation(t *testing.T) {
	tests := []struct {
		name    string
		modify  func(*WorkloadConfig)
		wantErr bool
	}{
		{
			name:    "Valid workload",
			modify:  func(c *WorkloadConfig) {},
			wantErr: false,
		},
		{
			name: "Empty profiles",
			modify: func(c *WorkloadConfig) {
				c.Profiles = map[string]WorkloadProfile{}
			},
			wantErr: true,
		},
		{
			name: "Nil profiles",
			modify: func(c *WorkloadConfig) {
				c.Profiles = nil
			},
			wantErr: true,
		},
		{
			name: "Invalid sampling strategy",
			modify: func(c *WorkloadConfig) {
				c.Sampling.Strategy = "invalid"
			},
			wantErr: true,
		},
		{
			name: "Zero input tokens",
			modify: func(c *WorkloadConfig) {
				c.Profiles["short"] = WorkloadProfile{0, 32}
			},
			wantErr: true,
		},
		{
			name: "Negative input tokens",
			modify: func(c *WorkloadConfig) {
				c.Profiles["short"] = WorkloadProfile{-256, 32}
			},
			wantErr: true,
		},
		{
			name: "Zero output tokens",
			modify: func(c *WorkloadConfig) {
				c.Profiles["short"] = WorkloadProfile{256, 0}
			},
			wantErr: true,
		},
		{
			name: "Negative output tokens",
			modify: func(c *WorkloadConfig) {
				c.Profiles["short"] = WorkloadProfile{256, -32}
			},
			wantErr: true,
		},
		{
			name: "Invalid secondary profile",
			modify: func(c *WorkloadConfig) {
				c.Profiles["long"] = WorkloadProfile{1024, -128}
			},
			wantErr: true,
		},
		{
			name: "Additional custom profile",
			modify: func(c *WorkloadConfig) {
				c.Profiles["custom"] = WorkloadProfile{128, 16}
			},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := validWorkloadConfig()
			tt.modify(&config)

			err := config.Validate()

			if (err != nil) != tt.wantErr {
				t.Errorf("Validate() error = %v, wantErr = %v",
					err, tt.wantErr)
			}
		})
	}
}

func TestValidateConfigs(t *testing.T) {
	tests := []struct {
		name         string
		contextLen   int
		inputTokens  int
		outputTokens int
		wantErr      bool
	}{
		{"Normal workload", 2048, 1024, 128, false},
		{"Exactly at boundary", 2048, 1920, 128, false},
		{"Exceeds by one token", 2048, 1921, 128, true},
		{"Input exceeds context", 2048, 4096, 128, true},
		{"Output exceeds context", 2048, 256, 4096, true},
		{"Both exceed context", 2048, 4096, 4096, true},
		{"Small valid context", 128, 64, 64, false},
		{"Minimum valid workload", 2048, 1, 1, false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			model := validModelConfig()
			model.MaxModelLen = tt.contextLen

			workload := validWorkloadConfig()
			workload.Profiles = map[string]WorkloadProfile{
				"test": {
					InputTokens:  tt.inputTokens,
					OutputTokens: tt.outputTokens,
				},
			}

			err := ValidateConfigs(&model, &workload)

			if (err != nil) != tt.wantErr {
				t.Errorf("ValidateConfigs() error = %v, wantErr = %v",
					err, tt.wantErr)
			}
		})
	}
}

func TestLoadModelConfig(t *testing.T) {
	tests := []struct {
		name    string
		content string
		wantErr bool
	}{
		{
			name: "Valid JSON",
			content: `{
                "model_id": "Qwen/Qwen3-4B",
                "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
                "device": "cuda",
                "dtype": "bfloat16",
                "max_model_len": 2048,
                "quantization": null,
                "enable_thinking": false
            }`,
			wantErr: false,
		},
		{
			name:    "Malformed JSON",
			content: `{"model_id":`,
			wantErr: true,
		},
		{
			name:    "Empty JSON file",
			content: ``,
			wantErr: true,
		},
		{
			name:    "Empty JSON object",
			content: `{}`,
			wantErr: true,
		},
		{
			name:    "Incorrect field type",
			content: `{"max_model_len": "2048"}`,
			wantErr: true,
		},
		{
			name:    "JSON array instead of object",
			content: `[]`,
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "model.json")

			err := os.WriteFile(path, []byte(tt.content), 0644)
			if err != nil {
				t.Fatal(err)
			}

			_, err = LoadModelConfig(path)

			if (err != nil) != tt.wantErr {
				t.Errorf("LoadModelConfig() error = %v, wantErr = %v",
					err, tt.wantErr)
			}
		})
	}
}

func TestModelConfigFileNotFound(t *testing.T) {
	path := filepath.Join(t.TempDir(), "nonexistent.json")

	_, err := LoadModelConfig(path)

	if err == nil {
		t.Fatal("Expected file not found error")
	}
}

func TestWorkloadConfigFileNotFound(t *testing.T) {
	path := filepath.Join(t.TempDir(), "nonexistent.json")

	_, err := LoadWorkloadConfig(path)

	if err == nil {
		t.Fatal("Expected file not found error")
	}
}
