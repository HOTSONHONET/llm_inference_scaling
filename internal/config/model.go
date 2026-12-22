package config

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
)

type ModelConfig struct {
	ModelID        string  `json:"model_id"`
	Revision       string  `json:"revision"`
	Device         string  `json:"device"`
	Dtype          string  `json:"dtype"`
	MaxModelLen    int     `json:"max_model_len"`
	Quantization   *string `json:"quantization"`
	EnableThinking bool    `json:"enable_thinking"`
}

func LoadModelConfig(path string) (*ModelConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var config ModelConfig
	err = json.Unmarshal(data, &config)
	if err != nil {
		return nil, err
	}

	if err := config.Validate(); err != nil {
		return nil, err
	}

	return &config, nil
}

func (config *ModelConfig) Validate() error {
	if len(config.ModelID) == 0 {
		return fmt.Errorf("ModelID should not be empty")
	}

	if len(config.Revision) == 0 {
		return fmt.Errorf("Model revision should not be empty")
	}

	valid_devices := []string{"cpu", "cuda"}
	if !slices.Contains(valid_devices, config.Device) {
		return fmt.Errorf("Invalid device input, please choose between %v", valid_devices)
	}

	valid_dtypes := []string{"bfloat16", "float", "float16", "float32"}
	if !slices.Contains(valid_dtypes, config.Dtype) {
		return fmt.Errorf("Invalid dtype input, please choose between %v", valid_dtypes)
	}

	if config.MaxModelLen <= 0 {
		return fmt.Errorf("MaxModelLen can't be less than equal to zero")
	}

	return nil
}
