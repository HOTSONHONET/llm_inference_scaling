package config

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"
)

type SamplingConfig struct {
	Strategy  string `json:"strategy"`
	IgnoreEOS bool   `json:"ignore_eos"`
}

type WorkloadProfile struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

type WorkloadConfig struct {
	Seed     int64                      `json:"seed"`
	Sampling SamplingConfig             `json:"sampling"`
	Profiles map[string]WorkloadProfile `json:"profiles"`
}

func LoadWorkloadConfig(path string) (*WorkloadConfig, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var config WorkloadConfig
	err = json.Unmarshal(data, &config)
	if err != nil {
		return nil, err
	}

	if err := config.Validate(); err != nil {
		return nil, err
	}

	return &config, nil
}

func (config *WorkloadConfig) Validate() error {

	sampling_strategies := []string{"greedy"}
	if !slices.Contains(sampling_strategies, config.Sampling.Strategy) {
		return fmt.Errorf("Sampling strategy should be from this list %v", sampling_strategies)
	}

	if len(config.Profiles) == 0 {
		return fmt.Errorf("Please provide valid profiles for inference")
	}

	for k, v := range config.Profiles {
		if v.InputTokens <= 0 {
			return fmt.Errorf("InputTokens for %s can't be less than equal to 0", k)
		}
		if v.OutputTokens <= 0 {
			return fmt.Errorf("OutputTokens for %s can't be less than equal to 0", k)
		}
	}

	return nil
}

func ValidateConfigs(
	model *ModelConfig,
	workload *WorkloadConfig,
) error {
	for k, v := range workload.Profiles {
		if v.InputTokens+v.OutputTokens > model.MaxModelLen {
			return fmt.Errorf("InputTokens and OutputTokens exceeds Maxlen for profile: %s", k)
		}
	}

	return nil
}
