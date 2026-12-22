from typing import Literal
from pydantic import BaseModel, Field, field_validator, model_validator

Neuron = Literal["LIF", "IF", "Izhikevich", "Adaptive LIF"]
Encoding = Literal["rate", "temporal", "population"]


class SimulationConfig(BaseModel):
    neuron: Neuron = "LIF"
    encoding: Encoding = "rate"
    layers: list[int] = Field(default_factory=lambda: [12, 16, 8], min_length=2, max_length=5)
    steps: int = Field(80, ge=2, le=400)
    threshold: float = Field(1.0, gt=0, le=5)
    decay: float = Field(0.9, ge=0, le=1)
    input_rate: float = Field(0.65, ge=0, le=1)
    adaptation: float = Field(0.15, ge=0, le=2)
    stdp: bool = True
    stdp_lr: float = Field(0.015, ge=0, le=0.1)
    stdp_depression_ratio: float = Field(1.0, ge=0.5, le=2)
    weight_normalization: bool = True
    homeostasis: bool = True
    target_rate: float = Field(0.22, gt=0, lt=1)
    homeostasis_lr: float = Field(0.035, gt=0, le=0.2)
    synaptic_budget: float = Field(1.5, gt=0.1, le=5)
    seed: int = Field(42, ge=0, le=2**32 - 1)

    @field_validator("layers")
    @classmethod
    def valid_layers(cls, value):
        if any(n < 1 or n > 64 for n in value):
            raise ValueError("Simulation layer widths must be 1–64")
        return value


class TrainConfig(BaseModel):
    dataset: str = Field("digits", pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    neuron: Neuron = "LIF"
    encoding: Encoding = "rate"
    hidden: list[int] = Field(default_factory=lambda: [128, 64], min_length=1, max_length=5)
    steps: int = Field(12, ge=2, le=128)
    threshold: float = Field(1.0, gt=0, le=5)
    decay: float = Field(0.9, ge=0, le=1)
    adaptation: float = Field(0.15, ge=0, le=2)
    epochs: int = Field(3, ge=1, le=100)
    batch_size: int = Field(64, ge=1, le=512)
    lr: float = Field(0.001, gt=0, le=0.1)
    seed: int = Field(42, ge=0, le=2**32 - 1)
    split_seed: int = Field(2026, ge=0, le=2**32 - 1)
    validation_fraction: float = Field(0.1, ge=0.05, le=0.3)
    evaluation_split: Literal["validation", "test"] = "validation"
    limit: int = Field(2500, ge=100, le=60000)
    noise: float = Field(0.0, ge=0, le=1)
    sparsity: float = Field(0.0, ge=0, lt=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    model: Literal["SNN", "ANN", "both"] = "both"

    @field_validator("hidden")
    @classmethod
    def valid_hidden(cls, value):
        if any(n < 2 or n > 1024 for n in value):
            raise ValueError("Hidden widths must be 2–1024")
        return value


class SweepConfig(BaseModel):
    base: TrainConfig
    parameter: Literal["threshold", "steps", "noise", "neuron", "encoding", "sparsity"]
    values: list = Field(min_length=2, max_length=10)
    repeats: int = Field(3, ge=1, le=10)

    @model_validator(mode="after")
    def validation_only(self):
        self.base = self.base.model_copy(update={"evaluation_split": "validation"})
        return self


class PlasticityConfig(BaseModel):
    base: SimulationConfig = Field(default_factory=SimulationConfig)
    rates: list[float] = Field(
        default_factory=lambda: [0.0, 0.005, 0.015, 0.03], min_length=2, max_length=10
    )
    repeats: int = Field(3, ge=1, le=10)

    @field_validator("rates")
    @classmethod
    def valid_rates(cls, value):
        if any(not 0 <= r <= 0.1 for r in value):
            raise ValueError("STDP rate must be in [0, 0.1]")
        return value


class ReplicationConfig(BaseModel):
    """Predeclared paired comparisons across fixed data partitions."""

    base: TrainConfig
    seeds: list[int] = Field(
        default_factory=lambda: [42, 43, 44, 45, 46], min_length=5, max_length=20
    )

    @field_validator("seeds")
    @classmethod
    def valid_seeds(cls, value):
        if len(set(value)) != len(value) or any(not 0 <= x <= 2**32 - 1 for x in value):
            raise ValueError("Use distinct unsigned 32-bit seeds.")
        return value

    @model_validator(mode="after")
    def paired_models(self):
        if self.base.model != "both":
            raise ValueError("Replication requires both models.")
        self.base = self.base.model_copy(update={"evaluation_split": "test"})
        return self
