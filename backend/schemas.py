"""Pydantic request/response schemas for the FactoryMind REST API."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ApplyActionRequest(BaseModel):
    action: int = Field(..., ge=0, lt=220, description="Discrete action integer in [0, 219]")
    source: str = Field(default="model", description="Decision source: model, greedy, heuristic, or custom")


class ExplainRequest(BaseModel):
    benchmark_result: Dict[str, Any]


class SaveSimulationRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120, description="Human-readable simulation name")
    save_as_new: bool = Field(
        default=False,
        description="If true, always create a new saved record even if a simulation is currently loaded.",
    )


class SimulationSummary(BaseModel):
    id: int
    name: str
    steps_done: int
    total_steps: int
    cumulative_reward: float
    hitl_overrides: int
    created_at: str
    updated_at: str


class StepLogResponse(BaseModel):
    id: int
    simulation_id: int
    step: int
    action: int
    label: str
    source: str
    reward: float
    created_at: str
