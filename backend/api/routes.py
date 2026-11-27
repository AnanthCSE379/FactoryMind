from typing import List
import traceback
import numpy as np
from fastapi import APIRouter, HTTPException, Request

from backend import database
from backend.schemas import (
    ApplyActionRequest,
    ExplainRequest,
    SaveSimulationRequest,
    SimulationSummary,
    StepLogResponse,
)

router = APIRouter()


def _clean_numpy(obj):
    if isinstance(obj, dict):
        return {k: _clean_numpy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_numpy(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Live Simulation Endpoints
# ---------------------------------------------------------------------------

@router.get("/api/state")
def get_state(request: Request):
    try:
        state_manager = request.app.state.state_manager
        return state_manager.get_full_state()
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/compute")
def compute_decisions(request: Request):
    try:
        state_manager = request.app.state.state_manager
        result = state_manager.compute_decisions()
        return _clean_numpy(result)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/apply")
def apply_action(request: Request, payload: ApplyActionRequest):
    try:
        state_manager = request.app.state.state_manager
        return state_manager.apply_action(payload.action, source=payload.source)
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/explain")
def explain_decisions(payload: ExplainRequest):
    try:
        from backend.core.xai.llm_explainer import LLMExplainer

        explainer = LLMExplainer(provider="ollama")
        explanation = explainer.explain_sync(payload.benchmark_result)
        return {"explanation": explanation}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/reset")
def reset_environment(request: Request):
    try:
        state_manager = request.app.state.state_manager
        return state_manager.reset()
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/valid-actions")
def get_valid_actions(request: Request):
    try:
        state_manager = request.app.state.state_manager
        return state_manager.get_valid_actions()
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# SQLite Simulation Persistence CRUD Endpoints
# ---------------------------------------------------------------------------

@router.get("/api/simulations", response_model=List[SimulationSummary])
def list_simulations():
    try:
        return database.list_simulations()
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/simulations", response_model=SimulationSummary, status_code=201)
def save_simulation(request: Request, payload: SaveSimulationRequest):
    try:
        state_manager = request.app.state.state_manager
        return state_manager.save_simulation(
            name=payload.name,
            save_as_new=payload.save_as_new,
        )
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/simulations/{sim_id}/load")
def load_simulation(sim_id: int, request: Request):
    try:
        state_manager = request.app.state.state_manager
        loaded = state_manager.load_simulation(sim_id)
        if loaded is None:
            raise HTTPException(status_code=404, detail=f"Simulation {sim_id} not found")
        return loaded
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/simulations/{sim_id}/logs", response_model=List[StepLogResponse])
def get_simulation_logs(sim_id: int):
    try:
        sim = database.get_simulation(sim_id)
        if sim is None:
            raise HTTPException(status_code=404, detail=f"Simulation {sim_id} not found")
        return database.get_step_logs(sim_id)
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/api/simulations/{sim_id}")
def delete_simulation(sim_id: int, request: Request):
    try:
        deleted = database.delete_simulation(sim_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Simulation {sim_id} not found")
        request.app.state.state_manager.clear_active_if_deleted(sim_id)
        return {"deleted": True, "id": sim_id}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
