from fastapi import APIRouter, Request, Body, HTTPException
import traceback

# Hey, this router handles all the HTTP traffic for our frontend.
# It acts as the bridge between the UI and our core logic.
router = APIRouter()


@router.get("/api/state")
def get_state(request: Request):
    # This just asks the StateManager: "What does the factory look like right now?"
    try:
        state_manager = request.app.state.state_manager
        return state_manager.get_full_state()
    except Exception as e:
        # Print the full traceback to the terminal so we can debug it
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/compute")
def compute_decisions(request: Request):
    # Ask our three strategies what they'd each do right now.
    # We don't change the environment — just getting opinions!
    try:
        state_manager = request.app.state.state_manager
        result = state_manager.compute_decisions()
        
        # Clean up any numpy types that JSON can't handle
        import numpy as np
        def clean(obj):
            if isinstance(obj, dict):
                return {k: clean(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [clean(v) for v in obj]
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.bool_):
                return bool(obj)
            return obj
        
        return clean(result)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/apply")
def apply_action(request: Request, payload: dict = Body(...)):
    # The user has made their final decision — apply it and advance the sim!
    try:
        state_manager = request.app.state.state_manager
        action_int = payload.get("action")
        if action_int is None:
            raise HTTPException(status_code=400, detail="Missing 'action' in request body")
        result = state_manager.apply_action(int(action_int))
        return result
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/api/explain")
def explain_decisions(payload: dict = Body(...)):
    # The user clicked "LLM Explain" — send the benchmark data to an LLM
    # and get back a plain-English explanation of what each strategy chose and why.
    try:
        from backend.core.xai.llm_explainer import LLMExplainer
        # We create the explainer here (not at module load) so a missing API key
        # only fails when this endpoint is actually called, not on server startup.
        explainer = LLMExplainer(provider='gemini')
        benchmark_result = payload.get("benchmark_result")
        if not benchmark_result:
            raise HTTPException(status_code=400, detail="Missing 'benchmark_result' in body")
        explanation = explainer.explain_sync(benchmark_result)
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
