"""
Heuristic Benchmarking Module for Explainable AI.

At every simulation step, this module runs the model, greedy, and heuristic
strategies on the same observation/mask pair and produces a comparative
explanation of where they agree and diverge.
"""

import numpy as np
from backend.core.environment.model_env import ModelEnv, MAX_TASK_COUNT, MAX_WORKERS


# ---------------------------------------------------------------------------
# Human-readable label helpers
# ---------------------------------------------------------------------------

def _decode_action(action: int) -> dict:
    """Decode a flat Discrete(220) action into worker/task components."""
    worker_id = action // (MAX_TASK_COUNT + 2)
    raw_task = action % (MAX_TASK_COUNT + 2)

    if raw_task < MAX_TASK_COUNT:
        action_type = "assign"
        task_id = raw_task
        label = f"Assign Worker {worker_id} → Task {task_id}"
    elif raw_task == MAX_TASK_COUNT:
        action_type = "rest"
        task_id = -1
        label = f"Send Worker {worker_id} to Rest"
    else:
        action_type = "nope"
        task_id = -1
        label = f"Worker {worker_id}: No-Op (Nope)"

    return {
        "action": int(action),
        "worker_id": int(worker_id),
        "task_id": int(task_id),
        "action_type": action_type,
        "label": label,
    }


def _get_worker_state_label(state: np.ndarray, env: ModelEnv, worker_id: int) -> str:
    """Return a human-readable state for a worker."""
    if state[env.WORKER_AVAIL_OFFSET + worker_id] == 1:
        return "Available"
    if state[env.WORKER_FATIG_OFFSET + worker_id] == 1:
        return "Fatigued"
    if state[env.WORKER_REST_OFFSET + worker_id] == 1:
        return "Resting"
    if state[env.WORKER_WORK_OFFSET + worker_id] == 1:
        return "Working"
    return "Unknown"


# ---------------------------------------------------------------------------
# Core benchmark class
# ---------------------------------------------------------------------------

class HeuristicBenchmark:
    """
    Runs the model, greedy, and heuristic strategies on the same env snapshot
    and returns a structured comparison dict suitable for the frontend or
    the LLM explainer.
    """

    def __init__(self, model_policy, greedy_policy, heuristic_policy):
        self.model_policy = model_policy
        self.greedy_policy = greedy_policy
        self.heuristic_policy = heuristic_policy

    def compare(self, env: ModelEnv) -> dict:
        """
        Run all three strategies on the *current* environment state (without
        advancing time) and return a comparison report.

        The environment is snapshotted before each strategy call and restored
        afterwards so the real state is never mutated.

        Returns:
            dict with keys:
              - model_decision: decoded action dict + confidence & top-k
              - greedy_decision: decoded action dict
              - heuristic_decision: decoded action dict
              - agreement: bool — True if all three chose the same action
              - divergences: list[str] — human-readable divergence notes
              - context: dict of per-worker health and state summaries
        """
        obs = env._get_obs()
        masks = env.action_masks()
        snapshot = env.saveSnapshot()

        # ---- Model (with probabilities) ----
        model_result = self.model_policy.takeActionWithProbabilities(obs, masks, top_k=3)
        model_decoded = _decode_action(model_result["action"])
        model_decoded["confidence"] = model_result["confidence"]
        model_decoded["top_k"] = [
            {**_decode_action(alt["action"]), "probability": alt["probability"]}
            for alt in model_result["top_k_actions"]
        ]
        env.restoreSnapshot(snapshot)

        # ---- Greedy (needs to call forwardTime internally) ----
        greedy_snapshot = env.saveSnapshot()
        _, greedy_action = self.greedy_policy.makeGreedyChoice(masks, env)
        greedy_decoded = _decode_action(int(greedy_action))
        env.restoreSnapshot(greedy_snapshot)

        # ---- Heuristic ----
        heuristic_action = self.heuristic_policy.takeAction(
            env.state, masks, env
        )
        heuristic_decoded = _decode_action(int(heuristic_action))
        env.restoreSnapshot(snapshot)

        # ---- Divergence analysis ----
        all_same = (
            model_decoded["action"] == greedy_decoded["action"] == heuristic_decoded["action"]
        )
        divergences = []

        if model_decoded["action"] != greedy_decoded["action"]:
            divergences.append(
                f"Model chose '{model_decoded['label']}' but Greedy chose '{greedy_decoded['label']}'."
            )
        if model_decoded["action"] != heuristic_decoded["action"]:
            divergences.append(
                f"Model chose '{model_decoded['label']}' but Heuristic chose '{heuristic_decoded['label']}'."
            )
        if greedy_decoded["action"] != heuristic_decoded["action"]:
            divergences.append(
                f"Greedy chose '{greedy_decoded['label']}' but Heuristic chose '{heuristic_decoded['label']}'."
            )

        # ---- Worker context (health + state summaries) ----
        context = {}
        for w in range(MAX_WORKERS):
            health = float(env.state[env.healthbar_offset + w])
            state_label = _get_worker_state_label(env.state, env, w)
            context[f"worker_{w}"] = {
                "health": round(health, 4),
                "state": state_label,
            }

        return {
            "model_decision": model_decoded,
            "greedy_decision": greedy_decoded,
            "heuristic_decision": heuristic_decoded,
            "agreement": all_same,
            "divergences": divergences,
            "context": context,
        }
