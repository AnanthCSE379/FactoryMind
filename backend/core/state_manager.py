from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import numpy as np

from backend import database
from backend.core.environment.model_env import ModelEnv, MAX_WORKERS, MAX_TASK_COUNT, MAX_EPISODE_STEPS
from backend.core.strategies.model_strat import ModelPolicy
from backend.core.strategies.greedy import GreedyPolicy
from backend.core.strategies.heuristic import HeuristicPolicy
from backend.core.xai.benchmark import HeuristicBenchmark, _decode_action


class StateManager:
    """
    Coordinates the active FactoryMind simulation, strategy benchmarking,
    and SQLite persistence (save / load / step-log history).
    """

    def __init__(self):
        self.max_work_cap = np.random.randint(80, 150, MAX_WORKERS).tolist()
        self.task_comp = np.random.randint(30, 100, MAX_TASK_COUNT).tolist()
        self.max_rest_tim = np.random.randint(20, 60, MAX_WORKERS).tolist()

        self.env = ModelEnv(self.max_work_cap, self.task_comp, self.max_rest_tim)

        self.model_policy = ModelPolicy()
        self.greedy_policy = GreedyPolicy()
        self.heuristic_policy = HeuristicPolicy()

        self.benchmark = HeuristicBenchmark(
            self.model_policy,
            self.greedy_policy,
            self.heuristic_policy,
        )

        # Persistence tracking for the active session
        self.active_simulation_id: Optional[int] = None
        self.active_simulation_name: Optional[str] = None
        self.cumulative_reward: float = 0.0
        self.hitl_overrides: int = 0
        self.pending_logs: List[Dict[str, Any]] = []

    def _steps_done(self) -> int:
        return MAX_EPISODE_STEPS - int(self.env.state[self.env.countdown_offset])

    def get_full_state(self) -> Dict[str, Any]:
        state = self.env.state

        workers = []
        for i in range(MAX_WORKERS):
            health = float(state[self.env.healthbar_offset + i])

            w_state = "Unknown"
            if state[self.env.WORKER_AVAIL_OFFSET + i] == 1:
                w_state = "Available"
            elif state[self.env.WORKER_FATIG_OFFSET + i] == 1:
                w_state = "Fatigued"
            elif state[self.env.WORKER_REST_OFFSET + i] == 1:
                w_state = "Resting"
            elif state[self.env.WORKER_WORK_OFFSET + i] == 1:
                w_state = "Working"

            assigned_task = None
            for t_id, w_id in self.env.assignments.items():
                if w_id == i:
                    assigned_task = t_id
                    break

            workers.append({
                "id": i,
                "health": health,
                "state": w_state,
                "assigned_task": assigned_task,
            })

        tasks = []
        for i in range(MAX_TASK_COUNT):
            progress = float(state[self.env.task_timer_offset + i])

            t_state = "Unknown"
            if state[self.env.TASK_AVAIL_OFFSET + i] == 1:
                t_state = "Available"
            elif state[self.env.TASK_WORK_OFFSET + i] == 1:
                t_state = "InProgress"
            elif state[self.env.TASK_COMP_OFFSET + i] == 1:
                t_state = "Completed"
            elif state[self.env.TASK_PAUS_OFFSET + i] == 1:
                t_state = "Paused"

            worker_assigned = self.env.assignments.get(i)
            if worker_assigned == -1:
                worker_assigned = None

            tasks.append({
                "id": i,
                "progress": progress,
                "state": t_state,
                "assigned_worker": worker_assigned,
            })

        return {
            "workers": workers,
            "tasks": tasks,
            "step_count": int(state[self.env.countdown_offset]),
            "total_steps": MAX_EPISODE_STEPS,
            "cumulative_reward": round(float(self.cumulative_reward), 4),
            "hitl_overrides": self.hitl_overrides,
            "active_simulation": (
                {
                    "id": self.active_simulation_id,
                    "name": self.active_simulation_name,
                }
                if self.active_simulation_id is not None
                else None
            ),
        }

    def compute_decisions(self) -> Dict[str, Any]:
        return self.benchmark.compare(self.env)

    def apply_action(self, action_int: int, source: str = "model") -> Dict[str, Any]:
        obs, reward, terminated, truncated, info = self.env.step(action_int)
        reward_val = float(reward)
        self.cumulative_reward += reward_val
        if source == "custom":
            self.hitl_overrides += 1

        decoded = _decode_action(action_int)
        steps_done = self._steps_done()

        # Persist step log + updated snapshot if this simulation is already saved
        if self.active_simulation_id is not None:
            database.append_step_log(
                sim_id=self.active_simulation_id,
                step=steps_done,
                action=action_int,
                label=decoded["label"],
                source=source,
                reward=reward_val,
            )
            database.update_simulation(
                sim_id=self.active_simulation_id,
                steps_done=steps_done,
                total_steps=MAX_EPISODE_STEPS,
                cumulative_reward=self.cumulative_reward,
                hitl_overrides=self.hitl_overrides,
                snapshot=self.env.serializeSnapshot(),
            )
        else:
            self.pending_logs.append({
                "step": steps_done,
                "action": action_int,
                "label": decoded["label"],
                "source": source,
                "reward": reward_val,
                "created_at": datetime.now(timezone.utc).isoformat(),
            })

        clean_info = {}
        for k, v in info.items():
            if hasattr(v, "tolist"):
                clean_info[k] = v.tolist()
            else:
                clean_info[k] = v

        return {
            "state": self.get_full_state(),
            "reward": reward_val,
            "label": decoded["label"],
            "source": source,
            "terminated": bool(terminated),
            "info": clean_info,
        }

    def get_valid_actions(self) -> List[Dict[str, Any]]:
        masks = self.env.action_masks()
        valid = []
        for a in range(len(masks)):
            if masks[a]:
                decoded = _decode_action(a)
                valid.append({
                    "action": a,
                    "worker_id": decoded["worker_id"],
                    "task_id": decoded["task_id"],
                    "action_type": decoded["action_type"],
                    "label": decoded["label"],
                })
        return valid

    def save_simulation(self, name: str, save_as_new: bool = False) -> Dict[str, Any]:
        """Save the current factory simulation state and step history to SQLite."""
        clean_name = name.strip()
        snapshot = self.env.serializeSnapshot()
        steps_done = self._steps_done()

        if self.active_simulation_id is not None and not save_as_new:
            updated = database.update_simulation(
                sim_id=self.active_simulation_id,
                name=clean_name,
                steps_done=steps_done,
                total_steps=MAX_EPISODE_STEPS,
                cumulative_reward=self.cumulative_reward,
                hitl_overrides=self.hitl_overrides,
                snapshot=snapshot,
            )
            if updated is not None:
                self.active_simulation_name = updated["name"]
                return updated

        # If cloning an already-saved simulation via "Save As New", copy its existing logs too
        logs_to_insert = list(self.pending_logs)
        if self.active_simulation_id is not None and save_as_new:
            existing_logs = list(reversed(database.get_step_logs(self.active_simulation_id, limit=5000)))
            logs_to_insert = existing_logs + logs_to_insert

        created = database.create_simulation(
            name=clean_name,
            steps_done=steps_done,
            total_steps=MAX_EPISODE_STEPS,
            cumulative_reward=self.cumulative_reward,
            hitl_overrides=self.hitl_overrides,
            snapshot=snapshot,
            step_logs=logs_to_insert,
        )
        self.active_simulation_id = created["id"]
        self.active_simulation_name = created["name"]
        self.pending_logs = []
        return created

    def load_simulation(self, sim_id: int) -> Optional[Dict[str, Any]]:
        """Load a saved simulation from SQLite into the live environment."""
        record = database.get_simulation(sim_id)
        if record is None:
            return None

        self.env.deserializeSnapshot(record["snapshot"])
        self.active_simulation_id = record["id"]
        self.active_simulation_name = record["name"]
        self.cumulative_reward = float(record["cumulative_reward"])
        self.hitl_overrides = int(record["hitl_overrides"])
        self.pending_logs = []

        return {
            "simulation": {
                "id": record["id"],
                "name": record["name"],
                "steps_done": record["steps_done"],
                "total_steps": record["total_steps"],
                "cumulative_reward": record["cumulative_reward"],
                "hitl_overrides": record["hitl_overrides"],
                "created_at": record["created_at"],
                "updated_at": record["updated_at"],
            },
            "state": self.get_full_state(),
        }

    def clear_active_if_deleted(self, sim_id: int) -> None:
        if self.active_simulation_id == sim_id:
            self.active_simulation_id = None
            self.active_simulation_name = None

    def reset(self) -> Dict[str, Any]:
        self.max_work_cap = np.random.randint(80, 150, MAX_WORKERS).tolist()
        self.task_comp = np.random.randint(30, 100, MAX_TASK_COUNT).tolist()
        self.max_rest_tim = np.random.randint(20, 60, MAX_WORKERS).tolist()

        self.env.reset(self.max_work_cap, self.task_comp, self.max_rest_tim)
        self.active_simulation_id = None
        self.active_simulation_name = None
        self.cumulative_reward = 0.0
        self.hitl_overrides = 0
        self.pending_logs = []

        return self.get_full_state()
