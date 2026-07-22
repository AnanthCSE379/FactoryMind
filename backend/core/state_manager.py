import random
import numpy as np
from backend.core.environment.model_env import ModelEnv, MAX_WORKERS, MAX_TASK_COUNT, MAX_EPISODE_STEPS
from backend.core.strategies.model_strat import ModelPolicy
from backend.core.strategies.greedy import GreedyPolicy
from backend.core.strategies.heuristic import HeuristicPolicy
from backend.core.xai.benchmark import HeuristicBenchmark, _decode_action

# Hey! This is our StateManager. It's essentially the conductor of the orchestra.
# It holds the environment (the factory floor) and our three "brains" (model, greedy, heuristic).
class StateManager:
    def __init__(self):
        # Let's set up some initial random capacities for our workers and tasks.
        # We want to start the factory with varied capabilities to make things interesting.
        self.max_work_cap = np.random.randint(80, 150, MAX_WORKERS).tolist()
        self.task_comp = np.random.randint(30, 100, MAX_TASK_COUNT).tolist()
        self.max_rest_tim = np.random.randint(20, 60, MAX_WORKERS).tolist()

        # Spin up the environment using those values
        self.env = ModelEnv(self.max_work_cap, self.task_comp, self.max_rest_tim)
        
        # Load up our different strategies so they're ready to offer their opinions
        self.model_policy = ModelPolicy()
        self.greedy_policy = GreedyPolicy()
        self.heuristic_policy = HeuristicPolicy()
        
        # Create the benchmark tool which will let us compare the decisions side-by-side
        self.benchmark = HeuristicBenchmark(
            self.model_policy,
            self.greedy_policy,
            self.heuristic_policy
        )

    def get_full_state(self):
        # We're packing up everything we know about the factory right now to send to the UI.
        state = self.env.state
        
        # First, let's look at all our workers and figure out what they're up to.
        workers = []
        for i in range(MAX_WORKERS):
            health = float(state[self.env.healthbar_offset + i])
            
            # Determine exactly what this worker is doing
            w_state = "Unknown"
            if state[self.env.WORKER_AVAIL_OFFSET + i] == 1:
                w_state = "Available"
            elif state[self.env.WORKER_FATIG_OFFSET + i] == 1:
                w_state = "Fatigued"
            elif state[self.env.WORKER_REST_OFFSET + i] == 1:
                w_state = "Resting"
            elif state[self.env.WORKER_WORK_OFFSET + i] == 1:
                w_state = "Working"
                
            # If they're working, let's find out WHICH task they are working on
            assigned_task = None
            for t_id, w_id in self.env.assignments.items():
                if w_id == i:
                    assigned_task = t_id
                    break
                    
            workers.append({
                "id": i,
                "health": health,
                "state": w_state,
                "assigned_task": assigned_task
            })
            
        # Now, let's inspect all the tasks on the floor.
        tasks = []
        for i in range(MAX_TASK_COUNT):
            progress = float(state[self.env.task_timer_offset + i])
            
            # See where this task is in its lifecycle
            t_state = "Unknown"
            if state[self.env.TASK_AVAIL_OFFSET + i] == 1:
                t_state = "Available"
            elif state[self.env.TASK_WORK_OFFSET + i] == 1:
                t_state = "InProgress"
            elif state[self.env.TASK_COMP_OFFSET + i] == 1:
                t_state = "Completed"
            elif state[self.env.TASK_PAUS_OFFSET + i] == 1:
                t_state = "Paused"
                
            # Check who is assigned to this task (if anyone)
            worker_assigned = self.env.assignments.get(i)
            if worker_assigned == -1:
                worker_assigned = None
                
            tasks.append({
                "id": i,
                "progress": progress,
                "state": t_state,
                "assigned_worker": worker_assigned
            })
            
        # Bundle it all up into one neat dictionary.
        return {
            "workers": workers,
            "tasks": tasks,
            "step_count": int(state[self.env.countdown_offset]),
            "total_steps": MAX_EPISODE_STEPS
        }

    def compute_decisions(self):
        # This is where the magic happens for Explainable AI (XAI).
        # We ask our benchmark to run all 3 strategies and tell us what they think.
        # Notice we are NOT calling env.step here - we are just "thinking" about the move.
        return self.benchmark.compare(self.env)
        
    def apply_action(self, action_int):
        # Okay, the user has made their choice. Let's make it reality.
        # We advance the simulation by exactly one step with the chosen action.
        obs, reward, terminated, truncated, info = self.env.step(action_int)
        
        # We need to clean up the info dict because numpy arrays aren't JSON-friendly.
        # The reward_vector is a numpy array, so let's turn it into a regular list.
        clean_info = {}
        for k, v in info.items():
            if hasattr(v, 'tolist'):
                clean_info[k] = v.tolist()
            else:
                clean_info[k] = v

        # Return the new state so the UI can update immediately
        return {
            "state": self.get_full_state(),
            "reward": float(reward),
            "terminated": bool(terminated),
            "info": clean_info
        }
        
    def get_valid_actions(self):
        # We need to know what moves are legal right now so we don't accidentally
        # let the user or the AI do something impossible.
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
                    "label": decoded["label"]
                })
                
        return valid

    def reset(self):
        # Time for a fresh start! We randomly roll new capabilities
        # to ensure the user gets a unique scenario every time they reset.
        self.max_work_cap = np.random.randint(80, 150, MAX_WORKERS).tolist()
        self.task_comp = np.random.randint(30, 100, MAX_TASK_COUNT).tolist()
        self.max_rest_tim = np.random.randint(20, 60, MAX_WORKERS).tolist()
        
        # Completely reset the environment
        self.env.reset(self.max_work_cap, self.task_comp, self.max_rest_tim)
        
        # Return the shiny new state
        return self.get_full_state()
