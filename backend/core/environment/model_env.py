from gymnasium import Env
from gymnasium import spaces
import numpy as np
import math

MAX_EPISODE_STEPS = 4000
MAX_WORKERS = 10
MAX_TASK_COUNT = 20

class ModelEnv(Env):
    def __init__(self, max_work_cap, task_comp, max_rest_tim):
        self.WORKER_COUNT = MAX_WORKERS
        self.TASK_COUNT = MAX_TASK_COUNT
        self.INVALID_ACTION_PENALTY = 0.1
        self.NOPE_PENALTY = 0.05
        self.obs_size = 6 * MAX_TASK_COUNT + 5 * MAX_WORKERS + 1
        self.TASK_AVAIL_OFFSET = 0
        self.TASK_WORK_OFFSET = MAX_TASK_COUNT
        self.TASK_COMP_OFFSET = 2 * MAX_TASK_COUNT
        self.TASK_PAUS_OFFSET = 3 * MAX_TASK_COUNT
        self.WORKER_AVAIL_OFFSET = 4 * MAX_TASK_COUNT
        self.WORKER_FATIG_OFFSET = 4 * MAX_TASK_COUNT + MAX_WORKERS
        self.WORKER_REST_OFFSET = 4 * MAX_TASK_COUNT + 2 * MAX_WORKERS
        self.WORKER_WORK_OFFSET = 4 * MAX_TASK_COUNT + 3 * MAX_WORKERS
        self.task_timer_offset = 4 * MAX_TASK_COUNT + 4 * MAX_WORKERS
        self.healthbar_offset = 5 * MAX_TASK_COUNT + 4 * MAX_WORKERS
        self.countdown_offset = 5 * MAX_TASK_COUNT + 5 * MAX_WORKERS
        self.task_switch_penalty_offset = 5 * MAX_TASK_COUNT + 5 * MAX_WORKERS + 1
        self.worker_offsets = (self.WORKER_AVAIL_OFFSET, self.WORKER_FATIG_OFFSET, self.WORKER_REST_OFFSET, self.WORKER_WORK_OFFSET)
        self.task_offsets = (self.TASK_AVAIL_OFFSET, self.TASK_WORK_OFFSET, self.TASK_COMP_OFFSET, self.TASK_PAUS_OFFSET)

        self.max_working_capacities = np.zeros(MAX_WORKERS, dtype=np.float32)
        self.task_completion_times = np.zeros(MAX_TASK_COUNT, dtype=np.int32)
        self.worker_recovery_timers = np.zeros(MAX_WORKERS, dtype=np.float32)

        self.state = np.zeros(self.obs_size, dtype=np.float32)
        self.state[self.countdown_offset] = MAX_EPISODE_STEPS
        self.state[self.TASK_AVAIL_OFFSET : self.TASK_AVAIL_OFFSET + MAX_TASK_COUNT] = 1.0
        self.state[self.WORKER_AVAIL_OFFSET : self.WORKER_AVAIL_OFFSET + MAX_WORKERS] = 1.0

        self.MAX_EPISODE_STEPS = MAX_EPISODE_STEPS
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.obs_size,))
        self.action_space = spaces.Discrete(MAX_WORKERS * (MAX_TASK_COUNT + 2))

        self.assignments = {}
        for i in range(MAX_TASK_COUNT):
            self.assignments[i] = -1
            self.task_completion_times[i] = task_comp[i]

        self.task_switch_count = np.zeros(MAX_WORKERS, dtype=np.float32)
        self.state_duration = np.zeros(MAX_WORKERS, dtype=np.int32)
        self.min_health_this_work_period = np.ones(MAX_WORKERS, dtype=np.float32)
        self.switch_penalty_cap = 7
        self.task_switch_penalty_timers = np.full(MAX_TASK_COUNT, 10, dtype=np.int32)

        for i in range(MAX_WORKERS):
            self.max_working_capacities[i] = max_work_cap[i]
            self.worker_recovery_timers[i] = max_rest_tim[i]
            self.state[self.healthbar_offset + i] = 1.0

        self.preference_weights = np.array([0.5, 0.5])
        self.task_count_before = MAX_TASK_COUNT

    def saveSnapshot(self) -> dict:
        return {
            'state':                       self.state.copy(),
            'assignments':                 dict(self.assignments),
            'task_switch_count':           self.task_switch_count.copy(),
            'state_duration':              self.state_duration.copy(),
            'min_health_this_work_period': self.min_health_this_work_period.copy(),
            'task_switch_penalty_timers':  self.task_switch_penalty_timers.copy(),
            'max_working_capacities':      self.max_working_capacities.copy(),
            'task_completion_times':       self.task_completion_times.copy(),
            'worker_recovery_timers':      self.worker_recovery_timers.copy(),
            'preference_weights':          self.preference_weights.copy(),
        }

    def restoreSnapshot(self, snapshot: dict):
        self.state                       = snapshot['state'].copy()
        self.assignments                 = dict(snapshot['assignments'])
        self.task_switch_count           = snapshot['task_switch_count'].copy()
        self.state_duration              = snapshot['state_duration'].copy()
        self.min_health_this_work_period = snapshot['min_health_this_work_period'].copy()
        self.task_switch_penalty_timers  = snapshot['task_switch_penalty_timers'].copy()
        self.max_working_capacities      = snapshot['max_working_capacities'].copy()
        if 'task_completion_times' in snapshot:
            self.task_completion_times   = snapshot['task_completion_times'].copy()
        self.worker_recovery_timers      = snapshot['worker_recovery_timers'].copy()
        self.preference_weights          = snapshot['preference_weights'].copy()

    def serializeSnapshot(self) -> dict:
        """Convert the current environment snapshot into a JSON-serializable dict."""
        snap = self.saveSnapshot()
        return {
            'state':                       snap['state'].tolist(),
            'assignments':                 {str(k): int(v) for k, v in snap['assignments'].items()},
            'task_switch_count':           snap['task_switch_count'].tolist(),
            'state_duration':              snap['state_duration'].tolist(),
            'min_health_this_work_period': snap['min_health_this_work_period'].tolist(),
            'task_switch_penalty_timers':  snap['task_switch_penalty_timers'].tolist(),
            'max_working_capacities':      snap['max_working_capacities'].tolist(),
            'task_completion_times':       snap['task_completion_times'].tolist(),
            'worker_recovery_timers':      snap['worker_recovery_timers'].tolist(),
            'preference_weights':          snap['preference_weights'].tolist(),
        }

    def deserializeSnapshot(self, data: dict):
        """Restore the environment state from a JSON-deserialized snapshot dict."""
        snapshot = {
            'state':                       np.array(data['state'], dtype=np.float32),
            'assignments':                 {int(k): int(v) for k, v in data['assignments'].items()},
            'task_switch_count':           np.array(data['task_switch_count'], dtype=np.float32),
            'state_duration':              np.array(data['state_duration'], dtype=np.int32),
            'min_health_this_work_period': np.array(data['min_health_this_work_period'], dtype=np.float32),
            'task_switch_penalty_timers':  np.array(data['task_switch_penalty_timers'], dtype=np.int32),
            'max_working_capacities':      np.array(data['max_working_capacities'], dtype=np.float32),
            'task_completion_times':       np.array(data['task_completion_times'], dtype=np.int32),
            'worker_recovery_timers':      np.array(data['worker_recovery_timers'], dtype=np.float32),
            'preference_weights':          np.array(data['preference_weights'], dtype=np.float64),
        }
        self.restoreSnapshot(snapshot)

    def _get_obs(self):
        obs = self.state.copy().astype(np.float32)
        obs[self.countdown_offset] /= self.MAX_EPISODE_STEPS
        obs[self.task_switch_penalty_offset:self.task_switch_penalty_offset + MAX_TASK_COUNT] = (
            self.task_switch_penalty_timers / 10.0
        )
        return obs

    def action_masks(self) -> np.ndarray:
        W = MAX_WORKERS
        T = MAX_TASK_COUNT

        indices = np.arange(self.action_space.n)
        workers = indices // (T + 2)
        tasks = indices % (T + 2)
        is_rest = (tasks == T)
        safe_tasks = np.clip(tasks, 0, T - 1)

        worker_states = (
            0 * self.state[self.WORKER_AVAIL_OFFSET + workers] +
            1 * self.state[self.WORKER_FATIG_OFFSET + workers] +
            2 * self.state[self.WORKER_REST_OFFSET + workers] +
            3 * self.state[self.WORKER_WORK_OFFSET + workers]
        )
        task_states_raw = (
            0 * self.state[self.TASK_AVAIL_OFFSET + safe_tasks] +
            1 * self.state[self.TASK_WORK_OFFSET + safe_tasks] +
            2 * self.state[self.TASK_COMP_OFFSET + safe_tasks] +
            3 * self.state[self.TASK_PAUS_OFFSET + safe_tasks]
        )
        task_states = np.where(is_rest, 0, task_states_raw)

        assignments_arr = np.array(
            [self.assignments.get(t, -1) for t in range(T)], dtype=int
        )
        task_unassigned = np.where(is_rest, True, assignments_arr[safe_tasks] == -1)

        worker_to_task = np.full(W, -1, dtype=int)
        valid_assigned = np.where(assignments_arr != -1)[0]
        if len(valid_assigned) > 0:
            worker_to_task[assignments_arr[valid_assigned]] = valid_assigned
        already_on_target = (worker_to_task[workers] == tasks)

        task_open = ~np.isin(task_states, [1, 2])
        is_nope = (tasks == T + 1)
        dangerous_health = (self.state[self.healthbar_offset + workers] < 0.05)

        case_A = (worker_states == 3) & ~is_rest & ~is_nope
        valid_A = case_A & ~already_on_target & task_open & ~dangerous_health

        full_health = (self.state[self.healthbar_offset + workers] >= 1.0)
        redundant_rest = (worker_states == 0) & full_health & is_rest

        case_B = np.isin(worker_states, [0, 1, 3]) & is_rest
        valid_B = case_B & ~redundant_rest

        can_wake_up = (worker_states == 2) & (self.state[self.healthbar_offset + workers] >= 0.30)
        case_C = ((worker_states == 0) | can_wake_up) & ~is_rest & ~is_nope
        valid_C = case_C & task_unassigned & task_open

        worker_can_nope = (worker_states == 2) | (worker_states == 3)
        valid_nope = is_nope & worker_can_nope

        return valid_A | valid_B | valid_C | valid_nope

    def calculate_rest_reward(self, current_health, health_fraction_filled):
        h = max(1e-5, current_health)
        mu = -1.662
        sigma = 0.8
        pdf = (1.0 / (h * sigma * 2.5066)) * math.exp(-((math.log(h) - mu) ** 2) / (2 * sigma ** 2))
        scale_factor = 0.88
        return pdf * scale_factor * health_fraction_filled

    def calculate_fatigue_penalty(self, current_health, worker_state):
        if current_health >= 0.30 or self.WORKER_COUNT == 0:
            return 0.0
        h = max(0.0, current_health)
        base = (2.0 / self.WORKER_COUNT) * math.exp(-13.863 * h)
        if worker_state == 2:
            return base * 0.1
        elif worker_state == 3:
            return base * 2.0
        elif worker_state == 1:
            return base * 3.0
        return base

    def calculate_scalar_reward(self, reward_vector, weights=None):
        if weights is None:
            weights = self.preference_weights
        return np.dot(reward_vector, weights)

    def update_heuristic_weights(self):
        danger_count = sum(1 for w in range(self.WORKER_COUNT) if self.state[self.healthbar_offset + w] < 0.30)
        normalized_danger = danger_count / self.WORKER_COUNT if self.WORKER_COUNT > 0 else 0
        raw_health_weight = normalized_danger ** (1.0 / 3.0)
        health_weight = np.clip(raw_health_weight, 0.1, 0.9)
        task_weight = 1.0 - health_weight
        self.preference_weights = np.array([health_weight, task_weight])

    def forwardTime(self):
        tasks_done = 0
        task_active = 0
        fatigue_reward = 0.0
        for i in range(MAX_TASK_COUNT):
            if self.state[self.TASK_WORK_OFFSET + i] == 1:
                assigned_worker = self.assignments.get(i)
                if assigned_worker is not None and assigned_worker >= 0 and self.state[self.WORKER_WORK_OFFSET + assigned_worker] == 1:
                    if self.task_switch_penalty_timers[i] > 0:
                        self.task_switch_penalty_timers[i] -= 1
                    else:
                        self.state[self.task_timer_offset + i] += 1 / self.task_completion_times[i]
                        task_active += 1
                        if self.state[self.task_timer_offset + i] >= 1.0:
                            self.state[self.TASK_WORK_OFFSET + i] = 0
                            self.state[self.TASK_AVAIL_OFFSET + i] = 1
                            self.state[self.WORKER_WORK_OFFSET + assigned_worker] = 0
                            if self.state[self.healthbar_offset + assigned_worker] <= 0.0:
                                self.state[self.WORKER_FATIG_OFFSET + assigned_worker] = 1
                            else:
                                self.state[self.WORKER_AVAIL_OFFSET + assigned_worker] = 1
                            self.state[self.task_timer_offset + i] = 0
                            self.assignments[i] = -1
                            self.task_switch_count[assigned_worker] -= 1
                            self.task_switch_count[assigned_worker] = max(self.task_switch_count[assigned_worker], 0)
                            tasks_done += 1
        for i in range(MAX_WORKERS):
            if self.state[self.WORKER_WORK_OFFSET + i] == 1:
                health = self.state[self.healthbar_offset + i] - 1 / self.max_working_capacities[i]
                health = max(0.0, health)
                self.state[self.healthbar_offset + i] = health
                self.min_health_this_work_period[i] = min(self.min_health_this_work_period[i], health)
                self.state_duration[i] += 1
                if self.state_duration[i] > 0:
                    self.task_switch_count[i] = max(0.0, float(self.task_switch_count[i]) - (1.0 / 30.0))
                fatigue_reward -= self.calculate_fatigue_penalty(health, 3)
                if health <= 0.0:
                    self.state[self.WORKER_WORK_OFFSET + i] = 0
                    self.state[self.WORKER_FATIG_OFFSET + i] = 1
                    self.state_duration[i] = 0
                    for t in range(MAX_TASK_COUNT):
                        if self.assignments.get(t) == i and self.state[self.TASK_WORK_OFFSET + t] == 1:
                            self.state[self.TASK_WORK_OFFSET + t] = 0
                            self.state[self.TASK_PAUS_OFFSET + t] = 1
                            self.assignments[t] = -1
            elif self.state[self.WORKER_FATIG_OFFSET + i] == 1:
                health = max(0.0, self.state[self.healthbar_offset + i])
                fatigue_reward -= self.calculate_fatigue_penalty(health, 1)
                self.state_duration[i] += 1
            elif self.state[self.WORKER_REST_OFFSET + i] == 1:
                health_fraction_filled = 1 / self.worker_recovery_timers[i]
                health_before = self.state[self.healthbar_offset + i]
                health = min(1.0, health_before + health_fraction_filled)
                fatigue_reward += self.calculate_rest_reward(health_before, health_fraction_filled)
                fatigue_reward -= self.calculate_fatigue_penalty(health_before, 2)
                self.state[self.healthbar_offset + i] = health
                self.state_duration[i] += 1
                if self.state_duration[i] > 0:
                    self.task_switch_count[i] = max(0.0, float(self.task_switch_count[i]) - (1.0 / 30.0))
                if health >= 1.0:
                    self.state[self.WORKER_REST_OFFSET + i] = 0
                    self.state[self.WORKER_AVAIL_OFFSET + i] = 1
                    self.state_duration[i] = 0
        return tasks_done, task_active, fatigue_reward

    def step(self, action):
        self.task_count_before = self.TASK_COUNT
        tasks_done, task_active, fatigue_reward = self.forwardTime()
        return self.takeAction(action, tasks_done, task_active, fatigue_reward)

    def takeAction(self, action, tasks_done, task_active, fatigue_reward):
        reward_throughput = 0.0
        reward_fatigue = fatigue_reward
        reward_switch = 0.0
        reward_nope = 0.0
        reward_invalid = 0.0
        info = {}
        worker = (action // (MAX_TASK_COUNT + 2))
        task = action % (MAX_TASK_COUNT + 2)
        worker_state = int(
            0 * self.state[self.WORKER_AVAIL_OFFSET + worker] +
            1 * self.state[self.WORKER_FATIG_OFFSET + worker] +
            2 * self.state[self.WORKER_REST_OFFSET + worker] +
            3 * self.state[self.WORKER_WORK_OFFSET + worker]
        )
        task_state = int(
            0 * self.state[self.TASK_AVAIL_OFFSET + task] +
            1 * self.state[self.TASK_WORK_OFFSET + task] +
            2 * self.state[self.TASK_COMP_OFFSET + task] +
            3 * self.state[self.TASK_PAUS_OFFSET + task]
        ) if task < MAX_TASK_COUNT else 0
        action_type = 'assign'
        task_id = task if task < MAX_TASK_COUNT else -1

        if task == MAX_TASK_COUNT + 1:
            invalid = worker_state not in [2, 3]
        elif worker_state == 3 and task != MAX_TASK_COUNT:
            current_task = next(
                (t for t in range(MAX_TASK_COUNT) if self.assignments.get(t) == worker),
                None
            )
            invalid = (
                current_task == task or
                task_state in [1, 2] or
                self.state[self.healthbar_offset + worker] < 0.05
            )
        elif worker_state == 2:
            invalid = (
                task == MAX_TASK_COUNT or
                self.assignments[task] != -1 or
                task_state in [1, 2] or
                self.state[self.healthbar_offset + worker] < 0.30
            )
        else:
            invalid = (
                (worker_state == 1 and task != MAX_TASK_COUNT) or
                (worker_state == 0 and task != MAX_TASK_COUNT and self.assignments[task] != -1) or
                (worker_state == 0 and task == MAX_TASK_COUNT and self.state[self.healthbar_offset + worker] >= 1.0) or
                (task != MAX_TASK_COUNT and task_state in [1, 2])
            )

        if invalid:
            action_type = 'invalid'
            reward_invalid = -self.INVALID_ACTION_PENALTY
            info['message'] = 'Invalid action: worker not valid, under recovery, or task in progress'
        else:
            if task == MAX_TASK_COUNT + 1:
                action_type = 'nope'
                reward_nope = -self.NOPE_PENALTY
            elif task == MAX_TASK_COUNT:
                action_type = 'rest'
                task_id = -1
                if worker_state == 1:
                    reward_switch += 2.0
                elif worker_state == 3:
                    if self.state[self.healthbar_offset + worker] > 0.3:
                        reward_switch = -(0.1 * (2 ** min(self.task_switch_count[worker], self.switch_penalty_cap)))
                        self.task_switch_count[worker] += 1
                self.state_duration[worker] = 0
                self.state[self.worker_offsets[worker_state] + worker] = 0
                self.state[self.WORKER_REST_OFFSET + worker] = 1
                for t in range(MAX_TASK_COUNT):
                    if self.assignments.get(t) == worker and self.state[self.TASK_WORK_OFFSET + t] == 1:
                        self.state[self.TASK_WORK_OFFSET + t] = 0
                        self.state[self.TASK_PAUS_OFFSET + t] = 1
                        self.assignments[t] = -1
            elif worker_state == 2:
                reward_switch = -(0.1 * (2 ** min(self.task_switch_count[worker], self.switch_penalty_cap)))
                self.task_switch_count[worker] += 1
                self.state_duration[worker] = 0
                self.min_health_this_work_period[worker] = 1.0
                rest_completion = self.state[self.healthbar_offset + worker]
                residual_fatigue = 1 - rest_completion
                self.max_working_capacities[worker] *= (1 - 0.3 * residual_fatigue)
                self.worker_recovery_timers[worker] *= (1 + 0.5 * residual_fatigue ** 1.5)
                self.assignments[task] = worker
                self.state[self.worker_offsets[worker_state] + worker] = 0
                self.state[self.WORKER_WORK_OFFSET + worker] = 1
                self.state[self.task_offsets[task_state] + task] = 0
                self.state[self.TASK_WORK_OFFSET + task] = 1
                self.task_switch_penalty_timers[task] = 10
            elif worker_state == 3:
                old_task = next(
                    (t for t in range(MAX_TASK_COUNT) if self.assignments.get(t) == worker),
                    None
                )
                if old_task is not None:
                    reward_switch = -(0.1 * (2 ** min(self.task_switch_count[worker], self.switch_penalty_cap)))
                    self.task_switch_count[worker] += 1
                    self.state_duration[worker] = 0
                    self.state[self.TASK_WORK_OFFSET + old_task] = 0
                    self.state[self.TASK_PAUS_OFFSET + old_task] = 1
                    self.assignments[old_task] = -1
                self.assignments[task] = worker
                self.state[self.task_offsets[task_state] + task] = 0
                self.state[self.TASK_WORK_OFFSET + task] = 1
                self.task_switch_penalty_timers[task] = 10
            else:
                self.state_duration[worker] = 0
                self.min_health_this_work_period[worker] = 1.0
                self.assignments[task] = worker
                self.state[self.worker_offsets[worker_state] + worker] = 0
                self.state[self.WORKER_WORK_OFFSET + worker] = 1
                self.state[self.task_offsets[task_state] + task] = 0
                self.state[self.TASK_WORK_OFFSET + task] = 1
                self.task_switch_penalty_timers[task] = 10

        if self.task_count_before > 0:
            reward_throughput = 0.5 * (task_active / self.task_count_before)

        reward_completion = tasks_done * 2.5
        reward_health = reward_fatigue
        reward_task = reward_throughput

        self.update_heuristic_weights()
        reward_vector = np.array([reward_health, reward_task])
        scalar_reward = self.calculate_scalar_reward(reward_vector)
        scalar_reward += (reward_completion + reward_switch + reward_nope + reward_invalid)

        info['reward_vector'] = reward_vector

        terminated = False
        truncated = False
        self.state[self.countdown_offset] -= 1
        if self.state[self.countdown_offset] == 0:
            terminated = True

        return self._get_obs(), scalar_reward, terminated, truncated, info

    def reset(self, max_health, task_comp, max_rest):
        self.state = np.zeros(self.obs_size, dtype=np.float32)
        self.state[self.countdown_offset] = MAX_EPISODE_STEPS
        self.state[self.TASK_AVAIL_OFFSET : self.TASK_AVAIL_OFFSET + MAX_TASK_COUNT] = 1.0
        self.state[self.WORKER_AVAIL_OFFSET : self.WORKER_AVAIL_OFFSET + MAX_WORKERS] = 1.0
        for i in range(MAX_WORKERS):
            self.max_working_capacities[i] = max_health[i]
            self.worker_recovery_timers[i] = max_rest[i]
            self.state[self.healthbar_offset + i] = 1.0
            self.task_switch_count[i] = 0
            self.state_duration[i] = 0
            self.min_health_this_work_period[i] = 1.0
        for i in range(MAX_TASK_COUNT):
            self.task_completion_times[i] = task_comp[i]
            self.assignments[i] = -1
            self.task_switch_penalty_timers[i] = 10
        self.update_heuristic_weights()
        return self._get_obs(), {}