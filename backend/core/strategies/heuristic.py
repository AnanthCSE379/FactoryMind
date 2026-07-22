import numpy as np
import random as rnd

from backend.core.environment.model_env import ModelEnv, MAX_TASK_COUNT, MAX_WORKERS


class HeuristicPolicy():
    def __init__(self):
        pass

    def takeAction(self, state, action_masks, env: ModelEnv):
        valid_actions = set(np.where(action_masks)[0])

        best_action = -1
        best_priority = 5

        for i in range(MAX_WORKERS):
            rest_action = i * (MAX_TASK_COUNT + 2) + MAX_TASK_COUNT

            # Priority 1: Fatigued workers must rest (Highest Priority)
            if state[i + env.WORKER_FATIG_OFFSET] == 1:
                if rest_action in valid_actions:
                    return rest_action

            # Priority 2: Working/Available workers with health < 8% should rest
            if best_priority > 2 and state[i + env.healthbar_offset] < 0.25:
                if state[i + env.WORKER_WORK_OFFSET] == 1 or state[i + env.WORKER_AVAIL_OFFSET] == 1:
                    if rest_action in valid_actions:
                        best_action = rest_action
                        best_priority = 2

            # Priority 3: Free (available) workers assign tasks
            if best_priority > 3 and state[i + env.WORKER_AVAIL_OFFSET] == 1 and state[i + env.healthbar_offset] >= 0.25:
                for task in range(MAX_TASK_COUNT):
                    assign_action = i * (MAX_TASK_COUNT + 2) + task
                    if assign_action in valid_actions:
                        best_action = assign_action
                        best_priority = 3
                        break

            # Priority 4: Wake resting workers at >= 75% health to assign a task
            # At 75% residual_fatigue=0.25: capacity loss=7.5%, recovery timer +6.25% — both sub-10%
            if best_priority > 4 and state[i + env.WORKER_REST_OFFSET] == 1 and state[i + env.healthbar_offset] >= 0.70:
                for task in range(MAX_TASK_COUNT):
                    assign_action = i * (MAX_TASK_COUNT + 2) + task
                    if assign_action in valid_actions:
                        best_action = assign_action
                        best_priority = 4
                        break

        if best_action != -1:
            return best_action

        # Priority 5: Use a NOPE action
        for action in valid_actions:
            if action % (MAX_TASK_COUNT + 2) == MAX_TASK_COUNT + 1:
                return action

        if len(valid_actions) > 0:
            return next(iter(valid_actions))
        return MAX_TASK_COUNT + 1

    def findFatigued(self, state, env: ModelEnv):
        most_fatigue = 1.1
        most_fatigued_worker_ind = -1
        for i in range(env.WORKER_COUNT):
            if state[env.WORKER_AVAIL_OFFSET + i] == 1 or state[env.WORKER_REST_OFFSET + i] == 1:
                pass
            if state[env.WORKER_FATIG_OFFSET + i] == 1 or (state[env.WORKER_WORK_OFFSET + i] == 1 and most_fatigue > state[env.healthbar_offset + i]):
                most_fatigue = state[env.healthbar_offset + i]
                most_fatigued_worker_ind = i
            elif most_fatigue == state[env.healthbar_offset + i]:
                pass
        return most_fatigue <= 0.1, most_fatigued_worker_ind