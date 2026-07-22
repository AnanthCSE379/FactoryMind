import numpy as np


class GreedyPolicy():
    def __init__(self):
        pass

    def makeGreedyChoice(self, action_masks, env):
        valid_actions = np.where(action_masks)[0]
        if len(valid_actions) == 0:
            return 0.0, 0
        max_reward = -np.inf
        tied_actions = []

        env.task_count_before = env.TASK_COUNT
        tasks_done, task_active, fatigue_reward = env.forwardTime()
        snapshot = env.saveSnapshot()

        for action in valid_actions:
            _, reward, _, _, _ = env.takeAction(action, tasks_done, task_active, fatigue_reward)
            env.restoreSnapshot(snapshot)
            if reward > max_reward:
                max_reward = reward
                tied_actions = [action]
            elif reward == max_reward:
                tied_actions.append(action)

        best_action = np.random.choice(tied_actions)
        _, best_reward, terminated, truncated, info = env.takeAction(best_action, tasks_done, task_active, fatigue_reward)
        return best_reward, best_action