import os
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.distributions import MaskableCategoricalDistribution

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', '..', 'models', 'V2_TRAINED_MODEL_10_20'
)

'''
    Model Policy which is a trained policy based on MaskablePPO, this policy has been trained 
    on the data for over 1 million steps, if this policy is better than all : 
    ->Concludes heuristics do not cover edge cases clearly, hence RL is a suitable solution
    towards solving the problem
    ->If it performs well on various kinds of scnearios other than trained, concludes that the
    model is dynamic in nature
    

'''


class ModelPolicy():
    def __init__(self):
        self.model_loaded = False
        if os.path.exists(MODEL_PATH + '.zip') or os.path.exists(MODEL_PATH):
            self.model = MaskablePPO.load(
                MODEL_PATH,
                custom_objects={
                    "learning_rate": 0.0,
                    "lr_schedule": lambda _: 0.0,
                    "clip_range": lambda _: 0.0,
                },
            )
            print("Loaded V2_TRAINED_MODEL for testing.")
            self.model_loaded = True
        else:
            print(f"FAILED TO LOAD MODEL AT {MODEL_PATH}")

    def takeAction(self, obs, action_masks):
        """Returns the best action (deterministic)."""
        if not self.model_loaded:
            return 0
        action, _ = self.model.predict(
            obs,
            action_masks=action_masks,
        )
        return action

    def takeActionWithProbabilities(self, obs, action_masks, top_k=3):
        """
        Returns the chosen action along with the full probability distribution
        and the top-k alternative actions with their confidence scores.

        Returns:
            dict: {
                'action': int,                 # The chosen action index
                'worker_id': int,              # Decoded worker ID
                'task_id': int,                # Decoded task/action ID
                'confidence': float,           # Probability of chosen action
                'top_k_actions': list[dict],   # Top-k alternatives with decoded info
                'all_probabilities': np.ndarray # Full masked probability distribution
            }
        """
        if not self.model_loaded:
            return {
                'action': 0, 'worker_id': 0, 'task_id': 0,
                'confidence': 0.0, 'top_k_actions': [], 'all_probabilities': np.array([])
            }

        # Get the observation as a tensor
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)

        # Get the latent features from the policy network
        policy = self.model.policy
        features = policy.extract_features(obs_tensor, policy.pi_features_extractor)
        latent_pi = policy.mlp_extractor.forward_actor(features)

        # Get the raw logits from the action network
        logits = policy.action_net(latent_pi)

        # Apply the action mask: set invalid actions to -inf
        mask_tensor = torch.as_tensor(action_masks, dtype=torch.bool)
        masked_logits = logits.clone()
        masked_logits[0, ~mask_tensor] = float('-inf')

        # Convert to probabilities via softmax
        probabilities = torch.softmax(masked_logits, dim=-1).detach().cpu().numpy().flatten()

        # Get the deterministic (greedy) action
        chosen_action = int(np.argmax(probabilities))

        # Get the top-k actions
        top_k_indices = np.argsort(probabilities)[::-1][:top_k]
        top_k_actions = []
        for idx in top_k_indices:
            action_int = int(idx)
            top_k_actions.append({
                'action': action_int,
                'worker_id': action_int // 22,
                'task_id': action_int % 22,
                'probability': float(probabilities[idx]),
            })

        return {
            'action': chosen_action,
            'worker_id': chosen_action // 22,
            'task_id': chosen_action % 22,
            'confidence': float(probabilities[chosen_action]),
            'top_k_actions': top_k_actions,
            'all_probabilities': probabilities,
        }