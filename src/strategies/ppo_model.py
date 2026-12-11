"""PPO agent for the BTC position environment."""

from __future__ import annotations

import numpy as np
from stable_baselines3 import PPO


class PPOModel(PPO):
    """PPO whose deterministic action comes straight from the policy mean.

    For a single observation the deterministic action is the actor MLP applied to
    that observation and clipped to the action box, so it is evaluated here with
    numpy instead of through a torch forward pass.
    """

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        policy = self.policy
        if not (deterministic and state is None and not policy.squash_output and np.ndim(observation) == 1):
            return super().predict(observation, state, episode_start, deterministic)

        x = np.asarray(observation, dtype=np.float32)
        for module in policy.mlp_extractor.policy_net:
            name = type(module).__name__
            if name == "Linear":
                weight = module.weight.detach().numpy()
                bias = module.bias.detach().numpy()
                x = x @ weight.T + bias
            elif name == "Tanh":
                x = np.tanh(x)
            else:
                raise ValueError(f"unsupported layer in policy MLP: {name}")

        out_weight = policy.action_net.weight.detach().numpy()
        out_bias = policy.action_net.bias.detach().numpy()
        action = x @ out_weight.T + out_bias
        action = np.clip(action.reshape(-1), policy.action_space.low, policy.action_space.high)
        return action, state
