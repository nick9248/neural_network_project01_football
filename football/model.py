"""The player's networks: an actor (decides) and a critic (judges).

Both are small multi-layer perceptrons (MLPs): 12 inputs -> 32 -> 32 -> output.
They are kept small on purpose so the dashboard can draw every neuron.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


def mlp(n_in, n_hidden, n_out, out_gain):
    """Linear -> tanh -> Linear -> tanh -> Linear."""
    net = nn.Sequential(
        nn.Linear(n_in, n_hidden), nn.Tanh(),
        nn.Linear(n_hidden, n_hidden), nn.Tanh(),
        nn.Linear(n_hidden, n_out),
    )
    for layer in net:
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
    # Last layer: small weights for the actor so the first actions are gentle,
    # gain 1 for the critic.
    nn.init.orthogonal_(net[-1].weight, gain=out_gain)
    return net


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=12, act_dim=4, hidden=32, init_log_std=-0.5):
        super().__init__()
        self.actor = mlp(obs_dim, hidden, act_dim, out_gain=0.01)
        self.critic = mlp(obs_dim, hidden, 1, out_gain=1.0)
        # How random the actions are. One learnable number per action. Starts at
        # exp(-0.5) = 0.61 and training can shrink it as the player gets sure.
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def distribution(self, obs):
        """The actor does not output an action; it outputs the MEAN of a bell curve.
        The action is then drawn from that curve (this is what allows exploration)."""
        return Normal(self.actor(obs), self.log_std.exp())

    def value(self, obs):
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """Used while playing: returns action, its log-probability, and the critic's value."""
        dist = self.distribution(obs)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), self.value(obs)

    def evaluate(self, obs, action):
        """Used while learning: how likely would the CURRENT weights make this old action?"""
        dist = self.distribution(obs)
        return dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.value(obs)

    @torch.no_grad()
    def activations(self, obs):
        """Every neuron's output for ONE observation (for the dashboard).
        Returns {"actor": [input, hidden1, hidden2, output], "critic": [...]} as lists."""
        out = {}
        for name, net in (("actor", self.actor), ("critic", self.critic)):
            x = obs
            layers = [x.tolist()]
            for layer in net:
                x = layer(x)
                if isinstance(layer, (nn.Tanh,)) or layer is net[-1]:
                    layers.append(x.tolist())
            out[name] = layers
        return out
