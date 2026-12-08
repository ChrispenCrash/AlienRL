import math

import torch
from torch import nn
from torch.distributions import Independent, Normal

from PPO.networks import (
    ActorNetwork,
    CriticNetwork,
    SimpleActorNetwork,
    SimpleCriticNetwork,
)

_CPU_DEVICE = torch.device("cpu")


class ActorCritic(nn.Module):
    def __init__(
        self,
        state_dim=None,
        action_dim: int = 2,
        action_sd_init: float = 0.6,
        device: torch.device = _CPU_DEVICE,
        *,
        use_vision: bool = False,
        telemetry_dim: int = 18,
        min_action_sd: float = 0.05,
        max_action_sd: float = 1.0,
    ):
        super().__init__()

        self.device = torch.device(device)
        self.state_dim = state_dim
        self.action_dim = int(action_dim)
        self.use_vision = use_vision
        self.telemetry_dim = telemetry_dim

        self.min_action_sd = float(min_action_sd)
        self.max_action_sd = float(max_action_sd)
        self.min_log_std = math.log(self.min_action_sd)
        self.max_log_std = math.log(self.max_action_sd)

        self.log_std = nn.Parameter(
            torch.full((self.action_dim,), math.log(action_sd_init), dtype=torch.float32)
        )

        if use_vision:
            self.actor = ActorNetwork(telemetry_dim=telemetry_dim, action_dim=self.action_dim)
            self.critic = CriticNetwork(telemetry_dim=telemetry_dim, action_dim=self.action_dim)
        else:
            self.actor = SimpleActorNetwork(telemetry_dim=telemetry_dim, action_dim=self.action_dim)
            self.critic = SimpleCriticNetwork(telemetry_dim=telemetry_dim, action_dim=self.action_dim)

    def _get_std(self) -> torch.Tensor:
        return torch.exp(torch.clamp(self.log_std, self.min_log_std, self.max_log_std))

    def set_action_sd(self, new_action_sd: float) -> None:
        clamped = max(self.min_action_sd, min(self.max_action_sd, float(new_action_sd)))
        self.log_std.data.fill_(math.log(clamped))

    def forward(self):
        raise NotImplementedError

    def act(
        self,
        state: dict[str, torch.Tensor] | torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean = self.actor(state)
        std = self._get_std().expand_as(action_mean)
        dist = Independent(Normal(action_mean, std), 1)

        action = action_mean if deterministic else dist.sample()
        action_logprob = dist.log_prob(action)
        state_val = self.critic(state)

        return action.detach(), action_logprob.detach(), state_val.detach()

    def evaluate(
        self,
        state: dict[str, torch.Tensor] | torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        action_mean = self.actor(state)
        std = self._get_std().expand_as(action_mean)
        dist = Independent(Normal(action_mean, std), 1)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_values = self.critic(state)

        return action_logprobs, state_values, dist_entropy
