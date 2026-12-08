import math

import torch
from torch import nn


def _init_orthogonal(module: nn.Module, output_layer: nn.Linear, output_gain: float) -> None:
    """Initialize Conv2d/Linear weights orthogonally for PPO."""
    hidden_gain = math.sqrt(2.0)
    for m in module.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            gain = output_gain if m is output_layer else hidden_gain
            nn.init.orthogonal_(m.weight, gain=gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class ActorNetwork(nn.Module):
    def __init__(self, telemetry_dim: int = 18, action_dim: int = 2):
        super().__init__()
        self.telemetry_dim = telemetry_dim
        self.action_dim = action_dim

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=12, out_channels=32, kernel_size=(8, 8), stride=4),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(4, 4), stride=2),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3), stride=2),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(1024, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
        )

        self.fc1 = nn.Sequential(
            nn.Linear(telemetry_dim, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 128),
            nn.LeakyReLU(),
        )

        self.fc_out = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 64),
            nn.LeakyReLU(),
            nn.Linear(64, action_dim),
        )

        self.tanh = nn.Tanh()
        self.initialize_weights()

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        framestack = obs["framestack"]
        telemetry = obs["telemetry"]

        if framestack.dim() == 4:
            framestack = framestack.unsqueeze(0)
        if telemetry.dim() == 1:
            telemetry = telemetry.unsqueeze(0)

        batch_size, stack_size, channels, height, width = framestack.size()
        cnn_in = framestack.reshape(batch_size, channels * stack_size, height, width)

        cnn_out = self.cnn(cnn_in)
        fc1_out = self.fc1(telemetry)
        combined = torch.cat((cnn_out, fc1_out), dim=1)
        return self.tanh(self.fc_out(combined))

    def initialize_weights(self) -> None:
        _init_orthogonal(self, self.fc_out[-1], output_gain=0.01)


class CriticNetwork(nn.Module):
    def __init__(self, telemetry_dim: int = 18, action_dim: int = 2):
        super().__init__()
        self.telemetry_dim = telemetry_dim
        self.action_dim = action_dim

        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=12, out_channels=32, kernel_size=(8, 8), stride=4),
            nn.GroupNorm(8, 32),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(4, 4), stride=2),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(3, 3), stride=2),
            nn.GroupNorm(8, 64),
            nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(1024, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
        )

        self.fc1 = nn.Sequential(
            nn.Linear(telemetry_dim, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 128),
            nn.LeakyReLU(),
        )

        self.fc_out = nn.Sequential(
            nn.Linear(256, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 64),
            nn.LeakyReLU(),
            nn.Linear(64, 1),
        )

        self.initialize_weights()

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        framestack = obs["framestack"]
        telemetry = obs["telemetry"]

        if framestack.dim() == 4:
            framestack = framestack.unsqueeze(0)
        if telemetry.dim() == 1:
            telemetry = telemetry.unsqueeze(0)

        batch_size, stack_size, channels, height, width = framestack.size()
        cnn_in = framestack.reshape(batch_size, channels * stack_size, height, width)

        cnn_out = self.cnn(cnn_in)
        fc1_out = self.fc1(telemetry)
        combined = torch.cat((cnn_out, fc1_out), dim=1)
        return self.fc_out(combined)

    def initialize_weights(self) -> None:
        _init_orthogonal(self, self.fc_out[-1], output_gain=1.0)


class SimpleActorNetwork(nn.Module):
    def __init__(self, telemetry_dim: int = 18, action_dim: int = 2):
        super().__init__()
        self.telemetry_dim = telemetry_dim
        self.action_dim = action_dim

        self.network = nn.Sequential(
            nn.Linear(telemetry_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Tanh(),
        )

        self.initialize_weights()

    def forward(self, state: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        telemetry = state["telemetry"] if isinstance(state, dict) else state
        return self.network(telemetry)

    def initialize_weights(self) -> None:
        _init_orthogonal(self, self.network[-2], output_gain=0.01)


class SimpleCriticNetwork(nn.Module):
    def __init__(self, telemetry_dim: int = 18, action_dim: int = 2):
        super().__init__()
        self.telemetry_dim = telemetry_dim
        self.action_dim = action_dim

        self.network = nn.Sequential(
            nn.Linear(telemetry_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.initialize_weights()

    def forward(self, state: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        telemetry = state["telemetry"] if isinstance(state, dict) else state
        return self.network(telemetry)

    def initialize_weights(self) -> None:
        _init_orthogonal(self, self.network[-1], output_gain=1.0)
