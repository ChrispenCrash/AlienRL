import numpy as np
import torch
from gymnasium import spaces
from torch import nn

try:
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
except ImportError:
    class BaseFeaturesExtractor(nn.Module):
        """Fallback base class when stable_baselines3 is not installed."""

        def __init__(self, observation_space: spaces.Space, features_dim: int) -> None:
            super().__init__()
            self._observation_space = observation_space
            self._features_dim = features_dim


class AlienRL(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim):
        super().__init__(observation_space, features_dim)

        self.cnn = nn.Sequential(
            nn.Conv2d(12, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, 128),
            nn.ReLU(),
        )

        self.fcn1 = nn.Sequential(
            nn.Linear(18, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
        )

        self.fc2 = nn.Sequential(
            nn.Linear(128 * 2, 512),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
            nn.Tanh(),
        )

    def forward(self, obs):
        framestack = obs["framestack"]
        telemetry = obs["telemetry"]

        image_embedding = self.cnn(framestack)
        telemetry_embedding = self.fcn1(telemetry)

        if len(telemetry_embedding.shape) == 1:
            telemetry_embedding = telemetry_embedding.unsqueeze(0)

        concatenated = torch.cat((image_embedding, telemetry_embedding), dim=1)

        return self.fc2(concatenated)


if __name__ == "__main__":

    def count_params(model):
        return print(f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    observation_space = spaces.Dict(
        {
            "framestack": spaces.Box(low=0, high=1, shape=(4, 3, 84, 84), dtype=np.float32),
            "telemetry": spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32),
        }
    )

    model = AlienRL(observation_space, 2)
    count_params(model)

    test_framestack = torch.randn(1, 4, 3, 84, 84)
    test_framestack = test_framestack.view(1, -1, 84, 84)
    print(test_framestack.shape)

    test_telemetry = torch.randn(1, 18)
    print(test_telemetry.shape)

    obs = {"framestack": test_framestack, "telemetry": test_telemetry}

    print(model.cnn(test_framestack).shape)
    print(model.fcn1(test_telemetry).shape)

    model.eval()
    print(model(obs))

    model.train()
    print(model(obs))
