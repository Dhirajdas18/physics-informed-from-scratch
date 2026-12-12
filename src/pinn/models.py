"""The network: input t, output x(t), tanh between layers."""

import torch


def mlp(width: int = 32, depth: int = 3) -> torch.nn.Sequential:
    layers: list[torch.nn.Module] = []
    fan_in = 1
    for _ in range(depth):
        layers += [torch.nn.Linear(fan_in, width), torch.nn.Tanh()]
        fan_in = width
    layers.append(torch.nn.Linear(fan_in, 1))
    return torch.nn.Sequential(*layers)


class FourierMLP(torch.nn.Module):
    """Gaussian Fourier features (Tancik et al. 2020, Eq. 5) in front of the same tanh network.

    gamma(t) = [cos(2 pi B t), sin(2 pi B t)], B: m fixed draws from N(0, sigma^2), not trained.
    """

    def __init__(self, width: int = 32, depth: int = 3, m: int = 256, sigma: float = 10.0):
        super().__init__()
        self.register_buffer("B", torch.randn(m) * sigma)
        layers: list[torch.nn.Module] = []
        fan_in = 2 * m
        for _ in range(depth):
            layers += [torch.nn.Linear(fan_in, width), torch.nn.Tanh()]
            fan_in = width
        layers.append(torch.nn.Linear(fan_in, 1))
        self.net = torch.nn.Sequential(*layers)

    def features(self, t: torch.Tensor) -> torch.Tensor:
        z = 2 * torch.pi * t * self.B
        return torch.cat([torch.cos(z), torch.sin(z)], dim=1)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(self.features(t))
