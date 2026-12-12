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
