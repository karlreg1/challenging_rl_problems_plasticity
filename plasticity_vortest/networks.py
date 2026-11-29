"""Q-Network definitions with activation inspection and selective layer resets."""

from typing import List, Sequence, Tuple
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """MLP Q-Network with ReLU activations and modular reset/inspection helpers."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, n_actions)
        self.relu = nn.ReLU()

        self.reset_layers(["fc1", "fc2", "head"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Standard forward pass returning Q-values."""
        q_values, _ = self.forward_with_activations(x)
        return q_values

    def forward_with_activations(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Forward pass that also returns post-ReLU hidden activations."""
        h1 = self.relu(self.fc1(x))
        h2 = self.relu(self.fc2(h1))
        q_values = self.head(h2)
        return q_values, [h1, h2]

    def reset_layers(self, layer_names: Sequence[str] = ("fc2", "head")) -> None:
        """Re-initialize selected layers using Kaiming/Xavier initialization.

        Keeping this modular makes it easy to plug in Shrink & Perturb or ReDo later.
        """
        layer_map = {
            "fc1": self.fc1,
            "fc2": self.fc2,
            "head": self.head,
        }
        for name in layer_names:
            if name not in layer_map:
                raise ValueError(f"Unknown layer '{name}'. Valid: {list(layer_map)}")
            layer = layer_map[name]
            if name == "head":
                nn.init.xavier_uniform_(layer.weight)
            else:
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
