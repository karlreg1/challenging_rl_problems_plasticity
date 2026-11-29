"""Modular DQN Agent with configurable replay_ratio, periodic resets, and dormant neuron logging."""

from dataclasses import dataclass, field
from typing import Optional, Sequence
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from networks import QNetwork
from replay_buffer import ReplayBuffer


@dataclass
class DQNConfig:
    """Configuration for the DQN agent and plasticity interventions."""

    obs_dim: int
    n_actions: int
    hidden_dim: int = 128
    lr: float = 1e-3
    gamma: float = 0.99
    batch_size: int = 64
    buffer_capacity: int = 50_000
    learning_starts: int = 500
    replay_ratio: int = 1  # Gradient updates per environment step
    target_update_every: int = 200  # Hard target sync interval (in env steps)
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 10_000
    reset_every: Optional[int] = None  # Re-init selected layers every K env steps
    reset_layers: Sequence[str] = field(default_factory=lambda: ("fc2", "head"))
    dormant_threshold: float = 1e-6
    seed: int = 42


class DQNAgent:
    """Simple DQN agent designed for plasticity experiments (resets, Shrink & Perturb, ReDo)."""

    def __init__(self, config: DQNConfig, device: Optional[torch.device] = None) -> None:
        self.cfg = config
        self.device = device or torch.device("cpu")
        self.rng = np.random.default_rng(config.seed)

        self.q_net = QNetwork(config.obs_dim, config.n_actions, config.hidden_dim).to(self.device)
        self.target_net = QNetwork(config.obs_dim, config.n_actions, config.hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=config.lr)
        self.loss_fn = nn.SmoothL1Loss()
        self.buffer = ReplayBuffer(config.buffer_capacity, config.obs_dim, seed=config.seed)

        self.env_steps = 0
        self.grad_steps = 0

    def epsilon(self) -> float:
        """Linearly decayed exploration rate."""
        frac = min(1.0, self.env_steps / max(1, self.cfg.eps_decay_steps))
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    def select_action(self, state: np.ndarray, eval_mode: bool = False) -> int:
        """Select an action using epsilon-greedy policy."""
        if not eval_mode and self.rng.random() < self.epsilon():
            return int(self.rng.integers(0, self.cfg.n_actions))

        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.q_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def step(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> Optional[float]:
        """Record transition, perform `replay_ratio` gradient updates, and handle periodic resets."""
        self.buffer.add(state, action, reward, next_state, done)
        self.env_steps += 1

        # Periodic weight reset (replay buffer is intentionally preserved)
        if (
            self.cfg.reset_every is not None
            and self.cfg.reset_every > 0
            and self.env_steps % self.cfg.reset_every == 0
        ):
            self.q_net.reset_layers(self.cfg.reset_layers)
            self.target_net.load_state_dict(self.q_net.state_dict())
            # Reset optimizer moments so stale Adam state doesn't fight fresh weights
            self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)

        if len(self.buffer) < max(self.cfg.learning_starts, self.cfg.batch_size):
            return None

        losses = []
        for _ in range(self.cfg.replay_ratio):
            losses.append(self._update_step())

        if self.env_steps % self.cfg.target_update_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(np.mean(losses))

    def _update_step(self) -> float:
        """Perform one DQN gradient update on a sampled batch."""
        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.cfg.batch_size, self.device
        )

        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(dim=1).values
            targets = rewards + self.cfg.gamma * (1.0 - dones) * next_q

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.grad_steps += 1
        return float(loss.item())

    @torch.no_grad()
    def compute_dormant_fraction(self, batch_size: int = 256) -> float:
        """Compute fraction of ReLU neurons with mean activation <= dormant_threshold over a batch."""
        if len(self.buffer) < batch_size:
            return 0.0

        states, _, _, _, _ = self.buffer.sample(batch_size, self.device)
        _, activations = self.q_net.forward_with_activations(states)

        total_neurons = 0
        dormant_neurons = 0
        for act in activations:
            # act shape: (batch_size, hidden_dim)
            mean_act = act.abs().mean(dim=0)
            total_neurons += mean_act.numel()
            dormant_neurons += int((mean_act <= self.cfg.dormant_threshold).sum().item())

        return dormant_neurons / max(1, total_neurons)
