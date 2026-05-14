# agent/dqn_agent.py
#
# Standard DQN with a target network.
# Simple enough to explain fully in an interview.
#
# The target network idea comes from Mnih et al. (2015) "Human-level
# control through deep RL" (Nature) — the original DQN paper.
# Without a target network, the Bellman target keeps shifting every
# step because the same network is used for both prediction and target,
# making training unstable (chasing a moving target).

import random
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from utils.config import NUM_ACTIONS


class QNetwork(nn.Module):
    """
    3-layer neural network: state vitals → Q-values per action.

    Architecture kept simple intentionally.
    64 neurons per layer is sufficient for a 6-feature input
    and 5-action output. Larger networks would overfit on this
    small synthetic dataset.
    """
    def __init__(self, state_size: int, action_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """
    Stores past (state, action, reward, next_state, done) transitions.

    Random sampling breaks temporal correlation between consecutive steps.
    Without this, the neural network sees highly correlated inputs
    (step 1 and step 2 of the same episode look almost identical),
    which destabilizes training — shown empirically in Mnih et al. (2015).

    Capacity = 10,000: large enough to hold diverse experiences across
    many episodes, small enough to train quickly on CPU.
    """
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    DQN Agent with target network and epsilon-greedy exploration.

    Two key design choices explained:

    1. Target network (Mnih et al. 2015):
       Uses a slowly-updated copy of the network to compute Bellman
       targets. This prevents the "moving target" problem where every
       weight update changes both the prediction and the target,
       causing oscillation and divergence.

    2. Epsilon-greedy exploration:
       Starts fully random (epsilon=1.0) and decays to 5% random.
       Necessary because early in training the Q-values are meaningless
       (random network weights). Exploiting random Q-values would lock
       the agent into suboptimal actions before it has learned anything.
    """

    def __init__(self, state_size: int):
        self.state_size  = state_size
        self.action_size = NUM_ACTIONS
        self.device      = torch.device("cpu")

        # Exploration: starts fully random, decays to 5% over training
        # epsilon_min = 0.05: keep 5% exploration throughout so the agent
        # never completely stops discovering new states (clinical env is
        # stochastic — the optimal action is not always deterministic)
        self.epsilon       = 1.0
        self.epsilon_min   = 0.05
        self.epsilon_decay = 0.995

        # Discount factor = 0.95
        # Means a reward 20 steps away is worth 0.95^20 ≈ 0.36 of immediate reward.
        # Appropriate for a 50-step episode: future rewards matter but
        # immediate stabilization is more valuable than distant recovery.
        self.gamma = 0.95

        # Learning rate = 1e-3 (Adam default, works well for small networks)
        self.lr = 1e-3

        # Online network: trained every step via backprop
        # Target network: frozen copy, updated every 200 steps
        self.online_net = QNetwork(state_size, self.action_size)
        self.target_net = QNetwork(state_size, self.action_size)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=self.lr)
        self.memory    = ReplayBuffer(capacity=10000)

        self._step_count = 0
        # Update target every 200 gradient steps.
        # Too frequent = target moves too fast (instability).
        # Too infrequent = target lags too far behind (slow learning).
        # 200 is a common default from the DQN literature.
        self.target_update_freq = 200

    def act(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        if np.random.rand() < self.epsilon:
            return random.randrange(self.action_size)
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.online_net(state_t)
        return int(q_vals.argmax().item())

    def get_q_values(self, state: np.ndarray) -> list:
        """Return raw Q-values for all actions — used by the frontend to render Q-bars."""
        state_t = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_vals = self.online_net(state_t)
        return q_vals.squeeze(0).tolist()

    def remember(self, state, action, reward, next_state, done):
        """Store one transition in the replay buffer."""
        self.memory.push(state, action, reward, next_state, done)

    def replay(self, batch_size: int):
        """
        Sample a random batch and update the network.

        Uses the Bellman equation:
          target Q = reward + γ × max Q_target(next_state) × (1 - done)

        The (1 - done) term zeros out future Q when the episode ended,
        so terminal transitions only carry the immediate reward signal.

        Loss = MSE(predicted Q, target Q)
        Minimizing this loss moves predicted Q-values toward the
        correct Bellman targets over thousands of updates.
        """
        if len(self.memory) < batch_size:
            return None

        states, actions, rewards, next_states, dones = \
            self.memory.sample(batch_size)

        # Convert to tensors (all 32 samples at once — batched for speed)
        states      = torch.FloatTensor(states)
        actions     = torch.LongTensor(actions)
        rewards     = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones       = torch.FloatTensor(dones)

        # Predicted Q-value for the action that was actually taken
        # online_net(states) shape: (32, 5)
        # .gather picks one Q-value per row (the one for the taken action)
        # Result shape: (32,)
        current_q = self.online_net(states)\
                        .gather(1, actions.unsqueeze(1))\
                        .squeeze(1)

        # Target Q-value using Bellman equation
        # target_net is used here (not online_net) for stability
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(dim=1)[0]
            target_q   = rewards + self.gamma * max_next_q * (1 - dones)

        # MSE loss between prediction and target
        loss = F.mse_loss(current_q, target_q)

        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping: prevents a single bad batch from causing
        # an enormous weight update that corrupts all learned knowledge
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=5.0)
        self.optimizer.step()

        self._step_count += 1

        # Hard copy online → target every 200 gradient steps
        if self._step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        torch.save({
            "online":  self.online_net.state_dict(),
            "epsilon": self.epsilon,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online"])
        self.target_net.load_state_dict(ckpt["online"])
        self.epsilon = ckpt["epsilon"]


if __name__ == "__main__":
    agent = DQNAgent(state_size=6)
    dummy = np.array([40, 120, 80, 200, 95, 1], dtype=np.float32)
    print("Action chosen :", agent.act(dummy))
    print("Total params  :",
          sum(p.numel() for p in agent.online_net.parameters()))