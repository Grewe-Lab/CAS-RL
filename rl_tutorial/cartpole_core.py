"""CartPole with adjustable physics, and a small DQN agent.

The environment is Gymnasium's CartPole-v1. Its physical constants are plain
attributes, so they can be changed between (or even during) episodes.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, asdict

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

MAX_STEPS = 500  # an episode is a success if the pole stays up this long


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
@dataclass
class Physics:
    pole_length: float = 1.0   # full pole length in metres (Gymnasium stores half of it)
    pole_mass: float = 0.1     # kg
    cart_mass: float = 1.0     # kg
    track_length: float = 4.8  # metres; the episode ends if the cart leaves the track
    gravity: float = 9.8       # m/s^2

    def as_dict(self):
        return asdict(self)


def make_env(physics: Physics | None = None, seed: int | None = None):
    env = gym.make("CartPole-v1", max_episode_steps=MAX_STEPS)
    apply_physics(env, physics or Physics())
    if seed is not None:
        env.reset(seed=seed)
    return env


def apply_physics(env, p: Physics):
    u = env.unwrapped
    u.length = p.pole_length / 2.0
    u.masspole = p.pole_mass
    u.masscart = p.cart_mass
    u.gravity = p.gravity
    u.x_threshold = p.track_length / 2.0
    # derived quantities that Gymnasium only computes in __init__
    u.total_mass = u.masspole + u.masscart
    u.polemass_length = u.masspole * u.length


# --------------------------------------------------------------------------
# Agent
# --------------------------------------------------------------------------
def build_q_network(state_dim: int = 4, n_actions: int = 2, hidden: int = 64) -> nn.Module:
    """State in, one Q-value per action out."""
    return nn.Sequential(
        nn.Linear(state_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, n_actions),
    )


def epsilon_greedy(q_values, epsilon: float) -> int:
    """With probability epsilon explore (random action), otherwise exploit (best action)."""
    if random.random() < epsilon:
        return random.randrange(len(q_values))
    return int(np.argmax(q_values))


def dqn_loss(batch, q_net, target_net, gamma: float):
    """Mean squared error between prediction Q(s,a) and target r + gamma * max_a' Q_target(s',a')."""
    states, actions, rewards, next_states, dones = batch
    prediction = q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        best_next = target_net(next_states).max(dim=1).values
        target = rewards + gamma * best_next * (1 - dones)
    return nn.functional.mse_loss(prediction, target)


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 20_000
    warmup: int = 500            # random steps before learning starts
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_decay_steps: int = 8_000
    target_sync: int = 500       # copy weights to the target network every N steps (if tau is 0)
    tau: float = 0.0             # if > 0: soft update, target <- tau*online + (1-tau)*target every step
    hidden: int = 64
    grad_clip: float = 10.0
    train_freq: int = 1          # learn every N environment steps ...
    gradient_steps: int = 1      # ... taking this many gradient steps each time


class DQNAgent:
    def __init__(self, config: DQNConfig | None = None, seed: int | None = None,
                 loss_fn=dqn_loss, policy_fn=epsilon_greedy):
        self.cfg = config or DQNConfig()
        if seed is not None:
            torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
        self.q_net = build_q_network(hidden=self.cfg.hidden)
        self.target_net = build_q_network(hidden=self.cfg.hidden)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.cfg.lr)
        self.buffer = deque(maxlen=self.cfg.buffer_size)
        self.loss_fn = loss_fn
        self.policy_fn = policy_fn
        self.steps = 0
        self.episodes = 0

    @property
    def epsilon(self) -> float:
        c = self.cfg
        frac = min(1.0, self.steps / c.eps_decay_steps)
        return c.eps_start + frac * (c.eps_end - c.eps_start)

    def q_values(self, state) -> np.ndarray:
        with torch.no_grad():
            return self.q_net(torch.as_tensor(state, dtype=torch.float32)).numpy()

    def act(self, state, explore: bool = True):
        q = self.q_values(state)
        a = self.policy_fn(q, self.epsilon) if explore else int(np.argmax(q))
        return a, q

    def remember(self, s, a, r, s2, done):
        self.buffer.append((s, a, r, s2, float(done)))

    def learn(self):
        if len(self.buffer) < max(self.cfg.warmup, self.cfg.batch_size):
            return None
        sample = random.sample(self.buffer, self.cfg.batch_size)
        s, a, r, s2, d = zip(*sample)
        batch = (torch.as_tensor(np.array(s), dtype=torch.float32),
                 torch.as_tensor(a, dtype=torch.int64),
                 torch.as_tensor(r, dtype=torch.float32),
                 torch.as_tensor(np.array(s2), dtype=torch.float32),
                 torch.as_tensor(d, dtype=torch.float32))
        loss = self.loss_fn(batch, self.q_net, self.target_net, self.cfg.gamma)
        self.optimizer.zero_grad()
        loss.backward()
        if self.cfg.grad_clip:
            nn.utils.clip_grad_norm_(self.q_net.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        return float(loss.detach())

    def sync_target(self):
        c = self.cfg
        if c.tau > 0:
            with torch.no_grad():
                for t, o in zip(self.target_net.parameters(), self.q_net.parameters()):
                    t.mul_(1 - c.tau).add_(c.tau * o)
        elif self.steps % c.target_sync == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def state_dict(self):
        return {"q_net": self.q_net.state_dict(), "cfg": asdict(self.cfg),
                "steps": self.steps, "episodes": self.episodes}

    def load_state_dict(self, d):
        self.q_net.load_state_dict(d["q_net"])
        self.target_net.load_state_dict(d["q_net"])
        self.steps = d.get("steps", 0)
        self.episodes = d.get("episodes", 0)


def run_episode(env, agent: DQNAgent, train: bool = True, record: bool = True, seed=None):
    """Play one episode. Returns (total_reward, frames, outcome).

    frames: list of [x, theta, q_left, q_right, action] for animation.
    outcome: 'fell', 'left track' or 'success'.
    """
    state, _ = env.reset(seed=seed)
    frames, total = [], 0.0
    while True:
        action, q = agent.act(state, explore=train)
        if record:
            frames.append([float(state[0]), float(state[2]), float(q[0]), float(q[1]), int(action)])
        next_state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        if train:
            agent.remember(state, action, reward, next_state, terminated)
            agent.steps += 1
            if agent.steps % agent.cfg.train_freq == 0:
                for _ in range(agent.cfg.gradient_steps):
                    agent.learn()
            agent.sync_target()
        state = next_state
        if terminated or truncated:
            break
    if record:
        frames.append([float(state[0]), float(state[2]), frames[-1][2], frames[-1][3], -1])
    if train:
        agent.episodes += 1
    u = env.unwrapped
    if truncated and not terminated:
        outcome = "success"
    elif abs(state[0]) > u.x_threshold:
        outcome = "left track"
    else:
        outcome = "fell"
    return total, frames, outcome
