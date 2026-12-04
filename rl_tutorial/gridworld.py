"""Gridworld environments, dynamic programming and tabular Q-learning.

Cells are numbered row by row: cell = row * size + col, with row 0 at the top.
Actions: 0 = N, 1 = E, 2 = S, 3 = W.

Grid 1 is the running example of the lecture notes (4x4, start bottom left, goal top right,
-1 per step). Grids 2-4 are the randomly generated 5x5 grids from last year's tutorial
(walls, a pit, a goal; same seeds, so the same layouts).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

ACTIONS = ["N", "E", "S", "W"]
DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
WALL, EMPTY, GOAL, PIT = 1, 0, 2, -1


@dataclass
class GridWorld:
    name: str
    size: int
    walls: set = field(default_factory=set)
    goals: set = field(default_factory=set)
    pits: set = field(default_factory=set)
    start: int = 0
    step_reward: float = -1.0
    goal_reward: float = -1.0       # reward for the step that enters the goal
    pit_reward: float = -10.0
    default_gamma: float = 1.0
    noise: float = 0.0              # probability that the robot slips into another direction
    goal_rewards: dict = field(default_factory=dict)   # per-goal rewards, overriding goal_reward
    max_episode_steps: int = 200

    # ---------------------------------------------------------------- basics
    @property
    def n_states(self):
        return self.size * self.size

    def rc(self, s):
        return divmod(s, self.size)

    def cell(self, r, c):
        return r * self.size + c

    def is_terminal(self, s):
        return s in self.goals or s in self.pits

    def is_wall(self, s):
        return s in self.walls

    @property
    def states(self):
        """All cells the robot can stand on (not walls)."""
        return [s for s in range(self.n_states) if s not in self.walls]

    @property
    def nonterminal(self):
        return [s for s in self.states if not self.is_terminal(s)]

    def reward_for_entering(self, s2):
        if s2 in self.goal_rewards:
            return self.goal_rewards[s2]
        if s2 in self.goals:
            return self.goal_reward
        if s2 in self.pits:
            return self.pit_reward
        return self.step_reward

    def next_cell(self, s, a):
        r, c = self.rc(s)
        dr, dc = DELTAS[a]
        r2, c2 = r + dr, c + dc
        if not (0 <= r2 < self.size and 0 <= c2 < self.size):
            return s
        s2 = self.cell(r2, c2)
        return s if s2 in self.walls else s2

    # ---------------------------------------------------------------- model
    def transitions(self, s, a, noise=None):
        """List of (probability, next_state, reward, done) for taking action a in state s."""
        noise = self.noise if noise is None else noise
        probs = {}
        for b in range(4):
            p = (1 - noise) if b == a else noise / 3
            if p == 0:
                continue
            s2 = self.next_cell(s, b)
            probs[s2] = probs.get(s2, 0.0) + p
        return [(p, s2, self.reward_for_entering(s2), self.is_terminal(s2)) for s2, p in probs.items()]

    # ---------------------------------------------------------------- simulation
    def step(self, s, a, rng=np.random):
        """Sample one step. Returns (next_state, reward, done, slipped)."""
        taken, slipped = a, False
        if self.noise > 0 and rng.random() < self.noise:
            taken, slipped = int(rng.choice([b for b in range(4) if b != a])), True
        s2 = self.next_cell(s, taken)
        return s2, self.reward_for_entering(s2), self.is_terminal(s2), slipped

    def describe_rewards(self):
        if self.goal_reward == self.step_reward and not self.pits:
            return "every step: −1 (also the step into the goal)"
        parts = [f"every step: {self.step_reward:+g}", f"entering the goal: {self.goal_reward:+g}"]
        if self.pits:
            parts.append(f"falling in the pit: {self.pit_reward:+g}")
        return ", ".join(parts).replace("-", "−")


# --------------------------------------------------------------------------
# The four grids
# --------------------------------------------------------------------------
def _lecture_grid():
    return GridWorld(name="Grid 1 (lecture notes)", size=4, goals={3}, start=12,
                     step_reward=-1, goal_reward=-1, default_gamma=1.0)


def _last_year_layout(seed, size=5):
    """Last year's generator, reproduced exactly (same seeds give the same grids)."""
    saved = np.random.get_state()
    np.random.seed(seed)
    rng = np.random.RandomState(seed)
    grid = np.zeros((size, size), dtype=int)

    def reachable(start):
        seen, q = {start}, deque([start])
        while q:
            r, c = q.popleft()
            for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                nr, nc = r + dr, c + dc
                if (0 <= nr < size and 0 <= nc < size and grid[nr, nc] not in [1, 2, -1]
                        and (nr, nc) not in seen):
                    seen.add((nr, nc)); q.append((nr, nc))
        return seen

    while True:
        grid.fill(0)
        for i in range(size):
            for j in range(size):
                if (i, j) != (0, 0) and rng.random() < 0.2:
                    grid[i, j] = 1
        non_wall = set((i, j) for i in range(size) for j in range(size) if grid[i, j] != 1)
        if len(reachable((0, 0))) != len(non_wall):
            continue
        non_wall.remove((0, 0))
        candidates = list(non_wall)
        if len(candidates) < 2:
            continue
        dist = sorted([(r + c, (r, c)) for r, c in candidates], reverse=True)
        goal = dist[0][1]
        grid[goal] = 2
        candidates.remove(goal)
        pits = []
        for _ in range(max(1, len(candidates) // 10)):
            if not candidates:
                break
            placed = False
            np.random.shuffle(candidates)
            for pit in candidates[:]:
                grid[pit] = -1
                nonterm = set((i, j) for i in range(size) for j in range(size) if grid[i, j] not in [1, 2, -1])
                if len(reachable((0, 0))) == len(nonterm):
                    placed = True; candidates.remove(pit); pits.append(pit); break
                grid[pit] = 0
            if not placed:
                break
        if pits:
            break
    np.random.set_state(saved)
    return grid


def _last_year_grid(number, seed):
    g = _last_year_layout(seed)
    size = g.shape[0]
    cells = lambda v: {r * size + c for r in range(size) for c in range(size) if g[r, c] == v}
    return GridWorld(name=f"Grid {number} (walls and a pit)", size=size, walls=cells(WALL),
                     goals=cells(GOAL), pits=cells(PIT), start=0, step_reward=-1,
                     goal_reward=10, pit_reward=-10, default_gamma=0.95)


GRID_NAMES = {1: "Grid 1: lecture notes", 2: "Grid 2: walls + pit", 3: "Grid 3: walls + pit",
              4: "Grid 4: walls + pit"}
_SEEDS = {2: 0, 3: 1, 4: 21}


def make_grid(number: int = 1, noise: float = 0.0) -> GridWorld:
    g = _lecture_grid() if number == 1 else _last_year_grid(number, _SEEDS[number])
    g.noise = noise
    return g


# --------------------------------------------------------------------------
# Policies and dynamic programming
# --------------------------------------------------------------------------
def random_policy(env):
    """pi[s, a]: probability of action a in state s."""
    return np.full((env.n_states, 4), 0.25)


def deterministic_policy(env, actions):
    pi = np.zeros((env.n_states, 4))
    for s in range(env.n_states):
        pi[s, actions[s] if actions[s] is not None else 0] = 1.0
    return pi


def q_from_v(env, V, gamma):
    """q(s,a) = sum over next states of p * (r + gamma * v(s'))."""
    Q = np.zeros((env.n_states, 4))
    for s in env.nonterminal:
        for a in range(4):
            Q[s, a] = sum(p * (r + (0 if done else gamma * V[s2])) for p, s2, r, done in env.transitions(s, a))
    return Q


def evaluation_sweep(env, pi, V, gamma):
    """One synchronous sweep of policy evaluation (Bellman expectation equation as an update)."""
    Q = q_from_v(env, V, gamma)
    V2 = np.zeros(env.n_states)
    for s in env.nonterminal:
        V2[s] = pi[s] @ Q[s]
    return V2


def optimality_sweep(env, V, gamma):
    """One synchronous sweep of value iteration (Bellman optimality equation as an update)."""
    Q = q_from_v(env, V, gamma)
    V2 = np.zeros(env.n_states)
    for s in env.nonterminal:
        V2[s] = Q[s].max()
    return V2


def evaluate_policy(env, pi, gamma):
    """Exact v_pi by solving the linear Bellman expectation equations."""
    idx = {s: i for i, s in enumerate(env.nonterminal)}
    n = len(idx)
    A, b = np.eye(n), np.zeros(n)
    for s, i in idx.items():
        for a in range(4):
            if pi[s, a] == 0:
                continue
            for p, s2, r, done in env.transitions(s, a):
                b[i] += pi[s, a] * p * r
                if not done and s2 in idx:
                    A[i, idx[s2]] -= gamma * pi[s, a] * p
    V = np.zeros(env.n_states)
    try:
        sol = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None   # the policy never reaches a terminal state (only possible with gamma = 1)
    for s, i in idx.items():
        V[s] = sol[i]
    return V


def value_iteration(env, gamma, theta=1e-10, max_sweeps=10_000):
    V = np.zeros(env.n_states)
    for _ in range(max_sweeps):
        V2 = optimality_sweep(env, V, gamma)
        if np.max(np.abs(V2 - V)) < theta:
            return V2
        V = V2
    return V


def greedy_actions(Q, env, tol=1e-6):
    """For each state, the list of actions with the highest q-value (ties kept)."""
    out = []
    for s in range(env.n_states):
        if s not in env.nonterminal:
            out.append([])
            continue
        m = Q[s].max()
        out.append([a for a in range(4) if Q[s, a] >= m - tol])
    return out


def greedy_policy(Q, env):
    pi = np.zeros((env.n_states, 4))
    for s, acts in enumerate(greedy_actions(Q, env)):
        if acts:
            pi[s, acts] = 1.0 / len(acts)
    return pi


# --------------------------------------------------------------------------
# Tabular Q-learning
# --------------------------------------------------------------------------
def default_epsilon_greedy(q_values, epsilon, rng=np.random):
    if rng.random() < epsilon:
        return int(rng.randint(len(q_values)))
    best = np.flatnonzero(q_values == q_values.max())
    return int(rng.choice(best))


def default_q_update(Q, s, a, r, s_next, done, alpha, gamma):
    target = r if done else r + gamma * Q[s_next].max()
    Q[s, a] = Q[s, a] + alpha * (target - Q[s, a])
    return target


class QLearner:
    """Runs Q-learning one step at a time, so every update can be shown."""

    def __init__(self, env, alpha=0.1, gamma=None, epsilon=0.1, policy_fn=None, update_fn=None, seed=0):
        self.env = env
        self.alpha, self.epsilon = alpha, epsilon
        self.gamma = env.default_gamma if gamma is None else gamma
        self.policy_fn = policy_fn or default_epsilon_greedy
        self.update_fn = update_fn or default_q_update
        self.rng = np.random.RandomState(seed)
        self.Q = np.zeros((env.n_states, 4))
        self.state = env.start
        self.episode_return = 0.0
        self.episode_steps = 0
        self.returns = []          # one entry per finished episode
        self.max_episode_steps = getattr(env, "max_episode_steps", 200)

    def reset_episode(self):
        self.state, self.episode_return, self.episode_steps = self.env.start, 0.0, 0

    def step(self):
        """One interaction + one update. Returns a dict describing what happened."""
        s = self.state
        try:
            a = int(self.policy_fn(self.Q[s], self.epsilon, self.rng))
        except TypeError:
            a = int(self.policy_fn(self.Q[s], self.epsilon))
        explored = a not in np.flatnonzero(self.Q[s] == self.Q[s].max())
        s2, r, done, slipped = self.env.step(s, a, self.rng)
        old = float(self.Q[s, a])
        target = self.update_fn(self.Q, s, a, r, s2, done, self.alpha, self.gamma)
        self.episode_return += r
        self.episode_steps += 1
        info = dict(s=s, a=a, r=r, s2=s2, done=done, slipped=slipped, explored=explored,
                    old=old, new=float(self.Q[s, a]), target=float(target),
                    max_next=0.0 if done else float(self.Q[s2].max()))
        if done or self.episode_steps >= self.max_episode_steps:
            self.returns.append(self.episode_return)
            info["episode_over"] = True
            info["episode_return"] = self.episode_return
            self.reset_episode()
        else:
            self.state = s2
            info["episode_over"] = False
        return info

    def run_episodes(self, n):
        target = len(self.returns) + n
        while len(self.returns) < target:
            self.step()
