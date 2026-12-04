"""Extra gridworlds for the navigation and Q-learning stations.

* large_arena(): an open 25x25 arena to watch how different policies move.
* two_treasures(): a small reward near the start and a big one in the far corner (exploration).
* maze(): an 11x11 maze with a small reward in a side room and a big exit elsewhere (exploration).
* CoinLoop: coins that respawn on the other side when collected (reward hacking).
"""
from __future__ import annotations

import numpy as np

from .gridworld import GridWorld


# --------------------------------------------------------------------------
def large_arena(size: int = 25) -> GridWorld:
    c = size // 2
    return GridWorld(name="Large arena", size=size, goals={size - 1}, start=c * size + c,
                     step_reward=-1, goal_reward=-1, default_gamma=1.0, max_episode_steps=400)


def two_treasures() -> GridWorld:
    """7x7 arena. Start bottom middle; a small treasure (+2) on the left edge, five steps away;
    a big treasure (+30) in the top right corner, nine steps away. Every step costs -1."""
    n = 7
    cell = lambda r, c: r * n + c
    small, big = cell(4, 0), cell(0, 6)
    return GridWorld(name="Two treasures", size=n, goals={small, big}, start=cell(6, 3),
                     step_reward=-1, goal_rewards={small: 2, big: 30}, default_gamma=0.95,
                     max_episode_steps=200)


def _carve_maze(n, seed, braid):
    rng = np.random.RandomState(seed)
    wall = np.ones((n, n), bool)
    stack = [(n - 2, 1)]
    wall[n - 2, 1] = False
    while stack:
        r, c = stack[-1]
        nb = [(r + dr, c + dc, r + dr // 2, c + dc // 2) for dr, dc in [(-2, 0), (2, 0), (0, -2), (0, 2)]
              if 0 < r + dr < n - 1 and 0 < c + dc < n - 1 and wall[r + dr, c + dc]]
        if not nb:
            stack.pop()
            continue
        r2, c2, rw, cw = nb[rng.randint(len(nb))]
        wall[rw, cw] = wall[r2, c2] = False
        stack.append((r2, c2))
    inner = [(r, c) for r in range(1, n - 1) for c in range(1, n - 1) if wall[r, c] and ((r % 2 == 1) != (c % 2 == 1))]
    for k in rng.choice(len(inner), int(braid * len(inner)), replace=False):
        wall[inner[k]] = False
    return wall


def maze() -> GridWorld:
    """11x11 maze. The exit (+40) is in the top-left corner area; a side room on the right holds a small reward (+2).
    Every step costs -1. A purely greedy robot settles for the side room; exploring robots find the exit."""
    n = 11
    w = _carve_maze(n, seed=2, braid=0.15)
    walls = {r * n + c for r in range(n) for c in range(n) if w[r, c]}
    start, exit_, side = (n - 2) * n + 1, 2 * n + 1, 53
    assert side not in walls and exit_ not in walls
    return GridWorld(name="Maze", size=n, walls=walls, goals={side, exit_}, start=start,
                     step_reward=-1, goal_rewards={side: 2, exit_: 40}, default_gamma=0.97,
                     max_episode_steps=300)


# --------------------------------------------------------------------------
class CoinLoop(GridWorld):
    """7x7 arena with an exit (+10, ends the episode) and two coin spots. Only one coin is there at a time:
    collecting it (+5) makes the other one appear. The state is (cell, which coin is out), so the
    environment stays Markov. States are numbered cell + n_cells * phase."""

    def __init__(self, noise=0.0):
        n = 7
        cell = lambda r, c: r * n + c
        super().__init__(name="Coin loop", size=n, goals={cell(0, 6)}, start=cell(6, 0), step_reward=0.0,
                         goal_reward=10.0, default_gamma=0.95, noise=noise, max_episode_steps=200)
        self.coins = (cell(3, 1), cell(3, 5))
        self.coin_reward = 5.0

    # -- state bookkeeping ------------------------------------------------
    @property
    def n_cells(self):
        return self.size * self.size

    @property
    def n_states(self):
        return 2 * self.n_cells

    def split(self, s):
        return s % self.n_cells, s // self.n_cells

    def is_terminal(self, s):
        return (s % self.n_cells) in self.goals

    @property
    def states(self):
        return [c + self.n_cells * p for p in (0, 1) for c in range(self.n_cells) if c not in self.walls]

    @property
    def nonterminal(self):
        return [s for s in self.states if not self.is_terminal(s)]

    def _enter(self, s, c2):
        """Reward and next state for moving from augmented state s into cell c2."""
        _, phase = self.split(s)
        if c2 in self.goals:
            return c2 + self.n_cells * phase, self.goal_reward, True
        r, p2 = self.step_reward, phase
        if c2 == self.coins[phase]:
            r += self.coin_reward
            p2 = 1 - phase
        return c2 + self.n_cells * p2, r, False

    # -- model and simulation --------------------------------------------
    def transitions(self, s, a, noise=None):
        noise = self.noise if noise is None else noise
        cell, _ = self.split(s)
        out = {}
        for b in range(4):
            p = (1 - noise) if b == a else noise / 3
            if p == 0:
                continue
            s2, r, done = self._enter(s, self.next_cell(cell, b))
            key = (s2, r, done)
            out[key] = out.get(key, 0.0) + p
        return [(p, s2, r, done) for (s2, r, done), p in out.items()]

    def step(self, s, a, rng=np.random):
        taken, slipped = a, False
        if self.noise > 0 and rng.random() < self.noise:
            taken, slipped = int(rng.choice([b for b in range(4) if b != a])), True
        cell, _ = self.split(s)
        s2, r, done = self._enter(s, self.next_cell(cell, taken))
        return s2, r, done, slipped


# --------------------------------------------------------------------------
# helpers to draw any of these environments on a per-cell grid
# --------------------------------------------------------------------------
def cell_of(env, s):
    return s % (env.size * env.size)


def phase_of(env, s):
    return s // (env.size * env.size) if isinstance(env, CoinLoop) else 0


def state_of(env, cell, phase=0):
    return cell + (env.size * env.size) * phase if isinstance(env, CoinLoop) else cell


def markers(env, phase=0):
    """Things to draw on top of the grid: reward labels on goals, the coin that is out."""
    out = []
    for g in sorted(env.goals):
        r = env.reward_for_entering(g) if not isinstance(env, CoinLoop) else env.goal_reward
        if r != env.step_reward or len(env.goals) > 1 or isinstance(env, CoinLoop):
            out.append({"cell": int(g), "text": f"{r:+g}", "kind": "goal"})
    if isinstance(env, CoinLoop):
        out.append({"cell": int(env.coins[phase]), "text": f"+{env.coin_reward:g}", "kind": "coin"})
        out.append({"cell": int(env.coins[1 - phase]), "text": "", "kind": "coin_spot"})
    return out


ARENA_NAMES = {"two": "Two treasures (7×7)", "maze": "Maze (11×11)", "coins": "Coin loop (7×7)"}


def make_arena(key, noise=0.0):
    if key == "two":
        env = two_treasures()
    elif key == "maze":
        env = maze()
    elif key == "coins":
        return CoinLoop(noise)
    else:
        raise ValueError(key)
    env.noise = noise
    return env
