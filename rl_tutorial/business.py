"""Simulated business environments: airline pricing (an MDP) and ad selection (a bandit).

The numbers are invented but plausible, chosen so the differences between policies are visible.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import exp, factorial

import numpy as np


# --------------------------------------------------------------------------
# Airline pricing
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class AirlinePricing:
    """Sell `seats` seats over `days` days. Each day the airline picks a price; customers arrive
    at random and buy if the price is below what they are willing to pay. Late customers
    (business travellers) are willing to pay more. Unsold seats are worth nothing."""
    seats: int = 30
    days: int = 20
    prices: tuple = (60, 120, 200, 300, 450)
    customers_per_day: float = 5.0

    def wtp_scale(self, days_left):
        # willingness to pay rises as departure approaches: ~60 early, ~500 on the last day
        frac = 1 - (days_left - 1) / (self.days - 1)
        return 60 + 440 * frac ** 2

    def buy_prob(self, price, days_left):
        return exp(-price / self.wtp_scale(days_left))

    def sales_rate(self, price, days_left):
        return self.customers_per_day * self.buy_prob(price, days_left)

    # state = (seats_left, days_left); the episode ends when either reaches 0
    def reset(self):
        return (self.seats, self.days)

    def step(self, state, price, rng):
        seats, days_left = state
        demand = rng.poisson(self.sales_rate(price, days_left))
        sold = min(demand, seats)
        nxt = (seats - sold, days_left - 1)
        done = nxt[0] == 0 or nxt[1] == 0
        return nxt, price * sold, done, sold


def _poisson_pmf(lam, kmax):
    p = [exp(-lam) * lam ** k / factorial(k) for k in range(kmax)]
    return p + [max(0.0, 1 - sum(p))]   # last entry: kmax or more


@lru_cache(maxsize=4)
def solve_pricing(env: AirlinePricing = AirlinePricing()):
    """Exact dynamic programming. V[c, t] = expected remaining revenue with c seats and t days left."""
    C, T = env.seats, env.days
    V = np.zeros((C + 1, T + 1))
    best = np.zeros((C + 1, T + 1), dtype=int)
    for t in range(1, T + 1):
        for c in range(1, C + 1):
            qs = []
            for p in env.prices:
                pmf = _poisson_pmf(env.sales_rate(p, t), c)
                q = sum(pk * (p * k + V[c - k, t - 1]) for k, pk in enumerate(pmf))
                qs.append(q)
            best[c, t] = int(np.argmax(qs))
            V[c, t] = max(qs)
    return V, best


PRICING_POLICIES = {
    "Random price": lambda env, s, rng: env.prices[rng.randint(len(env.prices))],
    "Always cheapest (€60)": lambda env, s, rng: env.prices[0],
    "Always most expensive (€450)": lambda env, s, rng: env.prices[-1],
    "Rule: raise price as seats sell out": lambda env, s, rng: env.prices[min(len(env.prices) - 1,
                                                                   (env.seats - s[0]) * len(env.prices) // env.seats)],
    "Optimal (dynamic programming)": lambda env, s, rng: env.prices[solve_pricing(env)[1][s]],
}


def run_pricing_episode(env, policy, rng):
    s, total, log = env.reset(), 0.0, []
    while True:
        price = policy(env, s, rng)
        s2, r, done, sold = env.step(s, price, rng)
        log.append(dict(day=env.days - s[1] + 1, seats_before=s[0], price=price, sold=sold, revenue=r))
        total += r
        s = s2
        if done:
            return total, log


# --------------------------------------------------------------------------
# Ad selection (multi-armed bandit)
# --------------------------------------------------------------------------
AD_NAMES = ["Ad A", "Ad B", "Ad C", "Ad D"]
AD_CLICK_RATES = (0.04, 0.09, 0.06, 0.12)   # hidden from the agent


class AdBandit:
    """Each website visitor is shown one ad; reward 1 if they click, else 0.
    There is only one situation (state), so this is an MDP with a single state: a bandit."""

    def __init__(self, rates=AD_CLICK_RATES, rng=None):
        self.rates = np.array(rates)
        self.rng = rng or np.random.RandomState()

    def show(self, ad):
        return float(self.rng.random() < self.rates[ad])


def run_bandit(policy, visitors=2000, epsilon=0.1, seed=None, rates=AD_CLICK_RATES, epsilon_greedy=None):
    """policy: 'random', 'always A', 'epsilon-greedy', 'oracle'. Returns a dict with the history."""
    rng = np.random.RandomState(seed)
    env = AdBandit(rates, rng)
    k = len(rates)
    counts, clicks = np.zeros(k), np.zeros(k)
    chosen, rewards = [], []
    for t in range(visitors):
        estimates = np.where(counts > 0, clicks / np.maximum(counts, 1), 0.0)
        if policy == "random":
            a = rng.randint(k)
        elif policy == "always A":
            a = 0
        elif policy == "oracle":
            a = int(np.argmax(rates))
        else:
            if epsilon_greedy is not None:
                try:
                    a = int(epsilon_greedy(estimates, epsilon, rng))
                except TypeError:
                    a = int(epsilon_greedy(estimates, epsilon))
            else:
                a = rng.randint(k) if rng.random() < epsilon else int(rng.choice(np.flatnonzero(estimates == estimates.max())))
        r = env.show(a)
        counts[a] += 1; clicks[a] += r
        chosen.append(a); rewards.append(r)
    return dict(chosen=np.array(chosen), rewards=np.array(rewards), counts=counts,
                estimates=np.where(counts > 0, clicks / np.maximum(counts, 1), np.nan), rates=np.array(rates))
