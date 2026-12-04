"""Simulated environments for the gallery: stock trading and a self-driving car.

All numbers are invented and kept simple on purpose.
"""
from __future__ import annotations

import numpy as np


# ==========================================================================
# Stock trading
# ==========================================================================
STOCKS = ["Widget Corp", "Hype.ai", "Steady Utilities", "Crypto Llama", "Old Oil"]
DRIFT = np.array([0.0008, 0.0012, 0.0003, 0.0000, -0.0012])    # average daily trend
VOL = np.array([0.012, 0.035, 0.006, 0.045, 0.015])             # daily volatility
DAYS, START_CASH, LOT = 250, 10_000.0, 10                         # one lot = 10 shares


def simulate_prices(rng, days=DAYS):
    """Geometric Brownian motion with a trend, one path per stock, all starting at 100."""
    shocks = rng.normal(DRIFT - 0.5 * VOL ** 2, VOL, size=(days, len(STOCKS)))
    return 100 * np.exp(np.vstack([np.zeros(len(STOCKS)), np.cumsum(shocks, axis=0)]))


# policies: f(t, prices_so_far, shares, cash, rng) -> array of actions per stock (-1 sell, 0 hold, +1 buy)
def _random(t, P, sh, cash, rng):
    return rng.randint(-1, 2, size=len(STOCKS))


def _nothing(t, P, sh, cash, rng):
    return np.zeros(len(STOCKS), int)


def _buy_hold(t, P, sh, cash, rng):
    # keep buying lots, spread evenly, until the cash runs out; never sell
    return np.ones(len(STOCKS), int)


def _momentum(t, P, sh, cash, rng):
    if t < 20:
        return np.zeros(len(STOCKS), int)
    avg = P[t - 20:t + 1].mean(axis=0)
    return np.where(P[t] > avg * 1.01, 1, np.where(P[t] < avg * 0.99, -1, 0))


def _mean_reversion(t, P, sh, cash, rng):
    return -_momentum(t, P, sh, cash, rng)


TRADING_POLICIES = {
    "Random (a monkey with a keyboard)": _random,
    "Do nothing (keep the cash)": _nothing,
    "Buy and hold": _buy_hold,
    "Momentum (buy what is rising)": _momentum,
    "Mean reversion (buy what is falling)": _mean_reversion,
}


def run_trading(policy, rng, prices=None):
    P = simulate_prices(rng) if prices is None else prices
    shares, cash = np.zeros(len(STOCKS)), START_CASH
    value, trades = [START_CASH], []
    holdings, cash_series = [shares.copy()], [cash]       # what the agent owns at the end of each day
    for t in range(DAYS):
        acts = policy(t, P, shares, cash, rng)
        for i in rng.permutation(len(STOCKS)):
            a = acts[i]
            if a > 0 and cash >= LOT * P[t, i]:
                shares[i] += LOT; cash -= LOT * P[t, i]; trades.append((t, i, "buy"))
            elif a < 0 and shares[i] >= LOT:
                shares[i] -= LOT; cash += LOT * P[t, i]; trades.append((t, i, "sell"))
        value.append(cash + shares @ P[t + 1])
        holdings.append(shares.copy()); cash_series.append(cash)
    return dict(prices=P, value=np.array(value), trades=trades, shares=shares, cash=cash,
                holdings=np.array(holdings), cash_series=np.array(cash_series))


# ==========================================================================
# Self-driving car (lane keeping)
# ==========================================================================
CAR_SPEED, CAR_DT, ROAD_HALF_WIDTH, CAR_STEPS = 12.0, 0.05, 2.0, 420
LEFT, STRAIGHT, RIGHT = 0, 1, 2
TURN_RATE = {LEFT: 0.9, STRAIGHT: 0.0, RIGHT: -0.9}   # rad/s; positive turns the car to the left


def make_road(rng=None):
    """Curvature (1/m) for every step: straight, left bend, straight, right bend, ..."""
    pieces = [(60, 0.0), (70, 0.04), (40, 0.0), (80, -0.035), (50, 0.0), (60, 0.05), (60, -0.03)]
    kappa = np.concatenate([np.full(n, k) for n, k in pieces])[:CAR_STEPS]
    # centre line in world coordinates (for drawing)
    ds = CAR_SPEED * CAR_DT
    heading = np.cumsum(np.concatenate([[np.pi / 2], kappa[:-1] * ds]))
    x = np.cumsum(np.cos(heading) * ds)
    y = np.cumsum(np.sin(heading) * ds)
    return kappa, np.stack([x, y, heading], 1)


def _car_random(e, psi, k, rng):
    return int(rng.randint(3))


def _car_straight(e, psi, k, rng):
    return STRAIGHT


def _car_center(e, psi, k, rng):
    """Look only at the distance from the centre: steer back towards it."""
    if e > 0.15:
        return RIGHT
    if e < -0.15:
        return LEFT
    return STRAIGHT


def _car_lookahead(e, psi, k, rng):
    """Look at the distance from the centre AND the direction the car points (where it will be soon)."""
    predicted = e + 0.6 * CAR_SPEED * np.sin(psi)
    if predicted > 0.1:
        return RIGHT
    if predicted < -0.1:
        return LEFT
    return STRAIGHT


CAR_POLICIES = {
    "Random steering": _car_random,
    "Always straight": _car_straight,
    "Steer towards the centre": _car_center,
    "Look ahead (position + direction)": _car_lookahead,
}


def run_car(policy, rng, record=True):
    """State: offset e from the centre line (m, positive = left) and heading error psi (rad, positive = pointing
    left of the road direction).
    Action: steer left / straight / right. Reward: -|e| each step; leaving the road ends the episode (-50)."""
    kappa, centre = make_road()
    e, psi, total, frames = 0.0, 0.0, 0.0, []
    for t in range(CAR_STEPS):
        a = policy(e, psi, kappa[t], rng)
        # heading error: the car turns by its steering, the road turns by its curvature (left bends positive)
        psi += (TURN_RATE[a] - CAR_SPEED * kappa[t]) * CAR_DT
        # offset from the centre (positive = left of the centre line)
        e += CAR_SPEED * np.sin(psi) * CAR_DT
        r = -abs(e)
        off = abs(e) > ROAD_HALF_WIDTH
        if off:
            r -= 50
        total += r
        if record:
            frames.append(dict(i=t, e=float(e), psi=float(psi), a=int(a), r=float(r)))
        if off:
            break
    return total, frames, centre
