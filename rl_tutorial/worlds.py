"""Simulated environments for the gallery: stock trading, an elevator and a self-driving car.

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
    for t in range(DAYS):
        acts = policy(t, P, shares, cash, rng)
        for i in rng.permutation(len(STOCKS)):
            a = acts[i]
            if a > 0 and cash >= LOT * P[t, i]:
                shares[i] += LOT; cash -= LOT * P[t, i]; trades.append((t, i, "buy"))
            elif a < 0 and shares[i] >= LOT:
                shares[i] -= LOT; cash += LOT * P[t, i]; trades.append((t, i, "sell"))
        value.append(cash + shares @ P[t + 1])
    return dict(prices=P, value=np.array(value), trades=trades, shares=shares, cash=cash)


# ==========================================================================
# Elevator
# ==========================================================================
FLOORS, CAPACITY, ELEV_STEPS = 6, 6, 180
UP, DOWN, OPEN = 0, 1, 2


class Elevator:
    """One elevator, six floors (0 = ground). Each step people may arrive: in the morning most arrive at
    the ground floor and want to go up. Actions: up, down, open doors (people leave and board).
    Reward each step: minus the number of people waiting or riding."""

    def __init__(self, rng):
        self.rng = rng
        self.floor = 0
        self.riders = []                       # destination floors
        self.waiting = [[] for _ in range(FLOORS)]

    def arrivals(self):
        if self.rng.random() < 0.35:           # someone at the ground floor going up
            self.waiting[0].append(int(self.rng.randint(1, FLOORS)))
        for f in range(1, FLOORS):
            if self.rng.random() < 0.04:       # someone upstairs, mostly going down
                dest = 0 if self.rng.random() < 0.7 else int(self.rng.choice([g for g in range(FLOORS) if g != f]))
                self.waiting[f].append(dest)

    def step(self, action):
        moved = 0
        if action == UP and self.floor < FLOORS - 1:
            self.floor += 1
        elif action == DOWN and self.floor > 0:
            self.floor -= 1
        elif action == OPEN:
            before = len(self.riders)
            self.riders = [d for d in self.riders if d != self.floor]
            moved = before - len(self.riders)
            while self.waiting[self.floor] and len(self.riders) < CAPACITY:
                self.riders.append(self.waiting[self.floor].pop(0))
        self.arrivals()
        n_wait = sum(len(w) for w in self.waiting)
        return -(n_wait + len(self.riders)), moved

    def snapshot(self, action, reward, delivered):
        return dict(floor=self.floor, doors=action == OPEN, riders=len(self.riders),
                    waiting=[len(w) for w in self.waiting], reward=reward, delivered=delivered)


def _el_random(e, state):
    return int(e.rng.randint(3))


def _el_lazy(e, state):
    """Wait at the ground floor with doors open; only move to drop off riders."""
    if e.riders:
        target = e.riders[0]
        return OPEN if target == e.floor else (UP if target > e.floor else DOWN)
    return OPEN if e.floor == 0 else DOWN


def _el_sweep(e, state):
    """Go up and down the whole building, opening the doors on every floor."""
    if not state.get("opened"):
        state["opened"] = True
        return OPEN
    state["opened"] = False
    d = state.setdefault("dir", UP)
    if e.floor == FLOORS - 1:
        d = DOWN
    elif e.floor == 0:
        d = UP
    state["dir"] = d
    return d


def _el_nearest(e, state):
    """Serve the nearest floor where someone wants to get off or on."""
    if e.floor in e.riders or (e.waiting[e.floor] and len(e.riders) < CAPACITY):
        return OPEN
    targets = set(e.riders)
    if len(e.riders) < CAPACITY:                      # only pick people up if there is room
        targets |= {f for f in range(FLOORS) if e.waiting[f]}
    targets.discard(e.floor)
    if not targets:
        return OPEN if e.floor == 0 else DOWN
    t = min(targets, key=lambda f: (abs(f - e.floor), f))
    return UP if t > e.floor else DOWN


ELEVATOR_POLICIES = {
    "Random buttons": _el_random,
    "Lazy: wait at the ground floor": _el_lazy,
    "Sweep: up and down, stop everywhere": _el_sweep,
    "Nearest request first": _el_nearest,
}


def run_elevator(policy, rng, record=True):
    e, state = Elevator(rng), {}
    frames, total, delivered = [], 0.0, 0
    for _ in range(ELEV_STEPS):
        a = policy(e, state)
        r, moved = e.step(a)
        total += r
        delivered += moved
        if record:
            frames.append(e.snapshot(a, r, delivered))
    return total, frames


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
