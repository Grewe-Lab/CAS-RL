"""Shared UI helpers: styling, small HTML tables, routes on the grid."""
from __future__ import annotations

from collections import deque

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np

from .gridworld import ACTIONS, GRID_NAMES, make_grid

ARROW = {0: "↑ N", 1: "→ E", 2: "↓ S", 3: "← W"}
INK, MUTED, BLUE, GOLD, GREEN, RED = "#1f2933", "#52606d", "#2f4b7c", "#e3a008", "#2e7d32", "#c62828"

plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 12, "axes.labelsize": 11, "font.size": 10})


def grid_dropdown(value=1, description="Grid"):
    return W.Dropdown(options=[(v, k) for k, v in GRID_NAMES.items()], value=value, description=description,
                      style={"description_width": "60px"}, layout=W.Layout(width="260px"))


def slip_slider(value=0.0):
    return W.FloatSlider(value=value, min=0, max=0.4, step=0.05, description="Slip prob.",
                         readout_format=".2f", continuous_update=False,
                         style={"description_width": "70px"}, layout=W.Layout(width="300px"))


def gamma_slider(value=1.0, description="γ (gamma)"):
    return W.FloatSlider(value=value, min=0, max=1, step=0.01, description=description, readout_format=".2f",
                         continuous_update=False, style={"description_width": "70px"},
                         layout=W.Layout(width="300px"))


def button(text, style="", icon="", width="150px"):
    return W.Button(description=text, button_style=style, icon=icon, layout=W.Layout(width=width))


def html(text, size=14):
    return W.HTML(f"<div style='font-size:{size}px;line-height:1.45;color:{INK}'>{text}</div>")


def set_html(widget, text, size=14):
    widget.value = f"<div style='font-size:{size}px;line-height:1.45;color:{INK}'>{text}</div>"


def table(rows, header=None, widths=None):
    """Small HTML table. rows: list of lists of strings."""
    th = ""
    if header:
        th = "<tr>" + "".join(f"<th style='text-align:left;padding:3px 10px;border-bottom:1px solid #cbd2d9'>{h}</th>"
                              for h in header) + "</tr>"
    body = "".join("<tr>" + "".join(f"<td style='padding:3px 10px;vertical-align:top'>{c}</td>" for c in r) + "</tr>"
                   for r in rows)
    return f"<table style='border-collapse:collapse;font-size:13.5px'>{th}{body}</table>"


def card(rows):
    return table([[f"<b>{k}</b>", v] for k, v in rows])


def boxed(*children, width=None):
    lay = W.Layout(border="1px solid #d9dee5", padding="8px 12px", margin="4px 8px 4px 0")
    if width:
        lay.width = width
    return W.VBox(list(children), layout=lay)


def fmt(x, nd=1):
    if x is None:
        return ""
    s = f"{x:.{nd}f}"
    if s in ("-0", "-0.0", "-0.00"):
        s = s[1:]
    return s.replace("-", "−")


def nice(x):
    """Same rounding as the grid view: whole numbers as integers, small numbers with 2 decimals."""
    if abs(x - round(x)) < 1e-6:
        return fmt(round(x), 0)
    return fmt(x, 2 if abs(x) < 10 else 1)


# --------------------------------------------------------------------------
# routes on a grid (for the return station)
# --------------------------------------------------------------------------
def shortest_path(env, start, targets, avoid=()):
    """Breadth-first search over the deterministic moves."""
    prev, q = {start: None}, deque([start])
    while q:
        s = q.popleft()
        if s in targets:
            path = [s]
            while prev[path[-1]] is not None:
                path.append(prev[path[-1]])
            return path[::-1]
        if env.is_terminal(s) and s != start:
            continue
        for a in range(4):
            s2 = env.next_cell(s, a)
            if s2 not in prev and s2 not in avoid:
                prev[s2] = s
                q.append(s2)
    return None


def routes(env):
    """A few interesting routes from S: shortest to the goal, a detour, into a pit, a random walk."""
    out = {}
    goal = set(env.goals)
    out["Shortest route to the goal"] = shortest_path(env, env.start, goal, avoid=env.pits)
    if env.size == 4:
        out["Detour through the middle"] = [12, 13, 14, 10, 9, 5, 6, 7, 3]
    else:
        far = max((s for s in env.nonterminal if s != env.start),
                  key=lambda s: len(shortest_path(env, env.start, {s}) or []) + len(shortest_path(env, s, goal, avoid=env.pits) or []))
        a = shortest_path(env, env.start, {far}, avoid=env.pits)
        b = shortest_path(env, far, goal, avoid=env.pits)
        if a and b:
            out["Detour via the far corner"] = a + b[1:]
    if env.pits:
        out["Straight into the pit"] = shortest_path(env, env.start, set(env.pits))
    rng = np.random.RandomState(7)
    s, walk = env.start, [env.start]
    while not env.is_terminal(s) and len(walk) < 40:
        s = env.next_cell(s, rng.randint(4)); walk.append(s)
    out["A random walk"] = walk
    return {k: v for k, v in out.items() if v}


def rewards_along(env, path):
    return [env.reward_for_entering(s2) for s2 in path[1:]]
