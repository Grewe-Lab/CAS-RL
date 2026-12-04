"""Station 2: a gallery of environments, each with several policies to compare."""
from __future__ import annotations

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

from . import gridworld as G
from . import worlds as WD
from .arenas import large_arena
from .ui import BLUE, GOLD, GREEN, MUTED, RED, bar_chart, button, card, fmt, guard, html, set_html, table
from .widgets import GridView, ScenePlayer

ARENA = 0   # key for the large arena in the grid dropdown


# ==========================================================================
# Navigation with heading-based policies
# ==========================================================================
NAV_CARD = [("Agent", "a warehouse robot"), ("Environment", "the grid or the large arena"),
            ("State", "the robot's cell (and the direction it last moved)"),
            ("Action", "N, E, S or W"), ("Reward", "−1 per step (Grids 2–4: +10 goal, −10 pit)"),
            ("MDP or POMDP?", "MDP if it knows its cell; POMDP if it only sees its surroundings")]

# (forward, left, right, back) relative to the direction of the last move
HEADING_POLICIES = {
    "Uniform random (¼ each way)": (0.25, 0.25, 0.25, 0.25),
    "Forward-biased (½ forward, ¼ left, ¼ right)": (0.5, 0.25, 0.25, 0.0),
    "Strongly forward (0.8 / 0.1 / 0.1)": (0.8, 0.1, 0.1, 0.0),
}
GOAL_BIASED = "Goal-biased (0.35 for each of the 2 directions towards the goal)"
OPTIMAL = "Optimal"
NAV_POLICIES = list(HEADING_POLICIES) + [GOAL_BIASED, OPTIMAL]


def _make_nav_env(key):
    return large_arena() if key == ARENA else G.make_grid(key)


def _towards_goal(env):
    gr, gc = env.rc(min(env.goals))
    sr, sc = env.rc(env.start)
    return (0 if gr < sr else 2), (1 if gc > sc else 3)     # vertical, horizontal


def _nav_action(name, env, s, heading, rng, opt):
    if name in HEADING_POLICIES:
        f, l, r, b = HEADING_POLICIES[name]
        rel = rng.choice(4, p=[f, l, r, b])                  # 0 forward, 1 left, 2 right, 3 back
        return [heading, (heading + 3) % 4, (heading + 1) % 4, (heading + 2) % 4][rel]
    if name == GOAL_BIASED:
        v, h = _towards_goal(env)
        p = np.full(4, 0.15)
        p[v] = p[h] = 0.35
        return int(rng.choice(4, p=p))
    return int(rng.choice(opt[s]))


def _nav_episode(name, env, rng, opt):
    s, heading, g, path = env.start, int(rng.randint(4)), 0.0, [env.start]
    for _ in range(env.max_episode_steps):
        a = _nav_action(name, env, s, heading, rng, opt)
        s, r, done, _ = env.step(s, a, rng)
        heading = a
        g += r
        path.append(s)
        if done:
            break
    return g, path, done


def _navigation_tab():
    safe, err = guard()
    env = G.make_grid(1)
    view = GridView(env)
    grid_dd = W.Dropdown(options=[(v, k) for k, v in G.GRID_NAMES.items()] + [("Large arena (25×25)", ARENA)],
                         value=1, description="Grid", style={"description_width": "60px"}, layout=W.Layout(width="280px"))
    pol = W.Dropdown(options=NAV_POLICIES, value=NAV_POLICIES[0], description="Policy",
                     style={"description_width": "60px"}, layout=W.Layout(width="460px"))
    fog = W.Checkbox(value=False, description="Show only what a camera robot sees (POMDP)", indent=False,
                     layout=W.Layout(width="420px"))
    b_run = button("Run one episode", "info", "play", width="170px")
    b_many = button("Run 100 episodes", "", "th", width="170px")
    b_cmp = button("Compare policies", "", "bar-chart", width="170px")
    info, out = html(""), W.Output()
    st = {"s": env.start, "t": 0, "G": 0.0, "path": [env.start], "heading": 0}
    rng = np.random.RandomState()
    cache = {}

    def optimal():
        if "opt" not in cache:
            V = G.value_iteration(env, env.default_gamma)
            cache["opt"] = G.greedy_actions(G.q_from_v(env, V, env.default_gamma), env)
        return cache["opt"]

    def clear_overlays():
        view.paths, view.values, view.cmap = [], None, "value"
        view.vmin = view.vmax = None

    def tick():
        s = st["s"]
        a = _nav_action(pol.value, env, s, st["heading"], rng, optimal() if pol.value == OPTIMAL else None)
        s2, r, done, _ = env.step(s, a, rng)
        st.update(s=s2, heading=a, t=st["t"] + 1, G=st["G"] + r)
        st["path"].append(s2)
        view.agent, view.path = s2, list(st["path"][-40:])
        set_html(info, f"step {st['t']}, return so far <b>{fmt(st['G'], 0)}</b>")
        if done or st["t"] >= env.max_episode_steps:
            view.playing = False
            set_html(info, f"Episode over: <b>{st['t']}</b> steps, return <b>{fmt(st['G'], 0)}</b>"
                     + ("" if done else f" (stopped after {env.max_episode_steps} steps)"))

    def run(*_):
        clear_overlays()
        st.update(s=env.start, t=0, G=0.0, path=[env.start], heading=int(rng.randint(4)))
        view.agent, view.path = env.start, [env.start]
        view.interval = 40 if env.size > 10 else 180
        view.playing = True

    def many(*_):
        view.playing = False
        visits, paths, R, reached = np.zeros(env.n_states), [], [], 0
        for _ in range(100):
            g, path, done = _nav_episode(pol.value, env, rng, optimal() if pol.value == OPTIMAL else None)
            R.append(g); reached += done
            paths.append(path)
            np.add.at(visits, path, 1)
        view.path, view.agent = [], env.start
        view.cmap = "visits"
        cap = float(np.percentile(visits[visits > 0], 95)) if np.any(visits > 0) else 1.0
        view.vmin, view.vmax = 0.0, cap
        view.values = [None if s in env.walls else float(min(visits[s], cap)) for s in range(env.n_states)]
        view.show_values = False
        view.paths = paths[:6]
        set_html(info, f"100 episodes: reached the goal in <b>{reached}</b>, average return <b>{fmt(np.mean(R), 1)}</b>. "
                       f"Darker blue = visited more often; lines = 6 of the paths.")

    def compare(*_):
        res = {}
        for name in NAV_POLICIES:
            res[name] = [_nav_episode(name, env, rng, optimal() if name == OPTIMAL else None)[0] for _ in range(100)]
        bar_chart(out, res, f"Average return over 100 episodes (cut off after {env.max_episode_steps} steps)", "return")

    def change(*_):
        nonlocal env
        env = _make_nav_env(grid_dd.value)
        cache.clear()
        view.playing = False
        view.set_env(env)
        clear_overlays()
        view.show_values = True
        view.agent, view.path = env.start, []
        out.clear_output()
        set_html(info, "")

    view.on("tick", safe(tick))
    b_run.on_click(safe(run)); b_many.on_click(safe(many)); b_cmp.on_click(safe(compare))
    grid_dd.observe(safe(change), "value")
    fog.observe(lambda c: setattr(view, "fog", c["new"]), "value")
    view.agent = env.start
    return W.VBox([err, html(card(NAV_CARD)), W.HBox([grid_dd, pol]), fog, W.HBox([b_run, b_many, b_cmp]), info,
                   W.HBox([view, out])])


# ==========================================================================
# Stock trading
# ==========================================================================
TRADE_CARD = [("Agent", "a trading robot"), ("Environment", "the stock market (5 simulated stocks)"),
              ("State", "the price history of every stock, cash, shares held"),
              ("Action", "for each stock every day: buy 10 shares, sell 10 shares, or do nothing"),
              ("Reward", "the daily change in the value of cash + shares"),
              ("MDP or POMDP?", "POMDP: the true trend of each stock is hidden in the noise")]
DISCLAIMER = ("<div style='font-size:12.5px;color:#52606d;margin:2px 0 6px'>⚠️ <b>Not investment advice.</b> "
              "These stocks are made up, and so, as far as anyone can tell, is most investment advice. "
              "If a strategy below makes you rich, the random-number generator would like a word.</div>")
STOCK_COLORS = ["#2f4b7c", "#e3a008", "#2e7d32", "#9c27b0", "#c62828"]


def _trading_tab():
    safe, err = guard()
    pol = W.Dropdown(options=list(WD.TRADING_POLICIES), value=list(WD.TRADING_POLICIES)[0], description="Policy",
                     style={"description_width": "60px"}, layout=W.Layout(width="420px"))
    b_run = button("Simulate one year", "info", "play", width="170px")
    b_cmp = button("Compare policies", "", "bar-chart", width="170px")
    out = W.Output()
    rng = np.random.RandomState()

    def run(*_):
        r = WD.run_trading(WD.TRADING_POLICIES[pol.value], rng)
        P, days = r["prices"], np.arange(WD.DAYS + 1)
        with out:
            out.clear_output(wait=True)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
            for i, name in enumerate(WD.STOCKS):
                a1.plot(days, P[:, i], color=STOCK_COLORS[i], lw=1.4, label=name)
                b = [t for t, k, kind in r["trades"] if k == i and kind == "buy"]
                s = [t for t, k, kind in r["trades"] if k == i and kind == "sell"]
                a1.scatter(b, P[b, i], marker="^", color=STOCK_COLORS[i], s=22, zorder=3)
                a1.scatter(s, P[s, i], marker="v", facecolor="white", edgecolor=STOCK_COLORS[i], s=22, zorder=3)
            a1.set_xlabel("trading day"); a1.set_ylabel("price")
            a1.legend(fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
            a1.set_title("State: prices.  Actions: ▲ buy, ▽ sell", fontsize=11)
            a2.plot(days, r["value"], color=BLUE, lw=2)
            a2.axhline(WD.START_CASH, color=MUTED, ls="--", lw=1)
            gain = r["value"][-1] - WD.START_CASH
            a2.set_title(f"Portfolio value: {'+' if gain >= 0 else '−'}{abs(gain):,.0f} after one year", fontsize=11)
            a2.set_xlabel("trading day")
            plt.tight_layout(); plt.show()

    def compare(*_):
        res = {n: [WD.run_trading(p, rng)["value"][-1] - WD.START_CASH for _ in range(200)]
               for n, p in WD.TRADING_POLICIES.items()}
        bar_chart(out, res, "Average profit over 200 simulated years", "profit")

    b_run.on_click(safe(run)); b_cmp.on_click(safe(compare))
    return W.VBox([err, html(card(TRADE_CARD)), html(DISCLAIMER), pol, W.HBox([b_run, b_cmp]), out])


# ==========================================================================
# Elevator and car: animated episodes
# ==========================================================================
ELEV_CARD = [("Agent", "the elevator controller"), ("Environment", "a 6-floor office building in the morning"),
             ("State", "where the elevator is, who is inside, how many wait on each floor"),
             ("Action", "go up, go down, or open the doors"),
             ("Reward", "−1 for every person waiting or riding, every step"),
             ("MDP or POMDP?", "POMDP in reality: you do not know who will arrive next")]
CAR_CARD = [("Agent", "the steering controller of a car"), ("Environment", "a road with straights and bends"),
            ("State", "distance from the centre line, and the angle between car and road"),
            ("Action", "steer left, straight or right"),
            ("Reward", "−distance from the centre every step; −50 for leaving the road"),
            ("MDP or POMDP?", "MDP here (both numbers are measured); a real car also has to see the road")]


def _scene_tab(card_rows, policies, run_fn, kind, plot_fn, title_cmp, ylabel_cmp):
    safe, err = guard()
    player = ScenePlayer()
    pol = W.Dropdown(options=list(policies), value=list(policies)[0], description="Policy",
                     style={"description_width": "60px"}, layout=W.Layout(width="400px"))
    speed = W.ToggleButtons(options=[("1x", 1.0), ("2x", 2.0), ("4x", 4.0)], value=1.0, description="Speed",
                            style={"button_width": "40px", "description_width": "50px"})
    b_run = button("Run one episode", "info", "play", width="170px")
    b_cmp = button("Compare policies", "", "bar-chart", width="170px")
    out = W.Output()
    rng = np.random.RandomState()

    def run(*_):
        total, frames, extra = run_fn(policies[pol.value], rng)
        player.episode = dict(kind=kind, frames=frames, label=pol.value, **extra)
        plot_fn(out, frames, total)

    def compare(*_):
        res = {n: [run_fn(p, rng, record=False)[0] for _ in range(60)] for n, p in policies.items()}
        bar_chart(out, res, title_cmp, ylabel_cmp)

    b_run.on_click(safe(run)); b_cmp.on_click(safe(compare))
    speed.observe(lambda c: setattr(player, "speed", c["new"]), "value")
    return W.VBox([err, html(card(card_rows)), W.HBox([pol, speed]), W.HBox([b_run, b_cmp]), player, out])


def _elevator_run(policy, rng, record=True):
    total, frames = WD.run_elevator(policy, rng, record=record)
    return total, frames, dict(floors=WD.FLOORS, fps=6)


def _elevator_plot(out, frames, total):
    with out:
        out.clear_output(wait=True)
        fig, ax = plt.subplots(figsize=(9, 2.6))
        t = np.arange(1, len(frames) + 1)
        ax.plot(t, [sum(f["waiting"]) for f in frames], color="#c05621", lw=2, label="waiting")
        ax.plot(t, [f["riders"] for f in frames], color=BLUE, lw=2, label="riding")
        ax.set_xlabel("step"); ax.set_ylabel("people"); ax.legend(fontsize=9)
        ax.set_title(f"Return (sum of rewards): {total:,.0f}.   Delivered: {frames[-1]['delivered']} people", fontsize=11)
        plt.tight_layout(); plt.show()


def _car_run(policy, rng, record=True):
    total, frames, centre = WD.run_car(policy, rng, record=record)
    extra = dict(centre=centre.round(3).tolist(), half_width=WD.ROAD_HALF_WIDTH, fps=20) if record else {}
    return total, frames, extra


def _car_plot(out, frames, total):
    kappa, _ = WD.make_road()
    with out:
        out.clear_output(wait=True)
        fig, ax = plt.subplots(figsize=(9, 2.6))
        t = np.arange(len(frames))
        ax.axhspan(-WD.ROAD_HALF_WIDTH, WD.ROAD_HALF_WIDTH, color="#e4e7eb", zorder=0)
        ax.plot(t, [f["e"] for f in frames], color=GOLD, lw=2, label="car offset (m, + = left)")
        ax.plot(np.arange(len(kappa)), kappa / np.abs(kappa).max() * 1.5, color=MUTED, lw=1, ls="--",
                label="road bends (+ = left)")
        ax.axhline(0, color="#f6e05e", lw=1.5)
        ax.set_ylim(-3, 3); ax.set_xlim(0, len(kappa)); ax.set_xlabel("step"); ax.legend(fontsize=8.5, loc="lower right")
        ax.set_title(f"Return (sum of rewards): {total:,.1f}", fontsize=11)
        plt.tight_layout(); plt.show()


# ==========================================================================
def environment_gallery():
    """Buttons to switch between environments (ipywidgets.Tab does not always display in Colab)."""
    names = ["Navigation", "Stock trading", "Elevator", "Self-driving car"]
    panels = [_navigation_tab(), _trading_tab(),
              _scene_tab(ELEV_CARD, WD.ELEVATOR_POLICIES, _elevator_run, "elevator", _elevator_plot,
                         "Average return over 60 mornings", "return (higher = less waiting)"),
              _scene_tab(CAR_CARD, WD.CAR_POLICIES, _car_run, "car", _car_plot,
                         "Average return over 60 drives", "return (higher = closer to the centre)")]
    pick = W.ToggleButtons(options=names, value=names[0], style={"button_width": "150px"})

    def show(_=None):
        for name, panel in zip(names, panels):
            panel.layout.display = "flex" if name == pick.value else "none"

    pick.observe(show, "value")
    show()
    display(W.VBox([pick] + panels))
