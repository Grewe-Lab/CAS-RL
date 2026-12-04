"""One function per notebook station. Each builds and displays an interactive widget."""
from __future__ import annotations

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

from . import business as B
from . import gridworld as G
from .ui import (ARROW, BLUE, GOLD, GREEN, INK, MUTED, RED, boxed, button, card, fmt, gamma_slider, nice,
                 grid_dropdown, html, rewards_along, routes, set_html, slip_slider, table)
from .widgets import GridView, clean, enable_colab_widgets

enable_colab_widgets()
try:  # make sure figures drawn from button callbacks appear inline
    from IPython import get_ipython
    get_ipython().run_line_magic("matplotlib", "inline")
except Exception:
    pass


def _signed_sum(terms):
    """[-1, -0.95, 7.2] -> '−1.00 − 0.95 + 7.20'"""
    out = ""
    for i, x in enumerate(terms):
        sign = "−" if x < 0 else ("+" if i else "")
        out += (f" {sign} " if i else sign) + f"{abs(x):.2f}"
    return out


def _out():
    return W.Output()


def _guard():
    """Returns (safe, err): wrap callbacks with safe(fn) so that errors appear on screen in `err`
    instead of disappearing silently in the browser console."""
    import traceback
    err = W.HTML()

    def safe(fn):
        def wrapped(*a, **k):
            try:
                return fn(*a, **k)
            except Exception as e:
                tb = traceback.format_exc().splitlines()[-3:]
                err.value = (f"<div style='color:#c62828;font-size:13px'><b>Something went wrong:</b> {e!r}"
                             f"<br><span style='font-size:11px'>{'<br>'.join(tb)}</span><br>"
                             f"Re-run this cell to reset the widget.</div>")
        return wrapped
    return safe, err


# ==========================================================================
# Station 1: be the agent
# ==========================================================================
def be_the_agent():
    safe, err = _guard()
    env = G.make_grid(1)
    view = GridView(env, show_ids=True)
    st = {"s": env.start, "t": 0, "G": 0.0, "path": [env.start], "log": [], "done": False,
          "mine": [], "robot": [], "who": None}
    rng = np.random.RandomState()

    grid_dd, slip = grid_dropdown(1), slip_slider(0.0)
    pad = {a: button(lbl, width="64px") for a, lbl in ARROW.items()}
    b_rand = button("Random step", icon="random", width="140px")
    b_play = button("Random robot: play", "info", "play", width="180px")
    b_restart = button("Restart", "warning", "undo", width="140px")
    signals, history, scores = html(""), html(""), html("")

    def refresh():
        view.agent = st["s"]
        view.path = list(st["path"][-15:])
        if st["log"]:
            t, s, a, r, s2, slipped = st["log"][-1]
            sig = card([("time step t", str(t)), ("state s<sub>t</sub>", f"cell {s}"),
                        ("action a<sub>t</sub>", ARROW[a] + (" <span style='color:#c62828'>(slipped!)</span>" if slipped else "")),
                        ("reward r<sub>t+1</sub>", fmt(r, 0)), ("next state s<sub>t+1</sub>", f"cell {s2}"),
                        ("return so far G", f"<b>{fmt(st['G'], 0)}</b>")])
        else:
            sig = card([("state s<sub>0</sub>", f"cell {st['s']} (start)"), ("return so far G", "0")])
        if st["done"]:
            best = G.value_iteration(env, env.default_gamma)[env.start] if env.noise == 0 else None
            msg = f"Episode over after <b>{st['t']}</b> steps with return <b>{fmt(st['G'], 0)}</b>."
            if best is not None:
                msg += f" The best possible return from S is {fmt(best, 0)}."
            sig += f"<div style='margin-top:6px;color:{GREEN if st['G'] >= (best or -1e9) - 1e-9 else INK}'>{msg}</div>"
        set_html(signals, "<b>The RL loop, last step</b><br>" + sig)
        rows = [[str(t), str(s), ARROW[a], fmt(r, 0), str(s2)] for t, s, a, r, s2, _ in st["log"][-8:]]
        set_html(history, "<b>Last steps</b><br>" + (table(rows, ["t", "s", "a", "r", "s'"]) if rows else "–"))
        sc = [["You", str(len(st["mine"])), fmt(np.mean(st["mine"]), 1) if st["mine"] else "–"],
              ["Random robot", str(len(st["robot"])), fmt(np.mean(st["robot"]), 1) if st["robot"] else "–"]]
        set_html(scores, "<b>Average return per episode</b><br>" + table(sc, ["who", "episodes", "average return"]))

    def act(a, who):
        if st["done"]:
            restart()
        st["who"] = who
        s = st["s"]
        s2, r, done, slipped = env.step(s, a, rng)
        st["t"] += 1
        st["G"] += r
        st["log"].append((st["t"], s, a, r, s2, slipped))
        st["s"], st["done"] = s2, done
        st["path"].append(s2)
        if done or st["t"] >= 300:
            st["done"] = True
            (st["mine"] if who == "you" else st["robot"]).append(st["G"])
            view.playing = False
            b_play.description, b_play.icon = "Random robot: play", "play"
        refresh()

    def restart(*_):
        st.update(s=env.start, t=0, G=0.0, path=[env.start], log=[], done=False)
        refresh()

    def toggle_play(*_):
        if view.playing:
            view.playing = False
            b_play.description, b_play.icon = "Random robot: play", "play"
        else:
            if st["done"] or st["who"] == "you":
                restart()
            view.playing = True
            b_play.description, b_play.icon = "Pause", "pause"

    def tick():
        if view.playing:
            act(rng.randint(4), "robot")

    def change_env(*_):
        nonlocal env
        env = G.make_grid(grid_dd.value, slip.value)
        view.set_env(env)
        st["mine"], st["robot"] = [], []
        restart()

    for a, b in pad.items():
        b.on_click(safe(lambda _, a=a: act(a, "you")))
    b_rand.on_click(safe(lambda _: act(rng.randint(4), "robot")))
    b_play.on_click(safe(toggle_play))
    b_restart.on_click(safe(restart))
    view.on("tick", safe(tick))
    view.interval = 250
    grid_dd.observe(safe(change_env), "value")
    slip.observe(safe(change_env), "value")

    blank = W.Box(layout=W.Layout(width="64px"))
    dpad = W.VBox([W.HBox([blank, pad[0], blank]), W.HBox([pad[3], blank, pad[1]]), W.HBox([blank, pad[2], blank])])
    controls = boxed(html("<b>You drive</b>"), dpad, html("<b>Or let a robot act at random</b>"),
                     b_rand, b_play, b_restart)
    refresh()
    display(W.VBox([err, W.HBox([grid_dd, slip]),
                    W.HBox([view, controls, W.VBox([signals, history, scores], layout=W.Layout(margin="0 0 0 8px"))])]))


# ==========================================================================
# Station 2: environment gallery
# ==========================================================================
NAV_CARD = [("Agent", "a warehouse robot"), ("Environment", "the grid"), ("State", "the robot's cell"),
            ("Action", "N, E, S or W"), ("Reward", "−1 per step (Grids 2–4: +10 goal, −10 pit)"),
            ("MDP or POMDP?", "MDP if it knows its cell; POMDP if it only sees its surroundings")]
PRICE_CARD = [("Agent", "the airline's pricing engine"), ("Environment", "customers who arrive at random"),
              ("State", "(seats left, days to departure)"), ("Action", "today's price: €60, 120, 200, 300 or 450"),
              ("Reward", "today's ticket revenue"), ("MDP or POMDP?", "POMDP in reality (willingness to pay is hidden)")]
AD_CARD = [("Agent", "the ad server"), ("Environment", "website visitors"), ("State", "none: every visitor looks the same"),
           ("Action", "which of 4 ads to show"), ("Reward", "1 if the visitor clicks, else 0"),
           ("MDP or POMDP?", "a bandit: an MDP with a single state")]


def _nav_policy(name, env, s, rng, opt_actions):
    if name == "Random":
        return rng.randint(4)
    if name == "Rule: go up until blocked, then right":
        return 0 if env.next_cell(s, 0) != s and not env.next_cell(s, 0) in env.pits else 1
    return int(rng.choice(opt_actions[s]))


def _navigation_tab():
    safe, err = _guard()
    env = G.make_grid(1)
    view = GridView(env)
    grid_dd = grid_dropdown(1)
    pol = W.Dropdown(options=["Random", "Rule: go up until blocked, then right", "Optimal"], value="Random",
                     description="Policy", style={"description_width": "60px"}, layout=W.Layout(width="330px"))
    fog = W.Checkbox(value=False, description="Show only what a camera robot sees (POMDP)", indent=False,
                     layout=W.Layout(width="420px"))
    b_run = button("Run one episode", "info", "play", width="170px")
    b_cmp = button("Compare policies", "", "bar-chart", width="170px")
    info, out = html(""), _out()
    st = {"s": env.start, "t": 0, "G": 0.0, "path": [env.start]}
    rng = np.random.RandomState()

    def opt_actions():
        V = G.value_iteration(env, env.default_gamma)
        return G.greedy_actions(G.q_from_v(env, V, env.default_gamma), env)
    cache = {"opt": opt_actions()}

    def tick():
        s = st["s"]
        a = _nav_policy(pol.value, env, s, rng, cache["opt"])
        s2, r, done, _ = env.step(s, a, rng)
        st["t"] += 1; st["G"] += r; st["s"] = s2; st["path"].append(s2)
        view.agent, view.path = s2, list(st["path"][-15:])
        set_html(info, f"step {st['t']}, return so far <b>{fmt(st['G'], 0)}</b>")
        if done or st["t"] >= 100:
            view.playing = False
            set_html(info, f"Episode over: <b>{st['t']}</b> steps, return <b>{fmt(st['G'], 0)}</b>"
                     + ("" if done else " (stopped after 100 steps)"))

    def run(*_):
        st.update(s=env.start, t=0, G=0.0, path=[env.start])
        view.agent, view.path = env.start, [env.start]
        view.playing = True

    def compare(*_):
        res = {}
        for name in pol.options:
            R = []
            for _ in range(200):
                s, g, t = env.start, 0.0, 0
                while t < 100:
                    s, r, done, _ = env.step(s, _nav_policy(name, env, s, rng, cache["opt"]), rng)
                    g += r; t += 1
                    if done:
                        break
                R.append(g)
            res[name] = R
        _bar(out, res, "Average return over 200 episodes (episodes cut off after 100 steps)", "return")

    def change(*_):
        nonlocal env
        env = G.make_grid(grid_dd.value)
        view.set_env(env)
        cache["opt"] = opt_actions()
        view.agent, view.path = env.start, []
        out.clear_output()

    view.on("tick", safe(tick))
    view.interval = 200
    b_run.on_click(safe(run)); b_cmp.on_click(safe(compare))
    grid_dd.observe(safe(change), "value")
    fog.observe(lambda c: setattr(view, "fog", c["new"]), "value")
    view.agent = env.start
    return W.VBox([err, html(card(NAV_CARD)), W.HBox([grid_dd, pol]), fog, W.HBox([b_run, b_cmp]), info,
                   W.HBox([view, out])])


def _bar(out, res, title, ylabel):
    with out:
        out.clear_output(wait=True)
        fig, ax = plt.subplots(figsize=(6.4, 3.0))
        names = list(res)
        means = [np.mean(res[n]) for n in names]
        sems = [np.std(res[n]) / np.sqrt(len(res[n])) for n in names]
        colors = [GREEN if n.startswith("Optimal") or n.startswith("Oracle") else BLUE for n in names]
        ax.barh(range(len(names)), means, xerr=sems, color=colors, alpha=0.85)
        ax.set_yticks(range(len(names)), [n.replace(": ", ":\n", 1) if len(n) > 28 else n for n in names])
        ax.invert_yaxis()
        for i, m in enumerate(means):
            ax.text(m, i, f"  {m:,.0f}" if abs(m) >= 100 else f"  {m:.1f}", va="center", fontsize=10)
        ax.set_xlabel(ylabel); ax.set_title(title, fontsize=11)
        ax.axvline(0, color="#9aa5b1", lw=0.8)
        plt.tight_layout(); plt.show()


def _pricing_tab():
    safe, err = _guard()
    env = B.AirlinePricing()
    pol = W.Dropdown(options=list(B.PRICING_POLICIES), value="Random price", description="Policy",
                     style={"description_width": "60px"}, layout=W.Layout(width="360px"))
    b_run = button("Run one episode", "info", "play", width="170px")
    b_cmp = button("Compare policies", "", "bar-chart", width="170px")
    b_inside = button("Look inside the optimal agent", "", "search", width="250px")
    out = _out()
    rng = np.random.RandomState()

    def run(*_):
        total, log = B.run_pricing_episode(env, B.PRICING_POLICIES[pol.value], rng)
        days = [d["day"] for d in log]
        with out:
            out.clear_output(wait=True)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.0))
            a1.bar(days, [d["price"] for d in log], color=BLUE, alpha=0.85)
            a1.set_xlabel("day"); a1.set_ylabel("price (€)"); a1.set_title("Action: price chosen each day")
            a2.step([0] + days, [env.seats] + [d["seats_before"] - d["sold"] for d in log], where="post", color=GOLD, lw=2.5)
            a2.set_xlabel("day"); a2.set_ylabel("seats left"); a2.set_ylim(0, env.seats + 1)
            a2.set_title(f"State: seats left.  Revenue (return): €{total:,.0f}")
            for ax in (a1, a2):
                ax.set_xlim(0, env.days + 1)
                ax.set_xticks(range(1, env.days + 1, 2))
            plt.tight_layout(); plt.show()

    def compare(*_):
        res = {n: [B.run_pricing_episode(env, p, rng)[0] for _ in range(300)] for n, p in B.PRICING_POLICIES.items()}
        _bar(out, res, "Average revenue over 300 simulated flights (€)", "revenue (€)")

    def inside(*_):
        V, best = B.solve_pricing(env)
        with out:
            out.clear_output(wait=True)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4))
            ext = [0.5, env.days + 0.5, 0.5, env.seats + 0.5]
            days_left = np.arange(env.days, 0, -1)
            im = a1.imshow(V[1:, :][:, days_left], origin="lower", aspect="auto", extent=ext, cmap="viridis")
            plt.colorbar(im, ax=a1, label="€")
            a1.set_title("Value function: expected remaining revenue")
            prices = np.array(env.prices)[best[1:, :][:, days_left]]
            im2 = a2.imshow(prices, origin="lower", aspect="auto", extent=ext, cmap="magma_r")
            plt.colorbar(im2, ax=a2, label="price (€)")
            a2.set_title("Policy: optimal price")
            for ax in (a1, a2):
                ax.set_xlabel("day (1 = 20 days before departure)"); ax.set_ylabel("seats left")
            plt.tight_layout(); plt.show()

    b_run.on_click(safe(run)); b_cmp.on_click(safe(compare)); b_inside.on_click(safe(inside))
    return W.VBox([err, html(card(PRICE_CARD)), pol, W.HBox([b_run, b_cmp, b_inside]), out])


def _ads_tab():
    safe, err = _guard()
    pol = W.Dropdown(options=[("Random ad", "random"), ("Always Ad A", "always A"),
                              ("ε-greedy (ε = 0.1)", "epsilon-greedy"), ("Oracle (knows the true click rates)", "oracle")],
                     value="random", description="Policy", style={"description_width": "60px"},
                     layout=W.Layout(width="360px"))
    b_run = button("Show 2000 visitors", "info", "play", width="170px")
    b_cmp = button("Compare policies", "", "bar-chart", width="170px")
    out = _out()
    names = {"random": "Random ad", "always A": "Always Ad A", "epsilon-greedy": "ε-greedy (ε = 0.1)",
             "oracle": "Oracle (knows the true rates)"}

    def run(*_):
        r = B.run_bandit(pol.value, 2000)
        with out:
            out.clear_output(wait=True)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.0))
            a1.plot(np.cumsum(r["rewards"]), color=BLUE, lw=2)
            a1.set_xlabel("visitor"); a1.set_ylabel("total clicks"); a1.set_title(f"Return: {int(r['rewards'].sum())} clicks")
            a2.bar(B.AD_NAMES, r["counts"], color=GOLD)
            a2.set_title("How often each ad was shown"); a2.set_ylabel("times shown")
            plt.tight_layout(); plt.show()

    def compare(*_):
        res = {names[p]: [B.run_bandit(p, 2000)["rewards"].sum() for _ in range(40)] for p in names}
        _bar(out, res, "Average clicks per 2000 visitors (40 runs)", "clicks")

    b_run.on_click(safe(run)); b_cmp.on_click(safe(compare))
    return W.VBox([err, html(card(AD_CARD)), pol, W.HBox([b_run, b_cmp]), out])


def environment_gallery():
    # Toggle buttons instead of ipywidgets.Tab, which Google Colab does not always display.
    names = ["Navigation", "Airline pricing", "Ad selection"]
    panels = [_navigation_tab(), _pricing_tab(), _ads_tab()]
    pick = W.ToggleButtons(options=names, value=names[0], description="Environment",
                           style={"button_width": "150px", "description_width": "90px"})

    def show(_=None):
        for name, panel in zip(names, panels):
            panel.layout.display = "flex" if name == pick.value else "none"

    pick.observe(show, "value")
    show()
    display(W.VBox([pick] + panels))


# ==========================================================================
# Station 3: exploration vs exploitation
# ==========================================================================
def explore_exploit(epsilon_greedy=None):
    safe, err = _guard()
    eps = W.FloatSlider(value=0.1, min=0, max=1, step=0.01, description="ε (epsilon)", readout_format=".2f",
                        continuous_update=False, style={"description_width": "80px"}, layout=W.Layout(width="330px"))
    visitors = W.IntSlider(value=1000, min=100, max=5000, step=100, description="Visitors",
                           continuous_update=False, style={"description_width": "80px"}, layout=W.Layout(width="330px"))
    reveal = W.Checkbox(value=False, description="Reveal the true click rates", indent=False)
    b_run = button("Run", "info", "play", width="120px")
    b_sweep = button("Try many ε values", "", "line-chart", width="190px")
    out = _out()
    state = {"seed": 0}

    def run(*_):
        state["seed"] += 1
        r = B.run_bandit("epsilon-greedy", visitors.value, eps.value, seed=state["seed"], epsilon_greedy=epsilon_greedy)
        best = B.run_bandit("oracle", visitors.value, seed=state["seed"])
        n = visitors.value
        with out:
            out.clear_output(wait=True)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.3))
            x = np.arange(len(B.AD_NAMES))
            a1.bar(x, np.nan_to_num(r["estimates"]), color=BLUE, alpha=0.85, label="agent's estimate")
            if reveal.value:
                a1.scatter(x, r["rates"], color=RED, marker="_", s=900, lw=3, label="true click rate", zorder=3)
                a1.legend(loc="upper left", fontsize=9)
            for i, c in enumerate(r["counts"]):
                a1.text(i, np.nan_to_num(r["estimates"][i]) + 0.003, f"shown {int(c)}×", ha="center", fontsize=9)
            a1.set_xticks(x, B.AD_NAMES); a1.set_ylabel("click rate"); a1.set_ylim(0, 0.2)
            a1.set_title("What the agent believes")
            a2.plot(np.cumsum(best["rewards"]), color=GREEN, lw=1.5, label="oracle (always the best ad)")
            a2.plot(np.cumsum(r["rewards"]), color=BLUE, lw=2.2, label=f"ε-greedy, ε = {eps.value:.2f}")
            a2.plot(np.arange(n) * r["rates"].mean(), color=MUTED, lw=1.2, ls="--", label="expected for random ads")
            a2.set_xlabel("visitor"); a2.set_ylabel("total clicks"); a2.legend(fontsize=9)
            a2.set_title(f"Clicks: {int(r['rewards'].sum())}   (oracle: {int(best['rewards'].sum())})")
            plt.tight_layout(); plt.show()

    def sweep(*_):
        grid = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
        means = [np.mean([B.run_bandit("epsilon-greedy", visitors.value, e, seed=1000 + k,
                                       epsilon_greedy=epsilon_greedy)["rewards"].sum() for k in range(60)]) for e in grid]
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(7, 3.2))
            ax.plot(grid, means, "o-", color=BLUE, lw=2)
            ax.set_xlabel("ε (fraction of visitors used for exploring)"); ax.set_ylabel("average clicks")
            ax.set_title(f"Average clicks per {visitors.value} visitors (60 runs per ε)")
            plt.tight_layout(); plt.show()

    b_run.on_click(safe(run)); b_sweep.on_click(safe(sweep))
    reveal.observe(safe(run), "value")
    display(W.VBox([err, W.HBox([eps, visitors]), W.HBox([b_run, b_sweep, reveal]), out]))
    run()


# ==========================================================================
# Station 4: return and discounting
# ==========================================================================
def return_and_discount():
    safe, err = _guard()
    env = G.make_grid(1)
    view = GridView(env)
    grid_dd = grid_dropdown(1)
    gamma = gamma_slider(1.0)
    route_dd = W.Dropdown(description="Route", style={"description_width": "60px"}, layout=W.Layout(width="330px"))
    summary, out = html(""), _out()
    colors = {0: BLUE, 1: GOLD, 2: RED, 3: "#7b8794"}

    cache = {}

    def set_routes():
        cache["R"] = R = routes(env)
        route_dd.options = list(R)
        route_dd.value = list(R)[0]
    set_routes()

    def update(*_):
        R = cache["R"]
        path = R[route_dd.value]
        g = gamma.value
        rew = np.array(rewards_along(env, path))
        disc = g ** np.arange(len(rew)) * rew
        view.path = path
        view.path_color = colors[list(R).index(route_dd.value) % 4]
        view.agent = path[-1]
        rows = []
        for name, p in R.items():
            rr = np.array(rewards_along(env, p))
            Gv = float((g ** np.arange(len(rr)) * rr).sum())
            rows.append([("<b>" + name + "</b>") if name == route_dd.value else name, str(len(rr)), fmt(Gv, 2)])
        set_html(summary, f"<b>Return of every route with γ = {g:.2f}</b><br>" + table(rows, ["route", "steps", "return G"]))
        with out:
            out.clear_output(wait=True)
            fig, ax = plt.subplots(figsize=(6.2, 3.0))
            k = np.arange(len(rew))
            ax.bar(k + 1, rew, color="#cbd2d9", label="reward r")
            ax.bar(k + 1, disc, color=BLUE, alpha=0.85, width=0.5, label="what it counts for: γᵏ·r")
            ax.axhline(0, color="#9aa5b1", lw=0.8)
            ax.set_xlabel("step"); ax.legend(fontsize=9, loc="best")
            shown = _signed_sum(disc[:4]) + (" …" if len(disc) > 4 else "")
            ax.set_title(f"G = {shown} = {fmt(disc.sum(), 2)}", fontsize=10)
            plt.tight_layout(); plt.show()

    def change_env(*_):
        nonlocal env
        env = G.make_grid(grid_dd.value)
        view.set_env(env)
        set_routes()
        gamma.value = env.default_gamma
        update()

    grid_dd.observe(safe(change_env), "value")
    gamma.observe(safe(update), "value")
    route_dd.observe(safe(update), "value")
    update()
    display(W.VBox([err, W.HBox([grid_dd, route_dd, gamma]), W.HBox([view, W.VBox([summary, out])])]))


# ==========================================================================
# Station 5: values and the Bellman equation
# ==========================================================================
POLICY_RANDOM, POLICY_OPT = "Random policy (each direction ¼)", "Optimal policy"


def _bellman_panel(env, V, s, gamma, optimal):
    """Explain v(s) from the four q-values of cell s."""
    if s in env.walls:
        return "This is a wall."
    if env.is_terminal(s):
        return f"Cell {s} ends the episode, so its value is 0 (nothing more to collect)."
    rows, qs = [], []
    for a in range(4):
        terms, q = [], 0.0
        for p, s2, r, done in env.transitions(s, a):
            v2 = 0.0 if done else V[s2]
            q += p * (r + gamma * v2)
            pre = "" if p == 1 else f"{p:.2f}·"
            vtxt = nice(v2) if v2 >= 0 else f"({nice(v2)})"
            terms.append(f"{pre}({fmt(r, 0)} + {gamma:.2f} × {vtxt})")
        qs.append(q)
        where = env.next_cell(s, a)
        land = "wall: stays" if where == s else f"cell {where}"
        rows.append([ARROW[a], land, " + ".join(terms) if len(terms) == 1 else "<br>+ ".join(terms), f"<b>{nice(q)}</b>"])
    out = table(rows, ["action a", "lands in", "q(s,a) = r + γ·v(s')", "q(s,a)"])
    if optimal:
        line = f"v<sub>*</sub>({s}) = max( {', '.join(nice(q) for q in qs)} ) = <b>{nice(max(qs))}</b>"
    else:
        line = f"v<sub>π</sub>({s}) = ¼·( {' + '.join(nice(q) for q in qs)} ) = <b>{nice(np.mean(qs))}</b>"
    ok = abs((max(qs) if optimal else np.mean(qs)) - V[s]) < 1e-6
    check = (f"<span style='color:{GREEN}'>✓ equals the value on the map ({nice(V[s])})</span>" if ok
             else f"<span style='color:{RED}'>✗ map says {nice(V[s])}</span>")
    noise = "" if env.noise == 0 else f"<br><i>With slip probability {env.noise:.2f}, each action can land in several cells.</i>"
    return f"<b>Cell {s}: the Bellman equation, checked</b><br>{out}<div style='margin-top:6px'>{line}<br>{check}</div>{noise}"


def values_and_bellman():
    safe, err = _guard()
    env = G.make_grid(1)
    view = GridView(env, clickable=True, show_ids=True)
    grid_dd, slip, gamma = grid_dropdown(1), slip_slider(0.0), gamma_slider(1.0)
    pol = W.ToggleButtons(options=[POLICY_RANDOM, POLICY_OPT], value=POLICY_RANDOM, style={"button_width": "230px"})
    show_q = W.Checkbox(value=False, description="Show q-values as triangles", indent=False)
    panel = html("")
    st = {"cell": 2, "V": None}

    def compute(*_):
        g = gamma.value
        if pol.value == POLICY_OPT:
            V = G.value_iteration(env, g)
            view.arrows = G.greedy_actions(G.q_from_v(env, V, g), env)
        else:
            V = G.evaluate_policy(env, G.random_policy(env), g)
            view.arrows = None
        st["V"] = V
        view.values = clean(V, env)
        view.qvalues = [list(map(float, q)) for q in G.q_from_v(env, V, g)] if show_q.value else None
        view.title = f"{'v*' if pol.value == POLICY_OPT else 'v_π (random policy)'}, γ = {g:.2f}.  Click a cell."
        show(st["cell"])

    def show(s):
        st["cell"] = s
        view.highlight = {}
        set_html(panel, _bellman_panel(env, st["V"], s, gamma.value, pol.value == POLICY_OPT), 13.5)

    def change_env(change=None):
        nonlocal env
        env = G.make_grid(grid_dd.value, slip.value)
        view.set_env(env)
        st["cell"] = 2 if grid_dd.value == 1 else env.start
        if change is not None and change["owner"] is grid_dd and gamma.value != env.default_gamma:
            gamma.value = env.default_gamma   # this also recomputes
        else:
            compute()

    view.on("click", safe(show))
    grid_dd.observe(safe(change_env), "value"); slip.observe(safe(change_env), "value")
    for w in (gamma, pol, show_q):
        w.observe(safe(compute), "value")
    compute()
    display(W.VBox([err, W.HBox([grid_dd, slip, gamma]), W.HBox([pol, show_q]), W.HBox([view, panel])]))


# ==========================================================================
# Station 6: planning with a model (dynamic programming)
# ==========================================================================
def planning():
    safe, err = _guard()
    env = G.make_grid(1)
    view = GridView(env, show_ids=False)
    grid_dd, gamma = grid_dropdown(1), gamma_slider(1.0)
    mode = W.ToggleButtons(options=["Policy evaluation", "Value iteration", "Policy iteration"],
                           value="Policy evaluation", style={"button_width": "150px"})
    sweeps_eval = list(range(0, 11)) + [15, 20, 30, 50, 100, 200, 500, 1000]
    sweeps_vi = list(range(0, 16))
    k = W.SelectionSlider(options=sweeps_eval, value=0, description="sweeps k", continuous_update=True,
                          style={"description_width": "70px"}, layout=W.Layout(width="420px"))
    b_play = button("Play", "info", "play", width="110px")
    greedy = W.Checkbox(value=False, description="Show the greedy policy for these values", indent=False,
                        layout=W.Layout(width="330px"))
    b_eval = button("1. Evaluate", "info", "calculator", width="140px")
    b_impr = button("2. Improve", "success", "arrow-up", width="140px")
    b_reset = button("Start over", "warning", "undo", width="140px")
    info = html("")
    sweep_box = W.VBox([W.HBox([k, b_play]), greedy])
    pi_box = W.HBox([b_eval, b_impr, b_reset])
    st = {"hist": [], "pi": None, "V": None, "round": 0, "phase": "evaluate"}

    def history():
        g, kmax = gamma.value, max(k.options)
        V, hist = np.zeros(env.n_states), [np.zeros(env.n_states)]
        pi = G.random_policy(env)
        for _ in range(kmax):
            V = G.evaluation_sweep(env, pi, V, g) if mode.value == "Policy evaluation" else G.optimality_sweep(env, V, g)
            hist.append(V)
        st["hist"] = hist
        st["final"] = (G.evaluate_policy(env, pi, g) if mode.value == "Policy evaluation" else G.value_iteration(env, g))

    def draw_sweep(*_):
        if not st["hist"]:
            return
        g = gamma.value
        V = st["hist"][k.value]
        view.values = clean(V, env)
        view.vmin, view.vmax = float(min(st["final"][env.nonterminal])), float(max(0, max(st["final"][env.states])))
        view.show_values = True
        nd = 2 if k.value <= 3 else 1
        view.labels = [None if (s in env.walls) else fmt(V[s], nd) for s in range(env.n_states)]
        view.arrows = G.greedy_actions(G.q_from_v(env, V, g), env) if greedy.value else None
        done = [s for s in env.nonterminal if abs(V[s] - st["final"][s]) < 1e-6]
        if mode.value == "Value iteration":
            view.highlight = {s: "#c7dcef" for s in done}
            set_html(info, f"Sweep {k.value}: <b>{len(done)}</b> of {len(env.nonterminal)} cells already hold their "
                           f"final, optimal value (blue). Each sweep, one more ring of cells learns the best route.")
        else:
            view.highlight = {}
            err = np.max(np.abs(V - st["final"])[env.nonterminal])
            set_html(info, f"Sweep {k.value}: values of the <b>random</b> policy, largest error still "
                           f"<b>{fmt(err, 2)}</b>. Information about the goal spreads backwards one step per sweep.")
        view.title = f"{mode.value}, sweep k = {k.value}"

    def pi_draw(msg):
        g = gamma.value
        view.highlight, view.labels = {}, None
        if st["V"] is not None:
            view.values = clean(st["V"], env)
            view.vmin = view.vmax = None
        else:
            view.values = None
        view.arrows = [[a for a in range(4) if st["pi"][s, a] > 0] if s in env.nonterminal else [] for s in range(env.n_states)]
        view.title = f"Policy iteration, round {st['round']}"
        set_html(info, msg)

    def pi_reset(*_):
        st.update(pi=G.random_policy(env), V=None, round=0, phase="evaluate")
        b_eval.disabled, b_impr.disabled = False, True
        pi_draw("Start: the random policy (all four arrows in every cell). Press <b>1. Evaluate</b>.")

    def pi_evaluate(*_):
        V = G.evaluate_policy(env, st["pi"], gamma.value)
        if V is None:
            set_html(info, "This policy never reaches the goal from some cells, so with γ = 1 its value is −∞. "
                           "Lower γ slightly and start over.")
            return
        st["V"] = V
        b_eval.disabled, b_impr.disabled = True, False
        pi_draw(f"Round {st['round']}: evaluated the current policy (the numbers are v<sub>π</sub>). "
                f"Press <b>2. Improve</b> to make every arrow point to the best neighbour.")

    def pi_improve(*_):
        g = gamma.value
        Q = G.q_from_v(env, st["V"], g)
        best = G.greedy_actions(Q, env)
        stable = all(set(np.flatnonzero(st["pi"][s] > 0)) <= set(best[s]) for s in env.nonterminal)
        new = G.greedy_policy(Q, env)
        st["pi"], st["round"] = new, st["round"] + 1
        b_eval.disabled, b_impr.disabled = stable, True
        if stable:
            pi_draw(f"<span style='color:{GREEN}'><b>Every arrow already points to a best neighbour: the policy is "
                    f"optimal.</b></span> Policy iteration stopped after {st['round'] - 1} improvement(s). "
                    f"(Arrows show all equally good actions.)")
        else:
            st["V"] = None
            pi_draw(f"Improved: each arrow now points to the best neighbour according to the old values. "
                    f"Press <b>1. Evaluate</b> again.")

    def tick():
        opts = list(k.options)
        i = opts.index(k.value)
        if i + 1 < len(opts):
            k.value = opts[i + 1]
        else:
            view.playing = False
            b_play.description, b_play.icon = "Play", "play"

    def toggle(*_):
        if view.playing:
            view.playing = False
            b_play.description, b_play.icon = "Play", "play"
        else:
            if k.value == max(k.options):
                k.value = 0
            view.playing = True
            b_play.description, b_play.icon = "Pause", "pause"

    def change(change=None):
        nonlocal env
        if change is not None and change["owner"] is grid_dd:
            env = G.make_grid(grid_dd.value)
            view.set_env(env)
            gamma.value = env.default_gamma
        view.playing = False
        b_play.description, b_play.icon = "Play", "play"
        if mode.value == "Policy iteration":
            sweep_box.layout.display, pi_box.layout.display = "none", "flex"
            pi_reset()
        else:
            sweep_box.layout.display, pi_box.layout.display = "flex", "none"
            k.options = sweeps_eval if mode.value == "Policy evaluation" else sweeps_vi
            k.value = 0
            history()
            draw_sweep()

    view.on("tick", safe(tick))
    view.interval = 600
    b_play.on_click(safe(toggle))
    k.observe(safe(draw_sweep), "value"); greedy.observe(safe(draw_sweep), "value")
    b_eval.on_click(safe(pi_evaluate)); b_impr.on_click(safe(pi_improve)); b_reset.on_click(safe(pi_reset))
    for w in (grid_dd, gamma, mode):
        w.observe(safe(change), "value")
    change()
    display(W.VBox([err, W.HBox([grid_dd, gamma]), mode, sweep_box, pi_box, W.HBox([view, info])]))


# ==========================================================================
# Station 7: Q-learning
# ==========================================================================
def q_learning(epsilon_greedy=None, q_update=None):
    safe, err = _guard()
    env = G.make_grid(1)
    view = GridView(env, show_ids=True)
    grid_dd, slip = grid_dropdown(1), slip_slider(0.0)
    sl = dict(continuous_update=False, readout_format=".2f", style={"description_width": "70px"},
              layout=W.Layout(width="300px"))
    alpha = W.FloatSlider(value=0.5, min=0.0, max=1.0, step=0.05, description="α (alpha)", **sl)
    gamma = gamma_slider(1.0)
    eps = W.FloatSlider(value=0.1, min=0.0, max=1.0, step=0.05, description="ε (epsilon)", **sl)
    b_step = button("One step", "info", "step-forward", width="130px")
    b_play = button("Play", "", "play", width="110px")
    b_100 = button("Train 100 episodes", "success", "forward", width="180px")
    b_1000 = button("Train 1000 episodes", "success", "fast-forward", width="190px")
    b_reset = button("Reset Q to zero", "warning", "undo", width="160px")
    numbers = W.Checkbox(value=True, description="Show Q-values as numbers", indent=False)
    panel, status, out = html(""), html(""), _out()
    st = {}

    def new_learner(*_):
        view.cell_px = 116 if env.size <= 4 else 88
        st["ql"] = G.QLearner(env, alpha.value, gamma.value, eps.value, epsilon_greedy, q_update,
                              seed=np.random.randint(1_000_000))
        set_reference()
        set_html(panel, "Q starts at zero everywhere: the robot knows nothing. Press <b>One step</b>.", 13.5)
        draw()
        plot()

    def set_reference():
        V = G.value_iteration(env, gamma.value)
        st["opt"] = G.greedy_actions(G.q_from_v(env, V, gamma.value), env)

    def draw():
        ql = st["ql"]
        Q = ql.Q
        view.qvalues = [list(map(float, Q[s])) if s in env.nonterminal else None for s in range(env.n_states)]
        view.show_q_numbers = numbers.value and env.size <= 4
        learned = [G.greedy_actions(Q, env)[s] if np.any(Q[s] != 0) else [] for s in range(env.n_states)]
        view.arrows = learned
        view.agent = ql.state
        match = sum(1 for s in env.nonterminal if learned[s] and set(learned[s]) <= set(st["opt"][s]))
        set_html(status, f"Episodes finished: <b>{len(ql.returns)}</b>. Greedy policy agrees with the optimal one "
                         f"in <b>{match}</b> of {len(env.nonterminal)} cells.")

    def explain(i):
        g, a_ = st["ql"].gamma, st["ql"].alpha
        how = "explored (random action)" if i["explored"] else "exploited (best known action)"
        slip_txt = " <span style='color:#c62828'>but slipped</span>" if i["slipped"] else ""
        if i["done"]:
            tgt = f"target = r = {fmt(i['r'], 0)} (the episode ended)"
        else:
            tgt = (f"target = r + γ·max<sub>a'</sub> Q({i['s2']},a') = {fmt(i['r'], 0)} + {g:.2f}·({fmt(i['max_next'], 2)})"
                   f" = <b>{fmt(i['target'], 2)}</b>")
        err = i["target"] - i["old"]
        txt = (f"<b>Last update</b><br>In cell <b>{i['s']}</b> the robot {how}: <b>{ARROW[i['a']]}</b>{slip_txt}, "
               f"landed in cell <b>{i['s2']}</b>, reward <b>{fmt(i['r'], 0)}</b>.<br>"
               f"{tgt}<br>TD error = target − Q({i['s']},{G.ACTIONS[i['a']]}) = {fmt(i['target'], 2)} − ({fmt(i['old'], 2)}) = {fmt(err, 2)}<br>"
               f"new Q({i['s']},{G.ACTIONS[i['a']]}) = {fmt(i['old'], 2)} + {a_:.2f}·({fmt(err, 2)}) = <b>{fmt(i['new'], 2)}</b>")
        if i["episode_over"]:
            txt += f"<br><i>Episode over, return {fmt(i['episode_return'], 0)}. The robot goes back to S.</i>"
        set_html(panel, txt, 13.5)

    def one_step(*_):
        i = st["ql"].step()
        explain(i)
        draw()
        if i["episode_over"]:
            plot()

    def train(n):
        st["ql"].run_episodes(n)
        set_html(panel, f"Trained {n} more episodes.", 13.5)
        draw(); plot()

    def plot():
        R = st["ql"].returns
        with out:
            out.clear_output(wait=True)
            if not R:
                return
            fig, ax = plt.subplots(figsize=(5.2, 2.6))
            ax.plot(R, ".", color=BLUE, alpha=0.3, ms=3)
            if len(R) >= 10:
                w = min(50, len(R) // 5 or 1)
                ax.plot(np.arange(w - 1, len(R)), np.convolve(R, np.ones(w) / w, "valid"), color=GOLD, lw=2)
            ax.set_xlabel("episode"); ax.set_ylabel("return"); ax.set_title("Return per episode", fontsize=11)
            plt.tight_layout(); plt.show()

    def tick():
        if view.playing:
            one_step()

    def toggle(*_):
        view.playing = not view.playing
        b_play.description, b_play.icon = ("Pause", "pause") if view.playing else ("Play", "play")

    def set_params(*_):
        ql = st["ql"]
        ql.alpha, ql.epsilon, ql.gamma = alpha.value, eps.value, gamma.value
        set_reference()
        draw()

    def change_env(change=None):
        nonlocal env
        env = G.make_grid(grid_dd.value, slip.value)
        view.set_env(env)
        new_learner()
        if change is not None and change["owner"] is grid_dd:
            gamma.value = env.default_gamma   # set_params updates the learner

    view.on("tick", safe(tick))
    view.interval = 200
    b_step.on_click(safe(one_step)); b_play.on_click(safe(toggle))
    b_100.on_click(safe(lambda _: train(100))); b_1000.on_click(safe(lambda _: train(1000)))
    b_reset.on_click(safe(new_learner))
    for w in (alpha, eps, gamma):
        w.observe(safe(set_params), "value")
    grid_dd.observe(safe(change_env), "value"); slip.observe(safe(change_env), "value")
    numbers.observe(lambda _: draw(), "value")
    new_learner()
    display(W.VBox([err, W.HBox([grid_dd, slip]), W.HBox([alpha, gamma, eps]),
                    W.HBox([b_step, b_play, b_100, b_1000, b_reset]), status,
                    W.HBox([view, W.VBox([panel, out], layout=W.Layout(margin="0 0 0 10px"))]), numbers]))


# ==========================================================================
# Station 8: deep Q-learning on CartPole
# ==========================================================================
def cartpole(loss_fn=None, policy_fn=None):
    from .cartpole_core import dqn_loss, epsilon_greedy as default_policy
    from .cartpole_lab import CartPoleLab
    return CartPoleLab(loss_fn=loss_fn or dqn_loss, policy_fn=policy_fn or default_policy)
