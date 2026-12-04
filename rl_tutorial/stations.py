"""One function per notebook station. Each builds and displays an interactive widget."""
from __future__ import annotations

import ipywidgets as W
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display

from . import gridworld as G
from .ui import (ARROW, BLUE, GOLD, GREEN, INK, MUTED, RED, boxed, button, card, fmt, gamma_slider, nice,
                 grid_dropdown, html, rewards_along, routes, set_html, slip_slider, table)
from .widgets import GridView, clean, enable_colab_widgets
from .gallery import environment_gallery  # noqa: F401  (station 2)
from . import arenas as A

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
# Station 3: return and discounting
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
# Station 4: values and the Bellman equation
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
# Station 5: Q-learning
# ==========================================================================
Q_ENVS = [(v, k) for k, v in G.GRID_NAMES.items()] + [(v, k) for k, v in A.ARENA_NAMES.items()]


def _q_env(key, slip):
    return G.make_grid(key, slip) if isinstance(key, int) else A.make_arena(key, slip)


def q_learning(epsilon_greedy=None, q_update=None):
    safe, err = _guard()
    env = G.make_grid(1)
    view = GridView(env, show_ids=True)
    env_dd = W.Dropdown(options=Q_ENVS, value=1, description="World", style={"description_width": "60px"},
                        layout=W.Layout(width="300px"))
    slip = slip_slider(0.0)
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
    b_best = button("Show the best possible behaviour", "", "lightbulb-o", width="270px")
    b_learned = button("Show what the robot learned", "", "eye", width="240px")
    numbers = W.Checkbox(value=True, description="Show Q-values as numbers", indent=False)
    visits = W.Checkbox(value=False, description="Show where the robot has been (heatmap)", indent=False,
                        layout=W.Layout(width="330px"))
    panel, status, out = html(""), html(""), _out()
    st = {}

    def cell(s):
        return A.cell_of(env, s)

    def new_learner(*_):
        view.cell_px = 116 if env.size <= 4 else 88 if env.size <= 5 else 64 if env.size <= 7 else 46
        st["ql"] = G.QLearner(env, alpha.value, gamma.value, eps.value, epsilon_greedy, q_update,
                              seed=np.random.randint(1_000_000))
        st["ql"].visits = np.zeros(env.n_states)
        set_reference()
        view.path = []
        set_html(panel, "Q starts at zero everywhere: the robot knows nothing. Press <b>One step</b>.", 13.5)
        draw()
        plot()

    def set_reference():
        st["opt"] = None
        if isinstance(env, A.CoinLoop) and gamma.value > 0.99:
            return          # with gamma = 1 collecting coins forever is worth infinitely much
        V = G.value_iteration(env, gamma.value, max_sweeps=3000)
        st["optQ"] = G.q_from_v(env, V, gamma.value)
        st["opt"] = G.greedy_actions(st["optQ"], env)

    def draw():
        ql = st["ql"]
        Q, phase = ql.Q, A.phase_of(env, ql.state)
        nonterm = set(env.nonterminal)
        states = [A.state_of(env, c, phase) for c in range(env.size * env.size)]
        best = G.greedy_actions(Q, env)
        if visits.value:
            v = np.zeros(env.size * env.size)
            np.add.at(v, [cell(s) for s in range(env.n_states)], ql.visits)
            view.qvalues, view.cmap, view.show_values = None, "visits", False
            view.values = [None if c in env.walls else float(np.log1p(v[c])) for c in range(len(v))]
        else:
            view.values, view.cmap = None, "value"
            view.qvalues = [list(map(float, Q[s])) if s in nonterm else None for s in states]
        view.show_q_numbers = numbers.value and env.size <= 4
        view.arrows = [best[s] if s in nonterm and np.any(Q[s] != 0) else [] for s in states]
        view.markers = A.markers(env, phase)
        view.agent = cell(ql.state)
        msg = f"Episodes finished: <b>{len(ql.returns)}</b>."
        if st["opt"] is not None:
            learned = [s for s in env.nonterminal if np.any(Q[s] != 0)]
            match = sum(1 for s in learned if set(best[s]) <= set(st["opt"][s]))
            msg += f" The robot's greedy choice is optimal in <b>{match}</b> of {len(env.nonterminal)} states."
        set_html(status, msg)

    def explain(i):
        g, a_ = st["ql"].gamma, st["ql"].alpha
        c, c2 = cell(i["s"]), cell(i["s2"])
        how = "explored (random action)" if i["explored"] else "exploited (best known action)"
        slip_txt = " <span style='color:#c62828'>but slipped</span>" if i["slipped"] else ""
        if i["done"]:
            tgt = f"target = r = {fmt(i['r'], 0)} (the episode ended)"
        else:
            tgt = (f"target = r + γ·max<sub>a'</sub> Q({c2},a') = {fmt(i['r'], 0)} + {g:.2f}·({fmt(i['max_next'], 2)})"
                   f" = <b>{fmt(i['target'], 2)}</b>")
        e = i["target"] - i["old"]
        txt = (f"<b>Last update</b><br>In cell <b>{c}</b> the robot {how}: <b>{ARROW[i['a']]}</b>{slip_txt}, "
               f"landed in cell <b>{c2}</b>, reward <b>{fmt(i['r'], 0)}</b>.<br>"
               f"{tgt}<br>TD error = target − Q({c},{G.ACTIONS[i['a']]}) = {fmt(i['target'], 2)} − ({fmt(i['old'], 2)}) = {fmt(e, 2)}<br>"
               f"new Q({c},{G.ACTIONS[i['a']]}) = {fmt(i['old'], 2)} + {a_:.2f}·({fmt(e, 2)}) = <b>{fmt(i['new'], 2)}</b>")
        if i["episode_over"]:
            txt += f"<br><i>Episode over, return {fmt(i['episode_return'], 0)}. The robot goes back to S.</i>"
        set_html(panel, txt, 13.5)

    def one_step(*_):
        ql = st["ql"]
        i = ql.step()
        ql.visits[i["s2"]] += 1
        view.path = []
        explain(i)
        draw()
        if i["episode_over"]:
            plot()

    def train(n):
        ql = st["ql"]
        target = len(ql.returns) + n
        while len(ql.returns) < target:
            i = ql.step()
            ql.visits[i["s2"]] += 1
        view.path = []
        set_html(panel, f"Trained {n} more episodes.", 13.5)
        draw(); plot()

    def rollout(Q, label):
        """Follow the greedy policy of Q (no exploration, no slipping) for up to 60 steps."""
        s, total, path, done = env.start, 0.0, [cell(env.start)], False
        for _ in range(60):
            s, r, done, _ = env.step(s, int(np.argmax(Q[s])), np.random.RandomState(0)) if env.noise == 0 else \
                env.step(s, int(np.argmax(Q[s])))
            total += r
            path.append(cell(s))
            if done:
                break
        view.path, view.path_color = path, GREEN if label.startswith("Best") else BLUE
        end = "reaches an exit" if done else "is still going after 60 steps"
        set_html(panel, f"<b>{label}</b><br>Following it from S, the robot {end}. Return over these steps: "
                        f"<b>{fmt(total, 1)}</b>.", 13.5)

    def best(*_):
        if st["opt"] is None:
            set_html(panel, "With γ = 1 the best behaviour here is worth infinitely much (it never has to stop). "
                            "Lower γ to compute it.", 13.5)
            return
        rollout(st["optQ"], "Best possible behaviour (computed exactly from the rules of this world)")

    def learned(*_):
        rollout(st["ql"].Q, "What the robot learned (its greedy policy)")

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
        env = _q_env(env_dd.value, slip.value)
        view.playing = False
        b_play.description, b_play.icon = "Play", "play"
        view.set_env(env)
        view.show_ids = env.size <= 7
        new_learner()
        if change is not None and change["owner"] is env_dd:
            gamma.value = env.default_gamma   # set_params updates the learner

    view.on("tick", safe(tick))
    view.interval = 200
    b_step.on_click(safe(one_step)); b_play.on_click(safe(toggle))
    b_100.on_click(safe(lambda _: train(100))); b_1000.on_click(safe(lambda _: train(1000)))
    b_reset.on_click(safe(new_learner)); b_best.on_click(safe(best)); b_learned.on_click(safe(learned))
    for w in (alpha, eps, gamma):
        w.observe(safe(set_params), "value")
    env_dd.observe(safe(change_env), "value"); slip.observe(safe(change_env), "value")
    numbers.observe(lambda _: draw(), "value"); visits.observe(lambda _: draw(), "value")
    new_learner()
    display(W.VBox([err, W.HBox([env_dd, slip]), W.HBox([alpha, gamma, eps]),
                    W.HBox([b_step, b_play, b_100, b_1000, b_reset]), W.HBox([b_learned, b_best]), status,
                    W.HBox([view, W.VBox([panel, out], layout=W.Layout(margin="0 0 0 10px"))]),
                    W.HBox([numbers, visits])]))


# ==========================================================================
# Station 6: deep Q-learning on CartPole
# ==========================================================================
def cartpole(loss_fn=None, policy_fn=None):
    from .cartpole_core import dqn_loss, epsilon_greedy as default_policy
    from .cartpole_lab import CartPoleLab
    return CartPoleLab(loss_fn=loss_fn or dqn_loss, policy_fn=policy_fn or default_policy)
