"""Interactive CartPole + DQN lab for Jupyter / Google Colab.

    lab = CartPoleLab()      # displays the widget
    lab = CartPoleLab(loss_fn=my_loss, policy_fn=my_policy)   # plug in your own pieces

Training runs in a background thread, so the buttons stay responsive while it trains.
The thread never touches widgets itself: it leaves its news in `self._news`, and the browser
asks for it a few times per second (see `_on_msg`). This is what makes it work in Google Colab,
which only delivers widget updates that answer a message from the browser.
"""
from __future__ import annotations

import os
import pathlib
import threading
import time

import anywidget
import ipywidgets as W
import numpy as np
import torch
import traitlets
from IPython.display import display

from .cartpole_core import (MAX_STEPS, DQNAgent, DQNConfig, Physics, apply_physics,
                            dqn_loss, epsilon_greedy, make_env, run_episode)

_HERE = pathlib.Path(__file__).parent
CHECKPOINT_DIR = pathlib.Path("checkpoints")

# Settings tuned so CartPole is usually solved in 1-2 minutes on a Colab CPU.
CLASSROOM_CONFIG = DQNConfig(hidden=256, lr=2.3e-3, batch_size=64, buffer_size=100_000, warmup=1000,
                             target_sync=10, eps_decay_steps=8000, eps_end=0.04,
                             train_freq=256, gradient_steps=128, grad_clip=10)


class CartPoleView(anywidget.AnyWidget):
    _esm = (_HERE / "cartpole_view.js").read_text()
    params = traitlets.Dict({}).tag(sync=True)
    episode = traitlets.Dict({}).tag(sync=True)
    rewards = traitlets.List([]).tag(sync=True)
    speed = traitlets.Float(1.0).tag(sync=True)
    busy = traitlets.Bool(False).tag(sync=True)   # set by the browser while an animation plays


def _enable_colab_widgets():
    try:
        from google.colab import output  # type: ignore
        output.enable_custom_widget_manager()
    except Exception:
        pass


class CartPoleLab:
    def __init__(self, loss_fn=dqn_loss, policy_fn=epsilon_greedy, config: DQNConfig | None = None,
                 seed: int | None = None, show: bool = True):
        _enable_colab_widgets()
        torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))
        self.loss_fn, self.policy_fn = loss_fn, policy_fn
        self.config = config or CLASSROOM_CONFIG
        self.seed = seed
        self.physics = Physics()
        self.env = make_env(self.physics, seed=seed)
        self.agent = self._new_agent()
        self._stop = threading.Event()
        self._worker = None
        self._lock = threading.Lock()        # protects the agent and environment
        self._news_lock = threading.Lock()   # protects self._news
        self._news = {}
        self._generation = 0                 # id of the current training run
        self._ep_counter = 0
        self._build_ui()
        if show:
            display(self.ui)

    # ------------------------------------------------------------------ agent
    def _new_agent(self):
        return DQNAgent(self.config, seed=self.seed, loss_fn=self.loss_fn, policy_fn=self.policy_fn)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        self.view = CartPoleView(params=self.physics.as_dict())
        self.view.on_msg(self._on_msg)
        btn = lambda d, style, icon: W.Button(description=d, button_style=style, icon=icon,
                                              layout=W.Layout(width="130px"))
        self.b_train = btn("Train", "success", "play")
        self.b_pause = btn("Pause", "warning", "pause")
        self.b_eval = btn("Evaluate", "info", "eye")
        self.b_reset = btn("Reset model", "danger", "refresh")
        self.speed = W.ToggleButtons(options=[("1x", 1.0), ("2x", 2.0), ("4x", 4.0)], value=1.0,
                                     description="Playback", style={"button_width": "40px"})
        self.auto_stop = W.Checkbox(value=True, description="Stop training when solved", indent=False)
        self.b_pause.disabled = True

        sl = dict(continuous_update=False, style={"description_width": "115px"}, layout=W.Layout(width="390px"))
        p = self.physics
        self.s_len = W.FloatSlider(value=p.pole_length, min=0.3, max=3.0, step=0.1, description="Pole length (m)", **sl)
        self.s_pmass = W.FloatSlider(value=p.pole_mass, min=0.05, max=1.0, step=0.05, description="Pole mass (kg)", **sl)
        self.s_cmass = W.FloatSlider(value=p.cart_mass, min=0.2, max=5.0, step=0.1, description="Cart mass (kg)", **sl)
        self.s_track = W.FloatSlider(value=p.track_length, min=1.0, max=8.0, step=0.2, description="Track length (m)", **sl)
        self.s_grav = W.FloatSlider(value=p.gravity, min=1.6, max=25.0, step=0.1, description="Gravity (m/s²)", **sl)
        self.b_physics = W.Button(description="Default physics", icon="undo", layout=W.Layout(width="150px"))
        self.grav_presets = W.ToggleButtons(options=[("Moon", 1.6), ("Mars", 3.7), ("Earth", 9.8), ("Jupiter", 24.8)],
                                            value=9.8, style={"button_width": "62px"})

        self.ck_name = W.Text(value="my_model", description="Name", layout=W.Layout(width="230px"),
                              style={"description_width": "45px"})
        self.b_save = W.Button(description="Save", icon="save", layout=W.Layout(width="90px"))
        self.ck_list = W.Dropdown(options=self._checkpoints(), description="Saved",
                                  layout=W.Layout(width="250px"), style={"description_width": "45px"})
        self.b_load = W.Button(description="Load", icon="upload", layout=W.Layout(width="90px"))

        self.status = W.HTML()
        self._set_status("Untrained model with random weights. Press <b>Evaluate</b> to watch it, or <b>Train</b>.")

        for b, f in [(self.b_train, self.train), (self.b_pause, self.pause), (self.b_eval, self.evaluate),
                     (self.b_reset, self.reset_model), (self.b_physics, self._reset_physics),
                     (self.b_save, self._save), (self.b_load, self._load)]:
            b.on_click(lambda _, f=f: f())
        for s in [self.s_len, self.s_pmass, self.s_cmass, self.s_track, self.s_grav]:
            s.observe(self._physics_changed, "value")
        self.grav_presets.observe(lambda c: setattr(self.s_grav, "value", c["new"]), "value")
        self.speed.observe(lambda c: setattr(self.view, "speed", c["new"]), "value")

        box = lambda title, *kids: W.VBox([W.HTML(f"<b>{title}</b>"), *kids],
                                          layout=W.Layout(border="1px solid #d9dee5", padding="6px 10px",
                                                          margin="4px 8px 4px 0"))
        controls = W.HBox([self.b_train, self.b_pause, self.b_eval, self.b_reset])
        physics = box("Physics (applies immediately)", self.s_len, self.s_pmass, self.s_cmass, self.s_track,
                      self.s_grav, W.HBox([self.grav_presets]), self.b_physics)
        options = box("Options", self.speed, self.auto_stop)
        ckpt = box("Checkpoints (this session only)", W.HBox([self.ck_name, self.b_save]),
                   W.HBox([self.ck_list, self.b_load]))
        self.ui = W.VBox([controls, self.status, self.view, W.HBox([physics, W.VBox([options, ckpt])])])

    def _set_status(self, html):
        self.status.value = f"<div style='font-size:14px;padding:4px 2px'>{html}</div>"

    # ------------------------------------------------------------------ physics
    def _physics_changed(self, _=None):
        self.physics = Physics(self.s_len.value, self.s_pmass.value, self.s_cmass.value,
                               self.s_track.value, self.s_grav.value)
        apply_physics(self.env, self.physics)
        self.view.params = self.physics.as_dict()

    def _reset_physics(self):
        d = Physics()
        for s, v in [(self.s_len, d.pole_length), (self.s_pmass, d.pole_mass), (self.s_cmass, d.cart_mass),
                     (self.s_track, d.track_length), (self.s_grav, d.gravity)]:
            s.value = v
        self.grav_presets.value = 9.8

    # ------------------------------------------------------------------ episodes
    def _send(self, frames, label, outcome, replace):
        self._ep_counter += 1
        self.view.episode = {"id": self._ep_counter, "frames": frames, "label": label,
                             "outcome": outcome, "replace": replace}

    # --- background thread side: only records news -------------------------
    def _post(self, **news):
        with self._news_lock:
            self._news.update(news)

    def _one_training_episode(self, rewards):
        with self._lock:
            R, frames, outcome = run_episode(self.env, self.agent, train=True)
            eps, n = self.agent.epsilon, self.agent.episodes
        rewards.append(R)
        self._post(rewards=list(rewards),
                   episode=(frames, f"Training episode {n}  (ε = {eps:.2f})", outcome),
                   status=f"Training... episode <b>{n}</b>, reward <b>{R:.0f}</b>, exploration ε = "
                          f"<b>{eps:.2f}</b>, 10-episode average <b>{np.mean(rewards[-10:]):.0f}</b>")

    def _solved(self, rewards):
        if not self.auto_stop.value or len(rewards) < 5 or np.mean(rewards[-5:]) < 0.95 * MAX_STEPS:
            return False
        with self._lock:   # confirm with greedy (no exploration) episodes
            return all(run_episode(self.env, self.agent, train=False, record=False)[0] >= MAX_STEPS
                       for _ in range(3))

    def _train_loop(self, generation, rewards):
        status = None
        try:
            while not self._stop.is_set():
                self._one_training_episode(rewards)
                if self._solved(rewards):
                    status = (f"<span style='color:#2e7d32'><b>Solved</b> after {self.agent.episodes} episodes."
                              f"</span> Press <b>Evaluate</b> to watch, or change the physics.")
                    break
            else:
                status = f"Paused after episode <b>{self.agent.episodes}</b>. Press <b>Train</b> to continue."
        except Exception as e:  # make errors visible in the widget
            status = f"<span style='color:#c62828'>Error: {e!r}</span>"
        self._post(finished=generation, status=status)

    # --- main thread side: applies news to the widgets ----------------------
    def _on_msg(self, _widget, content, _buffers):
        if isinstance(content, dict) and content.get("type") == "poll":
            self._apply_news()

    def _apply_news(self):
        with self._news_lock:
            news, self._news = self._news, {}
            ep = news.pop("episode", None)
            if ep is not None and self.view.busy:
                self._news["episode"] = ep      # animation still playing: keep the newest for later
                ep = None
        if "rewards" in news:
            self.view.rewards = news["rewards"]
        if ep is not None:
            self._send(*ep, replace=False)
        if news.get("status"):
            self._set_status(news["status"])
        if news.get("finished") == self._generation:
            self.b_train.disabled, self.b_pause.disabled = False, True

    @property
    def training(self):
        return self._worker is not None and self._worker.is_alive()

    # ------------------------------------------------------------------ public actions
    def train(self):
        if self.training:
            return
        self._stop.clear()
        self._generation += 1
        self.b_train.disabled, self.b_pause.disabled = True, False
        self._set_status("Training...")
        self._worker = threading.Thread(target=self._train_loop, daemon=True,
                                        args=(self._generation, list(self.view.rewards)))
        self._worker.start()

    def pause(self, wait: bool = False):
        self._stop.set()
        if wait and self._worker is not None:
            self._worker.join()
            self._apply_news()

    def evaluate(self):
        """Play one episode with the current model and no exploration."""
        self.pause(wait=True)
        with self._lock:
            R, frames, outcome = run_episode(self.env, self.agent, train=False)
        self._send(frames, f"Evaluation (no exploration): reward {R:.0f}", outcome, replace=True)
        self._set_status(f"Evaluation: the pole stayed up for <b>{R:.0f}</b> of {MAX_STEPS} steps.")

    def reset_model(self):
        self.pause(wait=True)
        with self._lock:
            self.agent = self._new_agent()
        self.view.rewards = []
        self._set_status("Model reset to random weights.")

    # ------------------------------------------------------------------ checkpoints
    def _checkpoints(self):
        if not CHECKPOINT_DIR.exists():
            return []
        return sorted(p.stem for p in CHECKPOINT_DIR.glob("*.pt"))

    def _save(self):
        name = "".join(c for c in self.ck_name.value if c.isalnum() or c in "-_") or "model"
        CHECKPOINT_DIR.mkdir(exist_ok=True)
        with self._lock:
            torch.save({"agent": self.agent.state_dict(), "rewards": list(self.view.rewards),
                        "physics": self.physics.as_dict()}, CHECKPOINT_DIR / f"{name}.pt")
        self.ck_list.options = self._checkpoints()
        self.ck_list.value = name
        self._set_status(f"Saved checkpoint <b>{name}</b> (trained on the current physics).")

    def _load(self):
        if not self.ck_list.value:
            return
        self.pause(wait=True)
        d = torch.load(CHECKPOINT_DIR / f"{self.ck_list.value}.pt", weights_only=False)
        with self._lock:
            self.agent = self._new_agent()
            self.agent.load_state_dict(d["agent"])
            self.agent.steps = max(self.agent.steps, self.config.eps_decay_steps)  # no re-exploring from scratch
        self.view.rewards = d.get("rewards", [])
        self._set_status(f"Loaded checkpoint <b>{self.ck_list.value}</b>. Press <b>Evaluate</b> to watch it.")
