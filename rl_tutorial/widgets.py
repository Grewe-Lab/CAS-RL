"""Small widgets shared by the stations."""
from __future__ import annotations

import pathlib

import anywidget
import traitlets

_HERE = pathlib.Path(__file__).parent


def enable_colab_widgets():
    try:
        from google.colab import output  # type: ignore
        output.enable_custom_widget_manager()
    except Exception:
        pass


class GridView(anywidget.AnyWidget):
    """SVG drawing of a gridworld. Clicks send {'type': 'click', 'cell': s}; while `playing` is
    True the browser sends {'type': 'tick'} every `interval` ms (works in Google Colab)."""
    _esm = (_HERE / "gridview.js").read_text()
    layout = traitlets.Dict({}).tag(sync=True)
    agent = traitlets.Int(-1).tag(sync=True)
    values = traitlets.Any(None).tag(sync=True)
    qvalues = traitlets.Any(None).tag(sync=True)
    labels = traitlets.Any(None).tag(sync=True)
    arrows = traitlets.Any(None).tag(sync=True)
    highlight = traitlets.Dict({}).tag(sync=True)
    path = traitlets.List([]).tag(sync=True)
    path_color = traitlets.Unicode("#2f4b7c").tag(sync=True)
    paths = traitlets.List([]).tag(sync=True)
    markers = traitlets.List([]).tag(sync=True)
    cmap = traitlets.Unicode("value").tag(sync=True)
    title = traitlets.Unicode("").tag(sync=True)
    vmin = traitlets.Any(None).tag(sync=True)
    vmax = traitlets.Any(None).tag(sync=True)
    show_values = traitlets.Bool(True).tag(sync=True)
    show_q_numbers = traitlets.Bool(False).tag(sync=True)
    show_ids = traitlets.Bool(False).tag(sync=True)
    fog = traitlets.Bool(False).tag(sync=True)
    clickable = traitlets.Bool(False).tag(sync=True)
    cell_px = traitlets.Int(80).tag(sync=True)
    playing = traitlets.Bool(False).tag(sync=True)
    interval = traitlets.Int(300).tag(sync=True)

    def __init__(self, env=None, fixed_px=None, **kw):
        super().__init__(**kw)
        self._handlers = {}
        self._fixed_px = fixed_px
        self.on_msg(self._dispatch)
        if env is not None:
            self.set_env(env)

    def set_env(self, env):
        self.layout = {"size": env.size, "walls": sorted(env.walls), "goals": sorted(env.goals),
                       "pits": sorted(env.pits), "start": env.start}
        self.cell_px = self._fixed_px or (84 if env.size <= 4 else 68 if env.size <= 5 else 56 if env.size <= 7
                                          else 40 if env.size <= 11 else 22)

    def on(self, kind, fn):
        """Register fn(cell) for 'click' or fn() for 'tick'."""
        self._handlers[kind] = fn

    def _dispatch(self, _w, content, _b):
        if not isinstance(content, dict):
            return
        fn = self._handlers.get(content.get("type"))
        if fn is None:
            return
        if content["type"] == "click":
            fn(int(content["cell"]))
        else:
            fn()


class ScenePlayer(anywidget.AnyWidget):
    """Animates a whole episode sent from Python: {'kind': 'trading' | 'car', ...}.
    `playing` starts / pauses it (the browser sets it to False at the end); increasing `reset` rewinds."""
    _esm = (_HERE / "scene.js").read_text()
    episode = traitlets.Dict({}).tag(sync=True)
    speed = traitlets.Float(1.0).tag(sync=True)
    playing = traitlets.Bool(False).tag(sync=True)
    reset = traitlets.Int(0).tag(sync=True)
    hint = traitlets.Unicode("Press Start").tag(sync=True)


def clean(values, env):
    """numpy array -> list with None on walls (JSON friendly)."""
    return [None if s in env.walls else float(values[s]) for s in range(env.n_states)]
