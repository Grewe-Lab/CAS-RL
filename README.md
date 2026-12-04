# CAS RL tutorial

Interactive Reinforcement Learning tutorial for the CAS ETH AIT course (Module 4).

**Students:** open `RL_tutorial.ipynb` in Google Colab
(File → Open notebook → GitHub → `Grewe-Lab/CAS-RL`) and run the *Setup* cell. No coding is needed.

## What is in the repository

| Path | Contents |
|---|---|
| `RL_tutorial.ipynb` | The notebook: six stations that follow the blackboard session and the lecture notes |
| `rl_tutorial/gridworld.py` | Gridworlds (Grid 1 = lecture notes, Grids 2–4 = last year's grids), value computations, tabular Q-learning |
| `rl_tutorial/arenas.py` | Large arena, two-treasures arena, maze, coin loop (reward hacking) |
| `rl_tutorial/worlds.py` | Simulated stock trading, elevator and self-driving car, with their policies |
| `rl_tutorial/gallery.py`, `scene.js` | Station 2: the environment gallery and the elevator/car animation |
| `rl_tutorial/cartpole_core.py` | CartPole with adjustable physics, DQN agent |
| `rl_tutorial/cartpole_lab.py`, `cartpole_view.js` | Interactive CartPole training widget |
| `rl_tutorial/stations.py` | One function per notebook station |
| `rl_tutorial/widgets.py`, `gridview.js`, `ui.py` | Grid drawing widget and shared UI helpers |
| `figures/` | Diagrams used in the notebook (PNG, with their LaTeX/TikZ sources) |

## Notes for TAs

* Built for Google Colab. The widgets also work in JupyterLab.
* Training runs on the CPU; no GPU is needed. CartPole is usually solved in 1–3 minutes.
* Colab only delivers widget updates that answer a message from the browser, so the widgets poll Python a few
  times per second instead of being updated from background threads.
* The figures are embedded in the notebook. To change one, edit the `.tex` file in `figures/`, compile it with
  `pdflatex`, convert to PNG (`pdftoppm -png -r 200 -singlefile file.pdf file`) and re-embed it.
