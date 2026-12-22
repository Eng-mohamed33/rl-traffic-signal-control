"""Demonstration: runs trained agents live in the simulator, prints every agent's decision and
the XAI explanation, and (optionally) saves an animated GIF comparing fixed-time vs RL control.

    python Final_System.py                       # console demo (DQN cooperative, peak traffic)
    python Final_System.py --algo ppo --coop 0 --scenario unbalanced --gif
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from envs import make_env
from baselines import FixedTime
from Explainable_AI import sentence, load_agents, ROOT, KIND   # KIND: set ENV_KIND=sumo to run inside SUMO
import shap

def rollout_frames(env, policy_fn, scenario, seed):
    obs = env.reset(scenario, seed=seed); frames, done = [], False
    while not done:
        frames.append(dict(q=[env.local_queue(a).copy() for a in range(env.n_agents)], ph=env.phase.copy(), t=env.t, wait=env.wait_sec))
        obs, _, done, _ = env.step(policy_fn(obs))
    return frames

def draw(ax, fr, title, R=2, C=2):
    ax.clear(); ax.set_xlim(-0.6, C - 0.4); ax.set_ylim(-(R - 0.4), 0.6); ax.axis("off")
    ax.set_title(f"{title}\nt={fr['t']}s   total waiting={fr['wait']:.0f} veh·s", fontsize=9)
    import matplotlib.patches as mp
    out = {0: (0, -1), 1: (-1, 0), 2: (0, 1), 3: (1, 0)}   # vehicles travelling in dir d wait on this side
    for a in range(R * C):
        r, c = divmod(a, C); x, y = c, -r
        ax.add_patch(mp.Rectangle((x - .1, y - .1), .2, .2, color="#444"))
        ax.add_patch(mp.Circle((x, y), .05, color="#2ca02c" if fr["ph"][a] == 0 else "#ff7f0e", zorder=3))
        for d in range(4):
            ox, oy = out[d]; L = min(fr["q"][a][d], 30) / 30 * 0.4
            ax.plot([x + ox * .1, x + ox * (.1 + L)], [y + oy * .1, y + oy * (.1 + L)], lw=6,
                    color="#d62728", solid_capstyle="butt")
    ax.text(0.5, -1.45, "green dot = NS green, orange dot = EW green; red bars = queue length", ha="center", fontsize=7)

def make_gif(algo, coop, scenario, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    env = make_env(KIND, coop); agents = load_agents(algo, coop, 0, env.obs_dim)
    fixed = FixedTime(4); fixed.reset()
    f1 = rollout_frames(make_env(KIND, False), lambda o: fixed.act(o), scenario, 7)
    f2 = rollout_frames(env, lambda o: [a.act(x, greedy=True) for a, x in zip(agents, o)], scenario, 7)
    fig, axs = plt.subplots(1, 2, figsize=(8, 4.4))
    def upd(i):
        draw(axs[0], f1[i], "Fixed-time (30 s cycle)"); draw(axs[1], f2[i], f"{algo.upper()} agents ({'coop' if coop else 'indep'})")
    FuncAnimation(fig, upd, frames=range(0, len(f1)), interval=120).save(path, writer=PillowWriter(fps=8))
    print("saved", path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="dqn"); ap.add_argument("--coop", type=int, default=1)
    ap.add_argument("--scenario", default="peak"); ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--skip", type=int, default=30, help="decision steps to run silently first so traffic has built up")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--gui", action="store_true", help="show the run in the SUMO window (needs ENV_KIND=sumo and a display)")
    ap.add_argument("--delay", type=int, default=60, help="GUI delay in ms per simulated second")
    a = ap.parse_args()
    env = make_env(KIND, bool(a.coop), 3); names = env.feature_names()
    agents = load_agents(a.algo, bool(a.coop), 0, env.obs_dim)
    print(f"DEMO [{KIND} environment]: {a.algo.upper()} {'cooperative' if a.coop else 'independent'} agents, {a.scenario} traffic, {len(agents)} agents (one per intersection)")
    obs = env.reset(a.scenario, seed=3)
    # small SHAP explainer for agent 0 (background = states visited by a short warm-up, always headless)
    bgX = []; o = obs
    for _ in range(40):
        o, _, _, _ = env.step([ag.act(x, greedy=True) for ag, x in zip(agents, o)]); bgX.append(o[0])
    explain = shap.KernelExplainer(lambda X: (lambda s: s[:, 1] - s[:, 0])(agents[0].action_scores(X)), np.array(bgX))
    if hasattr(env, "close"): env.close()
    if a.gui:
        if KIND != "sumo": sys.exit("--gui needs the SUMO environment:  ENV_KIND=sumo python Final_System.py --gui ...")
        os.environ["SUMO_GUI"] = "1"; os.environ["SUMO_GUI_DELAY"] = str(a.delay)
        env = make_env(KIND, bool(a.coop), 3)             # same agents, now drawn in the SUMO window
        a.skip, a.steps, a.gif = 0, env.horizon // env.dt, False
        print("Opening the SUMO window: the simulation starts automatically and runs one 600 s episode.")
    obs = env.reset(a.scenario, seed=3)
    for _ in range(a.skip):
        obs, _, _, _ = env.step([ag.act(x, greedy=True) for ag, x in zip(agents, obs)])
    for k in range(a.steps):
        acts = [ag.act(x, greedy=True) for ag, x in zip(agents, obs)]
        print(f"\n[t={env.t:3d}s] queues(veh) " + " | ".join(f"I{i}:{np.round(env.local_queue(i)).astype(int).tolist()}" for i in range(4)))
        held = [x != env.phase[i] and env.time_in_phase[i] < env.min_phase for i, x in enumerate(acts)]
        print("          decisions: " + ", ".join(f"I{i}->{'EW' if x else 'NS'}" + (" (held: minimum phase)" if held[i] else "") for i, x in enumerate(acts)))
        sv = explain.shap_values(obs[0][None], nsamples=150, silent=True)[0]
        print("          why (agent I0): " + sentence(obs[0], acts[0], sv, names))
        obs, rew, done, _ = env.step(acts)
    m = env.metrics(); print("\nmetrics after demo window:", {k: round(v, 2) for k, v in m.items()})
    if a.gif:
        make_gif(a.algo, bool(a.coop), a.scenario, f"{ROOT}/figures/demo_{KIND}_{a.algo}_{a.scenario}.gif")
    if hasattr(env, "close"): env.close()
