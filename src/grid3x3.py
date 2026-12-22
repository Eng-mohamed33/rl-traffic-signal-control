"""Larger network (3x3 = 9 agents) in the fast queue model: does cooperation help when there are
interior intersections with four neighbours and more spill-back?
usage: python grid3x3.py baselines | train <dqn|ppo> <coop 0|1> <seed> <episodes> | eval <name>...
"""
import os, sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import Multi_Agent_System_QueueModel as E
from Multi_Agent_System_QueueModel import TrafficGridEnv
from RL_Algorithms import DQNAgent, PPOAgent
from baselines import FixedTime, Actuated

E.SCENARIOS.update({"low": dict(ns=0.06, ew=0.06), "normal": dict(ns=0.14, ew=0.14),
                    "peak": dict(ns=0.22, ew=0.22), "unbalanced": dict(ns=0.27, ew=0.06)})
R = os.path.join(os.path.dirname(__file__), "..", "results_3x3"); os.makedirs(f"{R}/models", exist_ok=True); os.makedirs(f"{R}/logs", exist_ok=True)
N = 9; SEEDS = list(range(3000, 3010))
mk = lambda coop, seed=0: TrafficGridEnv(rows=3, cols=3, cap=12, min_phase=0, cooperative=bool(coop), seed=seed)


def train(algo, coop, seed, episodes):
    env = mk(coop, seed); scen = list(E.SCENARIOS); rng = np.random.default_rng(seed + 5)
    if algo == "dqn": ags = [DQNAgent(env.obs_dim, seed=seed * 100 + i, eps_decay_steps=int(0.6 * episodes * 120)) for i in range(N)]
    else: ags = [PPOAgent(env.obs_dim, seed=seed * 100 + i) for i in range(N)]
    log, t0 = [], time.time()
    for ep in range(episodes):
        sc = scen[ep % 4] if rng.random() < 0.5 else scen[rng.integers(4)]
        obs = env.reset(sc, seed=int(rng.integers(1e9)), jitter=0.15); done, k = False, 0
        while not done:
            acts = [a.act(o) for a, o in zip(ags, obs)]
            nobs, rew, done, _ = env.step(acts)
            for i, a in enumerate(ags):
                if algo == "dqn":
                    a.store(obs[i], acts[i], rew[i], nobs[i], False)
                    if k % 2 == 0: a.learn()
                else: a.store_reward(rew[i])
            obs = nobs; k += 1
        if algo == "ppo":
            for i, a in enumerate(ags): a.end_episode(obs[i])
            if (ep + 1) % 4 == 0:
                for a in ags: a.learn()
        m = env.metrics(); log.append(dict(episode=ep, wait=m["avg_wait_per_vehicle"], blocked=m["blocked"]))
    tag = f"{algo}_{'coop' if coop else 'indep'}_s{seed}"
    for i, a in enumerate(ags): a.save(f"{R}/models/{tag}_agent{i}.pkl")
    json.dump(dict(log=log, train_seconds=time.time() - t0), open(f"{R}/logs/{tag}.json", "w"))
    print("done", tag, f"{time.time()-t0:.0f}s", "last30 wait", round(np.mean([l["wait"] for l in log[-30:]]), 1), flush=True)


class Learned:
    def __init__(self, ags): self.ags = ags
    def reset(self): pass
    def act(self, obs): return [a.act(o, greedy=True) for a, o in zip(self.ags, obs)]


def build(name):
    if name == "fixed": return FixedTime(N), False, "Fixed-time", -1
    if name == "actuated": return Actuated(N), False, "Actuated (rule-based)", -1
    algo, kind, s = name.split("_"); coop = kind == "coop"; cls = DQNAgent if algo == "dqn" else PPOAgent
    ags = []
    for i in range(N):
        a = cls(15 if coop else 7); a.load(f"{R}/models/{name}_agent{i}.pkl"); ags.append(a)
    return Learned(ags), coop, f"{algo.upper()} ({'cooperative' if coop else 'independent'})", int(s[1:])


def evaluate(name):
    pol, coop, label, ts = build(name); rows = []
    for sc in E.SCENARIOS:
        for s in SEEDS:
            env = mk(coop, s); obs = env.reset(sc, seed=s); pol.reset(); done = False
            while not done: obs, _, done, _ = env.step(pol.act(obs))
            m = env.metrics(); m.update(scenario=sc, seed=s, method=label, train_seed=ts); rows.append(m)
    df = pd.DataFrame(rows); p = f"{R}/eval_raw.csv"; df.to_csv(p, mode="a", header=not os.path.exists(p), index=False)
    print(label, ts, df.groupby("scenario")[["avg_wait_per_vehicle"]].mean().round(1).T.to_dict("records")[0],
          "blocked", df.groupby("scenario").blocked.mean().round(0).to_dict(), flush=True)


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "train": train(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    elif c == "eval":
        for n in sys.argv[2:]: evaluate(n)
