"""Evaluate controllers inside SUMO. Appends rows to results_sumo/eval_raw.csv.
usage: python Experimental_Evaluation.py fixed actuated random dqn_indep_s0 ppo_coop_s1 ...
"""
import os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from envs import make_env, scenarios
from RL_Algorithms import DQNAgent, PPOAgent
from baselines import FixedTime, Actuated, RandomPolicy
from Experimental_Evaluation_QueueModel import Learned

SROOT = os.path.join(os.path.dirname(__file__), "..", os.environ.get("RESULTS_DIR", "results_sumo_final"))
SEEDS = list(range(2000, 2005))


def build(name):
    if name == "fixed": return FixedTime(4), False, "Fixed-time", -1
    if name == "fixed15": return FixedTime(4, green=15), False, "Fixed-time (15 s)", -1
    if name == "actuated": return Actuated(4), False, "Actuated (rule-based)", -1
    if name == "random": return RandomPolicy(4), False, "Random", -1
    algo, kind, s = name.split("_"); coop = kind == "coop"; seed = int(s[1:])
    cls = DQNAgent if algo == "dqn" else PPOAgent
    ags = []
    for i in range(4):
        a = cls(15 if coop else 7); a.load(f"{SROOT}/models/{algo}_{kind}_s{seed}_agent{i}.pkl"); ags.append(a)
    return Learned(ags, ""), coop, f"{algo.upper()} ({'cooperative' if coop else 'independent'})", seed


def run(name):
    pol, coop, label, tseed = build(name)
    env = make_env("sumo", coop); rows = []
    for sc in scenarios("sumo"):
        for s in SEEDS:
            obs = env.reset(sc, seed=s); pol.reset(); done, ret, steps, spent, switches = False, 0.0, 0, 0.0, 0
            while not done:
                t0 = time.perf_counter(); acts = pol.act(obs); spent += time.perf_counter() - t0
                prev = env.phase.copy()
                obs, rew, done, _ = env.step(acts); ret += env.local_rew.mean(); steps += 1
                switches += int((env.phase != prev).sum())
            m = env.metrics(); m.update(ret=ret, ep_len_steps=steps, decision_ms=spent / steps * 1000, switch_rate=switches / (steps * 4),
                                         scenario=sc, seed=s, method=label, train_seed=tseed)
            rows.append(m)
    df = pd.DataFrame(rows); path = f"{SROOT}/eval_raw.csv"
    os.makedirs(SROOT, exist_ok=True)
    if os.path.exists(path):   # re-running a controller replaces its rows instead of duplicating them
        old = pd.read_csv(path)
        df_all = pd.concat([old[~((old.method == label) & (old.train_seed == tseed))], df])
    else:
        df_all = df
    df_all.to_csv(path, index=False)
    print(label, tseed, df.groupby("scenario").avg_wait_per_vehicle.mean().round(1).to_dict(), flush=True)


if __name__ == "__main__":
    for n in sys.argv[1:]: run(n)
