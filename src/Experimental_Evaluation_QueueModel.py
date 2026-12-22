"""Evaluate trained agents and baselines on all scenarios with fixed evaluation seeds."""
import os, sys, json, time, glob
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from Multi_Agent_System_QueueModel import TrafficGridEnv, SCENARIOS
from RL_Algorithms import DQNAgent, PPOAgent
from baselines import FixedTime, Actuated, RandomPolicy

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")
EVAL_SEEDS = list(range(1000, 1010))


def load_agents(algo, coop, seed, obs_dim):
    cls = DQNAgent if algo == "dqn" else PPOAgent
    ags = []
    for i in range(4):
        a = cls(obs_dim)
        a.load(f"{ROOT}/models/{algo}_{'coop' if coop else 'indep'}_s{seed}_agent{i}.pkl")
        ags.append(a)
    return ags


class Learned:
    def __init__(self, agents, name):
        self.agents, self.name = agents, name

    def reset(self):
        pass

    def act(self, obs):
        return [a.act(o, greedy=True) for a, o in zip(self.agents, obs)]


def run_episode(policy, scenario, seed, coop, collect=False):
    env = TrafficGridEnv(cooperative=coop, seed=seed)
    obs = env.reset(scenario, seed=seed)
    policy.reset()
    done, ret, spent, steps, switches = False, 0.0, 0.0, 0, 0
    while not done:
        t0 = time.perf_counter(); acts = policy.act(obs); spent += time.perf_counter() - t0
        prev = env.phase.copy()
        obs, rew, done, _ = env.step(acts)
        switches += int((env.phase != prev).sum())
        ret += env.local_rew.mean(); steps += 1
    m = env.metrics()
    m.update(ret=ret, ep_len_steps=steps, decision_ms=spent / steps * 1000, switch_rate=switches / (steps * env.n_agents))
    return m


def evaluate_policy(policy, coop, scenarios=SCENARIOS, seeds=EVAL_SEEDS):
    rows = []
    for sc in scenarios:
        for s in seeds:
            m = run_episode(policy, sc, s, coop)
            m.update(scenario=sc, seed=s)
            rows.append(m)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    algo_seeds = sorted({int(os.path.basename(p).split("_s")[1].split("_")[0]) for p in glob.glob(f"{ROOT}/models/*_agent0.pkl")})
    frames = []
    # baselines (observation layout is the independent one -> coop=False)
    for P in (FixedTime, Actuated, RandomPolicy):
        pol = P(4); df = evaluate_policy(pol, False); df["method"] = pol.name; df["train_seed"] = -1; frames.append(df)
    for p in sorted(glob.glob(f"{ROOT}/models/*_agent0.pkl")):
        b = os.path.basename(p)
        algo, kind, s = b.split("_")[:3]
        seed, coop = int(s[1:]), kind == "coop"
        pol = Learned(load_agents(algo, coop, seed, 15 if coop else 7), f"{algo.upper()} ({'cooperative' if coop else 'independent'})")
        df = evaluate_policy(pol, coop); df["method"] = pol.name; df["train_seed"] = seed; frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(f"{ROOT}/eval_raw.csv", index=False)
    summ = out.groupby(["method", "scenario"])[["avg_wait_per_vehicle", "avg_queue", "throughput", "ret"]].mean().round(2)
    print(summ.to_string())
