"""Train independent / cooperative DQN and PPO agents on the traffic grid.
usage: python train.py --algo dqn --coop 0 --episodes 200 --seed 0
"""
import argparse, json, os, pickle, time, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from Multi_Agent_System_QueueModel import TrafficGridEnv, SCENARIOS
from RL_Algorithms import DQNAgent, PPOAgent

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")


def tag(algo, coop, seed):
    return f"{algo}_{'coop' if coop else 'indep'}_s{seed}"


def train(algo, coop, episodes, seed, verbose=True):
    env = TrafficGridEnv(cooperative=bool(coop), seed=seed)
    n = env.n_agents
    scen = list(SCENARIOS)
    if algo == "dqn":
        agents = [DQNAgent(env.obs_dim, seed=seed * 100 + i, eps_decay_steps=int(0.6 * episodes * 120)) for i in range(n)]
    else:
        agents = [PPOAgent(env.obs_dim, seed=seed * 100 + i) for i in range(n)]
    rng = np.random.default_rng(seed + 12345)
    log = []
    t0 = time.time()
    for ep in range(episodes):
        sc = scen[ep % len(scen)] if rng.random() < 0.5 else scen[rng.integers(len(scen))]
        obs = env.reset(sc, seed=int(rng.integers(1e9)), jitter=0.15)
        done, ep_ret, k = False, np.zeros(n), 0
        while not done:
            acts = [ag.act(o) for ag, o in zip(agents, obs)]
            nobs, rew, done, _ = env.step(acts)
            for i, ag in enumerate(agents):
                if algo == "dqn":
                    ag.store(obs[i], acts[i], rew[i], nobs[i], False)   # time-limit, not true terminal
                    if k % 2 == 0:
                        ag.learn()
                else:
                    ag.store_reward(rew[i])
            ep_ret += rew; obs = nobs; k += 1
        if algo == "ppo":
            for i, ag in enumerate(agents):
                ag.end_episode(obs[i])
            if (ep + 1) % 4 == 0:
                for ag in agents:
                    ag.learn()
        m = env.metrics()
        log.append(dict(episode=ep, scenario=sc, ret=float(ep_ret.mean()), wait=m["avg_wait_per_vehicle"],
                        queue=m["avg_queue"], throughput=m["throughput"], time=time.time() - t0))
        if verbose and (ep + 1) % 20 == 0:
            r = np.mean([x["ret"] for x in log[-20:]]); w = np.mean([x["wait"] for x in log[-20:]])
            print(f"[{tag(algo, coop, seed)}] ep {ep+1}/{episodes}  return {r:.1f}  wait {w:.1f}s  ({time.time()-t0:.0f}s)", flush=True)
    return agents, log, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="dqn"); ap.add_argument("--coop", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=200); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    agents, log, secs = train(a.algo, a.coop, a.episodes, a.seed)
    os.makedirs(f"{ROOT}/models", exist_ok=True); os.makedirs(f"{ROOT}/logs", exist_ok=True)
    t = tag(a.algo, a.coop, a.seed)
    for i, ag in enumerate(agents):
        ag.save(f"{ROOT}/models/{t}_agent{i}.pkl")
    json.dump(dict(log=log, train_seconds=secs), open(f"{ROOT}/logs/{t}.json", "w"))
    print("done", t, f"{secs:.0f}s")
