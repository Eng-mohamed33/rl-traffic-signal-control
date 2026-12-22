"""Fine-tune DQN / PPO agents inside SUMO (warm start from the agents pre-trained on the fast queue model).
usage: python train_sumo.py --algo dqn --coop 0 --episodes 100 --seed 0 [--scratch]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from envs import make_env, scenarios
from RL_Algorithms import DQNAgent, PPOAgent

HERE = os.path.dirname(__file__)
QROOT = os.path.join(HERE, "..", "results")          # pre-trained queue-model agents
SROOT = os.path.join(HERE, "..", "results_sumo")     # SUMO agents (set by --reward below)


def tag(algo, coop, seed):
    return f"{algo}_{'coop' if coop else 'indep'}_s{seed}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="dqn"); ap.add_argument("--coop", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scratch", action="store_true"); ap.add_argument("--reward", default="v2")
    a = ap.parse_args()
    global SROOT
    SROOT = os.path.join(HERE, "..", "results_sumo_final")
    os.makedirs(f"{SROOT}/models", exist_ok=True); os.makedirs(f"{SROOT}/logs", exist_ok=True)
    env = make_env("sumo", bool(a.coop), a.seed, a.reward); n = env.n_agents; scen = list(scenarios("sumo"))
    t = tag(a.algo, a.coop, a.seed)
    if a.algo == "dqn":
        eps0 = 1.0 if a.scratch else 0.3
        agents = [DQNAgent(env.obs_dim, seed=a.seed * 100 + i, eps_start=eps0, eps_decay_steps=int(0.5 * a.episodes * 120)) for i in range(n)]
    else:
        agents = [PPOAgent(env.obs_dim, seed=a.seed * 100 + i) for i in range(n)]
    if not a.scratch:
        for i, ag in enumerate(agents):
            ag.load(f"{QROOT}/models/{t}_agent{i}.pkl")
    rng = np.random.default_rng(a.seed + 777)
    log, t0 = [], time.time()
    for ep in range(a.episodes):
        sc = scen[ep % len(scen)]
        obs = env.reset(sc, seed=int(rng.integers(1e9)), jitter=0.1)
        done, ret, k = False, np.zeros(n), 0
        while not done:
            acts = [ag.act(o) for ag, o in zip(agents, obs)]
            nobs, rew, done, _ = env.step(acts)
            for i, ag in enumerate(agents):
                if a.algo == "dqn":
                    ag.store(obs[i], acts[i], rew[i], nobs[i], False)
                    if k % 2 == 0: ag.learn()
                else:
                    ag.store_reward(rew[i])
            ret += rew; obs = nobs; k += 1
        if a.algo == "ppo":
            for i, ag in enumerate(agents): ag.end_episode(obs[i])
            if (ep + 1) % 4 == 0:
                for ag in agents: ag.learn()
        m = env.metrics()
        log.append(dict(episode=ep, scenario=sc, ret=float(ret.mean()), wait=m["avg_wait_per_vehicle"], queue=m["avg_queue"],
                        throughput=m["throughput"], time=time.time() - t0))
        if (ep + 1) % 10 == 0:
            print(f"[sumo {t}] ep {ep+1}/{a.episodes} wait {np.mean([x['wait'] for x in log[-10:]]):.1f}s ({time.time()-t0:.0f}s)", flush=True)
    for i, ag in enumerate(agents): ag.save(f"{SROOT}/models/{t}_agent{i}.pkl")
    json.dump(dict(log=log, train_seconds=time.time() - t0), open(f"{SROOT}/logs/{t}.json", "w"))
    print("done", t, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
