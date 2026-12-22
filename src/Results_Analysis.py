"""Tables + figures for the SUMO experiments."""
import os, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(__file__), "..", os.environ.get("RESULTS_DIR", "results_sumo_final")); F = f"{R}/figures"; os.makedirs(F, exist_ok=True)
SC = ["low", "normal", "peak", "unbalanced"]
ORDER = ["Fixed-time", "Fixed-time (15 s)", "Actuated (rule-based)", "Random", "DQN (independent)", "DQN (cooperative)", "PPO (independent)", "PPO (cooperative)"]
COL = dict(zip(ORDER, ["#777", "#aaa", "#ccc", "#e6e6e6", "#1f77b4", "#6baed6", "#d62728", "#fc9272"]))
d = pd.read_csv(f"{R}/eval_raw.csv")
pr = d.groupby(["method", "train_seed", "scenario"]).mean(numeric_only=True).reset_index()
def table(col, fmt="{:.1f}", sd=False):
    rows = []
    for m in ORDER:
        r = {"Method": m}
        for s in SC:
            x = pr[(pr.method == m) & (pr.scenario == s)][col]
            r[s] = fmt.format(x.mean()) + (f" ± {x.std():.1f}" if sd and len(x) > 1 else "")
        r["Average"] = fmt.format(pr[pr.method == m].groupby("scenario")[col].mean().mean())
        rows.append(r)
    return pd.DataFrame(rows)
T = {"wait": table("avg_wait_per_vehicle", sd=True), "throughput": table("throughput", "{:.0f}"),
     "travel_time": table("avg_travel_time"), "switch_rate": table("switch_rate", "{:.2f}"), "decision_ms": table("decision_ms", "{:.3f}"), "reward": table("ret", "{:.0f}")}
for k, v in T.items(): v.to_csv(f"{R}/table_{k}.csv", index=False); print(k); print(v.to_string(index=False))
# figure: 3 panels
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); w = 0.1
for a, (col, ttl, better) in zip(ax, [("avg_wait_per_vehicle", "Avg waiting time per vehicle (s)", "lower"), ("avg_travel_time", "Avg travel time (s)", "lower"), ("throughput", "Throughput (vehicles served)", "higher")]):
    for i, m in enumerate(ORDER):
        v = [pr[(pr.method == m) & (pr.scenario == s)][col].mean() for s in SC]
        a.bar(np.arange(4) + (i - 3.5) * w, v, w, label=m, color=COL[m])
    a.set_xticks(range(4)); a.set_xticklabels(SC); a.set_title(f"{ttl} - {better} is better", fontsize=10)
ax[0].legend(fontsize=6, ncol=2); fig.suptitle("SUMO results (600 s episodes, mean over trained policies and test episodes)")
fig.tight_layout(); fig.savefig(f"{F}/fig_sumo_comparison.png", dpi=140); plt.close(fig)
# convergence of fine-tuning
fig, ax = plt.subplots(figsize=(7, 3.8)); rows = []
for p in sorted(glob.glob(f"{R}/logs/*.json")):
    t = os.path.basename(p)[:-5]; algo, kind, s = t.split("_")
    L = json.load(open(p)); w_ = pd.Series([e["wait"] for e in L["log"]]).rolling(15, min_periods=1).mean()
    ax.plot(w_, label=t, alpha=.8, ls="-" if algo == "dqn" else "--")
    rows.append(dict(run=t, first10=round(np.mean([e["wait"] for e in L["log"][:10]]), 1), last10=round(np.mean([e["wait"] for e in L["log"][-10:]]), 1), train_seconds=round(L["train_seconds"])))
ax.set_xlabel("SUMO fine-tuning episode"); ax.set_ylabel("avg waiting time (s), 15-ep moving avg"); ax.legend(fontsize=6, ncol=2)
fig.tight_layout(); fig.savefig(f"{F}/fig_sumo_convergence.png", dpi=140); plt.close(fig)
c = pd.DataFrame(rows); c.to_csv(f"{R}/table_convergence.csv", index=False); print(c.to_string(index=False))
