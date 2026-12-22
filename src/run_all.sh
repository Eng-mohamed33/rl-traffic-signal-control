#!/bin/bash
# Full reproduction: queue-model pre-training, SUMO fine-tuning, evaluation, tables, XAI.
cd "$(dirname "$0")"
set -e
for seed in 0 1 2; do for coop in 0 1; do
  python3 train.py --algo dqn --coop $coop --episodes 600 --seed $seed
  python3 train.py --algo ppo --coop $coop --episodes 1000 --seed $seed
done; done
python3 Experimental_Evaluation_QueueModel.py > ../results/eval_summary.txt
python3 RL_Comparison_Convergence.py
for seed in 0 1 2; do for coop in 0 1; do for algo in dqn ppo; do
  python3 train_sumo.py --algo $algo --coop $coop --episodes 150 --seed $seed
done; done; done
m="fixed fixed15 actuated random"
for seed in 0 1 2; do for k in indep coop; do m="$m dqn_${k}_s$seed ppo_${k}_s$seed"; done; done
python3 Experimental_Evaluation.py $m
python3 Results_Analysis.py
ENV_KIND=sumo python3 Explainable_AI.py
