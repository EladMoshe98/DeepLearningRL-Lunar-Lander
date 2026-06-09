# HW4 — Deep Reinforcement Learning: Lunar Lander

**Course:** Reinforcement Learning — IE University Madrid
**Program:** MCSBT
**Author:** Elad Moshe

---

## Overview

This project implements and compares three deep reinforcement learning algorithms on the OpenAI Gymnasium `LunarLander-v3` discrete environment:

| Notebook | Algorithm | Description |
|---|---|---|
| 01 | **DQN** | Off-policy, experience replay, hard target network update every N steps |
| 02 | **DDQN** | Double DQN — decoupled action selection/evaluation to reduce Q-overestimation |
| 03 | **PPO** | On-policy actor-critic with clipped surrogate objective and GAE |
| 04 | **Comparison** | Cross-algorithm analysis, sample efficiency, discussion |

All agents use the same early-stopping rule: training halts once the 100-episode rolling mean stays ≥ 200 for 50 consecutive episodes.

---

## Results Summary

| Algorithm | Total Episodes | Converged @ | Mean Test Reward | Std | Solve Rate |
|---|---|---|---|---|---|
| **PPO** | 614 | 528 | **258.7** | **20.5** | **20/20 (100%)** |
| DQN | 817 | 768 | 231.0 | 37.6 | 17/20 (85%) |
| DDQN | 710 | 648 | 144.7 | 136.8 | 12/20 (60%) |

**PPO wins on every metric:** fastest convergence, highest mean reward, and perfect solve rate.

---

## Key Findings

- **Sample efficiency:** PPO converges ~240 episodes before DQN despite being on-policy (discards all experience after each rollout)
- **Stability:** PPO (std 20.5) >> DQN (std 37.6) >> DDQN (std 136.8)
- **DDQN vs DQN:** With equal stopping criteria, DDQN converges faster but produces a more fragile policy — early stopping may not give the decoupled target enough time to stabilise the value estimates
- **PPO tuning note:** A single shared optimizer (lr=3e-4) caused a hovering failure mode (episode lengths spiking to 800–1000 steps). Splitting into separate actor (lr=3e-4) and critic (lr=1e-3) optimizers resolved it

---

## Repository Structure

```
├── HW4 - 01 DQN Lunar Lender.ipynb       # DQN implementation & training
├── HW4 - 02 DDQN Lunar Lender.ipynb      # DDQN implementation & training
├── HW4 - 03 PPO Lunar Lender.ipynb       # PPO implementation & training
├── HW4 - 04 Comparison.ipynb             # Cross-algorithm comparison & discussion
├── logs/
│   ├── dqn_log.json                      # DQN training history & test rewards
│   ├── ddqn_log.json                     # DDQN training history & test rewards
│   └── ppo_log.json                      # PPO training history & test rewards
└── figures/
    ├── comparison_*.png / gif            # Comparison plots and landing GIFs
    ├── dqn_*.png / gif                   # DQN training curves & landing animation
    ├── ddqn_*.png / gif                  # DDQN training curves & landing animation
    └── ppo_*.png / gif                   # PPO training curves & landing animation
```

---

## Setup

```bash
pip install torch numpy matplotlib "gymnasium[box2d]" session_info
```

Run notebooks in order: **01 → 02 → 03 → 04**

---

## AI Usage Disclaimer

AI assistance (Claude, Anthropic) was used for drafting markdown explanations, structuring plotting code, and debugging the training pipeline. Modelling decisions and result interpretation are the author's own.
