# Maze Runner

## Overview:
  Maze Runner is a Reinforcement learning project in which an AI agent learns to navigate a grid-based maze using the Q-Learning algorithm.

## Features

- Grid-based maze with a starting point, target and obstacles.
- Wall and boundary collision handling.
- Reward-based learning.
- Tabular Q-Learning algorithm.
- Epsilon-greedy exploration strategy.
- Training over multiple episodes.
- Visualisation of episode rewards, steps and success rate.
- Pygame animation of the agent's navigation.
- Before-training and after-training demonstrations.
- Experiments with different reward structures and hyperparameters.

## Technologies Used:
- Python
- NumPy
- Matplotlib
- Pygame

## Installation:

#### 1. Clone the repo
```bash
git clone git@github.com:porolishinan/maze-runner.git
cd maze-runner
```
#### 2. Virtual environment setup
```bash
python3 -m venv .venv
source .venv/bin/activate
```
#### 3. Train the agent

```bash
python train.py
```
#### 4. Run experiments

```bash
python experiments.py
```
This runs six experimental configurations, with five independent training runs for each configuration.
The results are compared using training success rate, evaluation success rate and evaluation steps.

## Q-Learning Parameters

The default hyperparameters are:

| Parameter | Value |
|---|---:|
| Learning rate | 0.1 |
| Discount factor | 0.99 |
| Initial exploration rate | 1.0 |
| Minimum exploration rate | 0.01 |
| Exploration decay | 0.995 |

The reward system uses:

| Event | Reward |
|---|---:|
| Valid movement | -1 |
| Wall collision | -10 |
| Reaching the goal | +100 |

These values can be modified to experiment with different learning configurations.

## Evaluation and Experimentation

The trained agent is evaluated with exploration disabled.

Experiments examine how different reward structures and hyperparameters affect training performance and navigation.
