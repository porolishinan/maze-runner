# Maze Runner: Training an AI Agent using Q-Learning

## 1. Introduction

Maze Runner is a Reinforcement Learning project that demonstrates how an AI agent can learn to navigate a maze through repeated interaction with its environment.

The agent starts at a designated position and attempts to reach a target while avoiding obstacles.

The agent learns an effective navigation strategy using the Q-Learning algorithm.

The agent receives rewards and penalties based on its actions and gradually improves its decisions through repeated training.

## 2. Objectives

The main objectives of this project are:

- Build a grid-based maze environment.
- Define states, actions and rewards.
- Implement the Q-Learning algorithm.
- Use epsilon-greedy exploration.
- Train the agent through repeated episodes.
- Visualize the agent's learning process and navigation.
- Evaluate the trained agent.
- Experiment with different reward structures and
  hyperparameters.
- Analyse the experimental results.

## 3. Technologies Used

Python - Core implementation
NumPy - Maze representation and Q-table
Matplotlib - training graphs
Pygame - Maze animation

## 4. Maze Environment

The maze environment is represented as a 6 × 6 grid using a NumPy two-dimensional array.

Each cell is represented by an integer:
- 0 represents an empty cell.
- 1 represents a wall or obstacle.

### 4.1 State Representation

The state represents the current position of the agent
inside the maze.

It is represented as a tuple:

(row, column)

For Q-table indexing, each position is converted into a single integer using:
State Index = row × number of columns + column

### 4.2 Available Actions

The agent can perform four possible actions:

| Action | Movement |
|--------|----------|
| 0 | Up |
| 1 | Down |
| 2 | Left |
| 3 | Right |

Each action changes the agent's row or column.

The environment checks whether the destination is within the maze boundaries and is not an obstacle.

Invalid movements are rejected, and the agent remains at its previous position.

### 4.3 Reward System

The environment provides rewards and penalties to guide the agent's learning.

| Situation | Reward |
|-----------|--------|
| Valid movement | -1 |
| Collision with wall or boundary | -10 |
| Reaching the target | +100 |

A small negative reward for every valid movement encourages the agent to find shorter paths.

A penalty is given for attempting invalid movements, while a large positive reward encourages reaching the target.

The reward values are configurable to support experiments with different reward structures.

## 5. Q-Learning Algorithm

Q-Learning is a model-free Reinforcement Learning algorithm that enables an agent to learn which actions are best in different states.

### 5.1 Q-Table

The agent uses a Q-table to store the estimated value of performing each action in a particular state.

Our maze has 36 grid positions and four possible actions.

Therefore, the Q-table has dimensions:
36 × 4

Each row represents a maze position, while each column represents one of the four actions.

Initially, all Q-values are initialized to zero. As the agent interacts with the environment, these values are updated using the Q-Learning algorithm.

### 5.2 Exploration and Exploitation

The agent uses an epsilon-greedy strategy to select actions.

There are two possible decisions:

- Exploration: Select a random action to discover potentially better paths.
- Exploitation: Select the action with the highest estimated Q-value.

The exploration probability is controlled by epsilon (ε).

Initially, epsilon is set to 1.0, meaning the agent explores completely.

Epsilon gradually decreases during training, allowing the agent to increasingly exploit its learned knowledge.

### 5.3 Q-Learning Update Equation

The Q-Learning algorithm updates the Q-value using:

Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]

Where:

- Q(s,a): Current Q-value for the state-action pair.
- α: Learning rate.
- r: Immediate reward received.
- γ: Discount factor.
- s': Next state.
- max Q(s',a'): Highest estimated future Q-value.

The learning rate controls how much new information affects the existing Q-value.

The discount factor determines the importance of future rewards.

When the agent reaches the target, the update uses only the immediate reward because the episode has ended.

### 5.4 Training Process

The agent is trained over 1000 episodes.

At the beginning of each episode, the environment is reset and the agent returns to the starting position.

During each episode:

1. The agent observes its current state.
2. It selects an action using epsilon-greedy.
3. The environment executes the action.
4. The environment returns the next state, reward
   and termination status.
5. The agent updates its Q-table.
6. The process continues until the target is reached
   or the maximum step limit is reached.

Epsilon is reduced after every episode.

Through repeated interaction, the agent gradually learns an effective path from the start to the target.

## 6. Hyperparameter Configuration
The baseline training configuration used the following parameters:

| Parameter | Value |
|---|---:|
| Learning rate (α) | 0.1 |
| Discount factor (γ) | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.01 |
| Epsilon decay | 0.995 |
| Training episodes | 1,000 |
| Maximum steps per episode | 100 |

These values allow initial exploration followed by gradual exploitation of learned Q-values. All parameters are configurable for experimentation.

## 7. Visualization

Matplotlib and Pygame were used to demonstrate the agent's learning and navigation.

### 7.1 Training Graphs

Three graphs were generated:

- **Episode Rewards:** Shows how the total reward changes during training. Rewards generally increase as the agent learns.
- **Steps per Episode:** Shows the number of movements taken in each episode. Successful navigation generally requires fewer steps as learning progresses.
- **Success Rate:** Shows the cumulative percentage of episodes in which the agent reaches the target.

### 7.2 Pygame Animation

Pygame displays the maze, obstacles, starting position, target and agent. A yellow trail shows the agent's travelled path.

The visualization also demonstrates the difference between an untrained agent performing random movements and a trained agent following its learned path.

## 8. Evaluation and Experimental Results

### 8.1 Baseline Evaluation

In the initial baseline training run, the agent reached the target in 983 out of 1,000 episodes, achieving a 98.3% training success rate.

After training, exploration was disabled. The agent successfully reached the target in 10 steps.

The total reward was calculated as:

- Nine ordinary movements: 9 × (-1) = -9.
- Reaching the target: +100.
- Total reward: **91**.

Ten steps is the minimum possible because the target is five rows down and five columns to the right of the start.

### 8.2 Experimental Methodology

Six configurations were tested, with five independent training runs per configuration. Each run contained 1,000 episodes.

The baseline values were:

- Step reward: -1
- Wall penalty: -10
- Goal reward: +100
- Learning rate: 0.1
- Discount factor: 0.99
- Epsilon decay: 0.995

Each additional configuration changed one parameter while keeping the others at their baseline values.

### 8.3 Experimental Results

| Experiment | Average Training Success | Evaluation Success | Average Steps |
|---|---:|---:|---:|
| Baseline | 98.30% | 100% | 10 |
| Higher Step Penalty | 98.40% | 100% | 10 |
| Higher Wall Penalty | 98.44% | 100% | 10 |
| Higher Learning Rate | 98.26% | 100% | 10 |
| Lower Discount Factor | 98.42% | 100% | 10 |
| Faster Epsilon Decay | 99.26% | 100% | 10 |

### 8.4 Observations

- Increasing the step penalty produced a 98.40% average training success rate.
- Increasing the wall penalty produced a 98.44% average success rate.
- A higher learning rate of 0.2 produced 98.26%.
- A lower discount factor of 0.9 produced 98.42%.
- Faster epsilon decay of 0.99 achieved the highest observed average success rate of 99.26%.

All six configurations achieved 100% evaluation success and found paths averaging 10 steps.

Faster epsilon decay performed best in these experiments, although the small differences do not establish that it is universally superior.

## 9. Limitations

1. **Small environment:** The agent was tested on a fixed 6 × 6 maze, not larger or more complex environments.
2. **Tabular representation:** Q-tables become less practical as the state space grows.
3. **Limited generalization:** The agent learns the given maze and has not been tested on different maze layouts.
4. **Randomness:** Results can vary between training runs. Five runs per configuration provide useful comparisons but limited statistical evidence.
5. **Limited experimentation:** Only selected reward structures and hyperparameter values were tested.

## 10. Conclusion

This project successfully demonstrates how an agent can learn maze navigation through Q-Learning without being given a predefined path.

The implementation includes a grid-based environment, Q-table, epsilon-greedy action selection, reward-based learning and repeated training episodes.

Matplotlib and Pygame were used to visualize learning progress and agent navigation.

Across six experimental configurations, every trained agent successfully reached the target during evaluation, finding an optimal 10-step path. The highest observed average training success rate was 99.26%, achieved with faster epsilon decay.
