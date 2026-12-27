from environment import Environment
from agent import QlearningAgent


maze=Environment()

agent = QlearningAgent(maze)

# Test Q-table
print("Q-table shape:", agent.q_table.shape)

# Test state indexing
position = (2, 3)
index = agent.get_index(position)

print("Position:", position)
print("Q-table index:", index)

# Test initial Q-values
print("Q-values:", agent.q_table[index])

# Test exploration
print("\nTesting exploration:")

position = (0, 0)
agent.epsilon = 1.0

action = agent.choose_action(position)

print("Randomly selected action:", action)


# Test exploitation
print("\nTesting exploitation:")

agent.epsilon = 0.0

index = agent.get_index(position)

agent.q_table[index] = [1, 4, 2, 3]

action = agent.choose_action(position)

print("Selected action:", action)
print("Expected action: 1")

# Test Q-learning update
print("\nTesting Q-value update:")

state = (0, 0)
action = 3
reward = -1
next_state = (0, 1)
done = False

state_index = agent.get_index(state)
next_index = agent.get_index(next_state)

# Set known Q-values for testing
agent.q_table[state_index][action] = 2
agent.q_table[next_index] = [1, 4, 2, 3]

print("Q-value before update:", agent.q_table[state_index][action])

agent.update_q_value(state, action, reward, next_state, done)

print("Q-value after update:", agent.q_table[state_index][action])

# Test terminal state update
print("\nTesting terminal state update:")

state = (5, 4)
action = 3
reward = 100
next_state = (5, 5)
done = True

state_index = agent.get_index(state)

agent.q_table[state_index][action] = 2

agent.update_q_value(state, action, reward, next_state, done)

print("Updated Q-value:", agent.q_table[state_index][action])


# Test epsilon decay
print("\nTesting epsilon decay:")

agent.epsilon = 1.0

print("Before decay:", agent.epsilon)

agent.decay_epsilon()

print("After decay:", agent.epsilon)

agent.epsilon = 0.01

agent.decay_epsilon()

print("Minimum epsilon:", agent.epsilon)