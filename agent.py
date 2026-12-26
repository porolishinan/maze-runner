import numpy as np

class QlearningAgent:
    def __init__(self,environment):
        self.env=environment

        #initialization
        self.q_table=np.zeros((self.env.rows*self.env.cols,len(self.env.actions)))

        #learning parameters
        self.learning_rate=0.1
        self.discount_factor=0.99
        self.epsilon=1.0

        #exploration parameters
        self.epsilon_min=0.01
        self.epsilon_decay=0.995

    def get_index(self,position):
        row,col=position
        return row*self.env.cols+col

    def choose_action(self,position):
        state_index=self.get_index(position)
        if np.random.random()<self.epsilon:
            action=np.random.choice(list(self.env.actions.keys()))
        else:
            action=np.argmax(self.q_table[state_index])
        return action

    def update_q_value(self, state, action, reward, next_state, done):

        state_index = self.get_index(state)
        next_state_index = self.get_index(next_state)

        current_q = self.q_table[state_index][action]

        if done:
            target = reward
        else:
            target = reward + self.discount_factor * np.max(
                self.q_table[next_state_index]
            )

        self.q_table[state_index][action] = current_q + self.learning_rate * (
            target - current_q
        )

