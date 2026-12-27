import numpy as np

class QlearningAgent:
    def __init__(self,environment,learning_rate=0.1,discount_factor=0.99,epsilon=1.0,epsilon_min=0.01,epsilon_decay=0.995):
        self.env=environment

        #initialization
        self.q_table=np.zeros((self.env.rows*self.env.cols,len(self.env.actions)))

        #learning parameters
        self.learning_rate=learning_rate
        self.discount_factor=discount_factor
        self.epsilon=epsilon

        #exploration parameters
        self.epsilon_min=epsilon_min
        self.epsilon_decay=epsilon_decay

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

    def update_q_value(self,state,action,reward,next_state,done):

        state_index=self.get_index(state)
        next_state_index=self.get_index(next_state)

        current_q=self.q_table[state_index][action]

        if done:
            target=reward
        else:
            target=reward+self.discount_factor*np.max(self.q_table[next_state_index])

        self.q_table[state_index][action] = current_q + self.learning_rate * (
            target - current_q
        )

    def decay_epsilon(self):
        if self.epsilon>self.epsilon_min:
            self.epsilon*=self.epsilon_decay
            self.epsilon=max(self.epsilon,self.epsilon_min)

    

