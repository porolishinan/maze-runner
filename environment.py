import numpy as np

class Environment:
    def __init__(self):
        self.grid = np.array([
            [0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 0],
            [0, 1, 0, 0, 0, 0]
        ])
        self.rows = self.grid.shape[0]  #no of rows
        self.cols = self.grid.shape[1]  #no of cols

        self.start=(0, 0)
        self.goal=(5, 5)

        self.curr_pos=self.start

        self.actions = {  #movement
            0: (-1,0),
            1: (1,0),
            2: (0,-1),
            3: (0,1)
        }

        self.step_reward = -1
        self.wall_penalty = -10
        self.goal_reward = 100

    def reset(self):
        self.curr_pos = self.start
        return self.curr_pos

    def step(self, action):
        move=self.actions[action]

        new_row=self.curr_pos[0]+move[0]
        new_col=self.curr_pos[1]+move[1]

        if new_row<0 or new_row>=self.rows or new_col<0 or new_col>=self.cols or self.grid[new_row][new_col] == 1:
            reward=self.wall_penalty
        else:
            self.curr_pos=(new_row,new_col)
            reward=self.step_reward

        done=self.curr_pos==self.goal
        if done:
            reward=self.goal_reward

        return self.curr_pos,reward,done  

    def display(self):

        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                if (r,c)==self.curr_pos:
                    cell="A"
                elif (r,c)==self.start:
                    cell = "S"
                elif (r,c)==self.goal:
                    cell="G"
                elif self.grid[r][c]==1:
                    cell="#"
                else:
                    cell="."
                row.append(cell)
            print(" ".join(row))