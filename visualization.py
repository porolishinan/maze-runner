import numpy as np
import matplotlib.pyplot as plt
import os
import pygame

 
def plot_rewards(episode_rewards):

    os.makedirs("results",exist_ok=True)

    plt.figure(figsize=(10,5)) #rewards
    plt.plot(episode_rewards)
    plt.xlabel("episode")
    plt.ylabel("total Reward")
    plt.title("rewards per episode")

    plt.grid(True)#enable grid lines

    plt.savefig("results/episode_rewards.png")

    plt.show()

def plot_steps(episode_steps):

    plt.figure(figsize=(10,5))
    plt.plot(episode_steps)
    plt.xlabel("episode")
    plt.ylabel("steps Taken")
    plt.title("steps per episode")

    plt.grid(True)

    plt.savefig("results/episode_steps.png")

    plt.show()

def plot_success_rate(success_history):

    success_rate=(np.cumsum(success_history)/np.arange(1,len(success_history)+1))*100 #cumulative success rate

    plt.figure(figsize=(10,5))
    plt.plot(success_rate)
    plt.xlabel("episode")
    plt.ylabel("success rate (%)")
    plt.title("success rate during training")

    plt.grid(True)

    plt.savefig("results/success_rate.png")

    plt.show()



#pygame
CELL_SIZE = 80

#colors(rgb)
WHITE=(255,255,255)
BLACK=(0,0,0)
GRAY=(150,150,150)
BLUE=(50,100,255)
GREEN=(50,200,50)
RED=(255,50,50)
YELLOW=(255,215,0)

def draw_maze(screen,env,agent_pos,visited_path):

    for row in range(env.rows):
        for col in range(env.cols):
            x = col*CELL_SIZE
            y = row*CELL_SIZE

            #cell color classification
            if env.grid[row][col] == 1:
                color = BLACK
            else:
                color = WHITE
            #start
            if (row,col)==env.start:
                color=RED

            #goal
            if (row,col)==env.goal:
                color = GREEN

            #draw
            pygame.draw.rect(screen,color,(x,y,CELL_SIZE,CELL_SIZE))
            #draw border
            pygame.draw.rect(
            screen,GRAY,(x,y,CELL_SIZE,CELL_SIZE),1)

    path_points = []

    for row, col in visited_path:

        center_x = col * CELL_SIZE + CELL_SIZE // 2
        center_y = row * CELL_SIZE + CELL_SIZE // 2

        path_points.append((center_x, center_y))

    if len(path_points) > 1:
        pygame.draw.lines(screen, YELLOW, False, path_points, 5)


    #draw agent
    center_x=agent_pos[1]*CELL_SIZE+CELL_SIZE//2
    center_y=agent_pos[0]*CELL_SIZE+CELL_SIZE//2

    pygame.draw.circle(screen,BLUE,(center_x,center_y),CELL_SIZE//3)

def animate_path(env, path):

    # Initialize Pygame
    pygame.init()

    # Create the game window
    width = env.cols * CELL_SIZE
    height = env.rows * CELL_SIZE

    screen = pygame.display.set_mode((width, height))

    pygame.display.set_caption("Maze Runner - Q-Learning")

    clock = pygame.time.Clock()

    running = True

    # Move the agent through the learned path
    for i,agent_pos in enumerate(path):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        if not running:
            break
        screen.fill(WHITE)
        visited_path=path[:i+1]
        draw_maze(screen, env, agent_pos,visited_path)
        pygame.display.flip()
        clock.tick(2)

    # Keep the final maze visible until the window is closed
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        clock.tick(30)

    pygame.quit()