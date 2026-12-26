from environment import Environment

maze = Environment()

maze.display()

state=maze.reset()
print("current position: ",state)

#test a movement
state,reward,done=maze.step(3) #right
print("current position: ",state)
print("reward: ",reward)
print("done: ",done)

#test a movement to wall
state,reward,done=maze.step(1) #down
print("current position: ",state)
print("reward: ",reward)
print("done: ",done)

#boundary testing
state=maze.reset()
state,reward,done=maze.step(0) #up
print("current position: ",state)
print("reward: ",reward)
print("done: ",done)

#test goal
state=maze.reset()
actions=[3,3,3,3,3,1,1,1,1,1]

for action in actions:
    state,reward,done=maze.step(action)
    print("current position: ",state)
    print("reward: ",reward)
    print("done: ",done)
    if done:
        break