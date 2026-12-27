from environment import Environment
from agent import QlearningAgent
from visualization import plot_rewards,plot_steps,plot_success_rate,animate_path

# training parameters
EPISODES=1000
MAX_STEPS=100

def train_agent(step_reward=-1,wall_penalty=-10,goal_reward=100,learning_rate=0.1,discount_factor=0.99,epsilon_decay=0.995):

    env=Environment(step_reward,wall_penalty,goal_reward)
    agent=QlearningAgent(
        env,
        learning_rate=learning_rate,
        discount_factor=discount_factor,
        epsilon=1.0,
        epsilon_min=0.01,
        epsilon_decay=epsilon_decay
    )
    #untrained agent path for comparison
    untrained_path=[env.reset()]
    for _ in range(MAX_STEPS):
        action=agent.choose_action(untrained_path[-1])
        next_state,reward,done=env.step(action)
        untrained_path.append(next_state)
        if done:
            break
    #reset for next
    env.reset()

    #store training infos
    episode_rewards=[]
    episode_steps=[]
    success_history=[]

    for episodes in range(EPISODES):
        state=env.reset()

        totalreward=0
        success=False

        for step in range(MAX_STEPS):
            action=agent.choose_action(state)
            next_state,reward,done=env.step(action) 

            agent.update_q_value(state,action,reward,next_state,done)

            state=next_state
            totalreward+=reward

            if done:
                success=True
                break

        episode_rewards.append(totalreward)
        episode_steps.append(step + 1)
        success_history.append(1 if success else 0)

        agent.decay_epsilon()

    return agent,episode_rewards,episode_steps,success_history,untrained_path



def evaluate_agent(agent):
    env=agent.env

    agent.epsilon=0 #disable exploration

    state=env.reset()

    path=[state]
    totalreward=0
    done=False

    for step in range(MAX_STEPS):
        action=agent.choose_action(state)

        next_state,reward,done=env.step(action)
        path.append(next_state)
        totalreward+=reward
            
        state=next_state

        if done:
            break

    print("\nEvaluation Results:")
    print("Reached goal:",done)
    print("Steps taken:",len(path)-1)
    print("Total reward:",totalreward)
    print("Learned path:",path)

    return path


if __name__ == "__main__":

    agent,rewards,steps,success,untrained_path=train_agent()

    print("Training completed!")
    print("Total episodes:",len(rewards))
    print("Successful episodes:",sum(success))
    print("Final epsilon:",agent.epsilon)

    path=evaluate_agent(agent)

    # Visualize training results
    plot_rewards(rewards)
    plot_steps(steps)
    plot_success_rate(success)
    # Before training
    print("\nUntrained Agent - Random Navigation")
    animate_path(agent.env, untrained_path)

    # After training
    print("\nTrained Agent - Learned Navigation")
    animate_path(agent.env, path)