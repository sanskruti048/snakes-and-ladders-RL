
from environment import SnakesAndLaddersEnv
from agent import Agent
import numpy as np

def train(episodes=20000, print_every_n_episodes=1000, print_steps_for_first_n_episodes=5):
    """
    Trains the Q-learning agent.

    Args:
        episodes (int): The number of episodes to train for.
        print_every_n_episodes (int): How often to print average reward.
        print_steps_for_first_n_episodes (int): The number of initial episodes to print step-by-step details for.
    """
    env = SnakesAndLaddersEnv()
    # The state space is board_size + 1, actions are dice rolls 1-6 (indices 0-5)
    agent = Agent(state_space_size=env.board_size + 1, action_space_size=6)

    rewards_per_episode = []

    for episode in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        steps = 0
        
        if episode < print_steps_for_first_n_episodes:
            print(f"--- Episode {episode + 1} ---")

        while not done:
            # Action is 0-5, so we add 1 to get dice roll 1-6
            action_idx = agent.choose_action(state)
            action_roll = action_idx + 1

            old_state = state
            next_state, reward, done, info = env.step(action_roll)
            agent.update_q_table(state, action_idx, reward, next_state)
            
            state = next_state
            total_reward += reward
            steps += 1

            if episode < print_steps_for_first_n_episodes:
                print(f"Step {steps}: Rolled a {action_roll}, moved from {old_state} to {next_state}, reward: {reward}")


        agent.decay_exploration()
        rewards_per_episode.append(total_reward)

        if (episode + 1) % print_every_n_episodes == 0:
            avg_reward = np.mean(rewards_per_episode[-print_every_n_episodes:])
            print(f"Episode {episode + 1}/{episodes}, Average Reward: {avg_reward:.2f}")

    print("\nTraining finished.")
    return agent, rewards_per_episode

if __name__ == "__main__":
    trained_agent, rewards = train()
    # We can add code here later to save the Q-table and plot the rewards
    print("Agent training complete.")
    print("Q-table shape:", trained_agent.get_q_table().shape)
