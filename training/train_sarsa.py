"""Training script for the SARSA agent.

This script trains the SARSA agent on the Snakes and Ladders environment and
saves the trained Q-table and learning curve plot.
"""

import numpy as np
from environment.snake_ladders_env import SnakesAndLaddersEnv
from agents.sarsa_agent import SARSAAgent
from utils.plotting import plot_learning_curve

def train_sarsa(episodes: int = 5000) -> tuple[SARSAAgent, dict]:
    """Orchestrates the training of a SARSA agent.

    Args:
        episodes (int): The total number of episodes to train for.

    Returns:
        tuple[SARSAAgent, dict]: A tuple containing:
            - SARSAAgent: The trained agent.
            - dict: A dictionary of metrics including rewards per episode.
    """
    env = SnakesAndLaddersEnv()
    agent = SARSAAgent(state_size=env.board_size + 1, action_size=6)

    metrics = {
        'rewards_per_episode': []
    }

    print("Starting SARSA training...")
    for episode in range(episodes):
        state = env.reset()
        action = agent.choose_action(state)
        done = False
        total_reward = 0

        while not done:
            next_state, reward, done, _ = env.step(action + 1) # action is 0-5, step is 1-6
            next_action = agent.choose_action(next_state)

            agent.update_q_value(state, action, reward, next_state, next_action)

            state = next_state
            action = next_action
            total_reward += reward

        agent.decay_epsilon()
        metrics['rewards_per_episode'].append(total_reward)

        if (episode + 1) % 500 == 0:
            avg_reward = np.mean(metrics['rewards_per_episode'][-500:])
            print(f"Episode {episode + 1}/{episodes} | Avg Reward: {avg_reward:.2f}")

    print("\nTraining finished.")
    agent.save_q_table("results/sarsa_q_table.pkl")
    plot_learning_curve(metrics['rewards_per_episode'], "results/sarsa_learning_curve.png")

    return agent, metrics

if __name__ == "__main__":
    train_sarsa()
