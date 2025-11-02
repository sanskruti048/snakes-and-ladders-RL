import os
import numpy as np
from environment.snake_ladders_env import SnakesAndLaddersEnv
from agents.q_learning_agent import QLearningAgent
from utils.plotting import plot_training_progress

def train(episodes: int = 5000) -> tuple[QLearningAgent, dict]:
    """
    Orchestrates the training of a Q-learning agent.

    Initializes the environment and agent, then runs the training loop for a
    specified number of episodes. Collects and returns metrics.

    Args:
        episodes (int): The total number of episodes to train for.

    Returns:
        tuple[QLearningAgent, dict]: A tuple containing:
            - QLearningAgent: The trained agent.
            - dict: A dictionary of metrics including moves per episode,
              rewards per episode, and wins.
    """
    env = SnakesAndLaddersEnv()
    agent = QLearningAgent(state_space_size=env.board_size + 1, action_space_size=6)

    metrics = {
        'moves_per_episode': [],
        'rewards_per_episode': [],
        'wins': []
    }

    print("Starting Q-learning training...")
    try:
        for episode in range(episodes):
            state = env.reset()
            done = False
            total_reward = 0
            moves = 0

            while not done:
                action_idx = agent.choose_action(state)
                action_roll = action_idx + 1

                next_state, reward, done, _ = env.step(action_roll)
                agent.update_q(state, action_idx, reward, next_state)

                state = next_state
                total_reward += reward
                moves += 1

            metrics['moves_per_episode'].append(moves)
            metrics['rewards_per_episode'].append(total_reward)
            metrics['wins'].append(env.player_position == env.board_size)

            if (episode + 1) % 500 == 0:
                avg_moves = np.mean(metrics['moves_per_episode'][-500:])
                avg_reward = np.mean(metrics['rewards_per_episode'][-500:])
                print(f"Episode {episode + 1}/{episodes} | Avg Moves: {avg_moves:.2f} | Avg Reward: {avg_reward:.2f}")

    except Exception as e:
        print(f"An error occurred during training: {e}")

    print("\nTraining finished.")
    plot_training_progress(metrics)
    return agent, metrics

if __name__ == "__main__":
    # This block allows for running the training process directly from the script.
    trained_agent, training_metrics = train()
    if trained_agent:
        total_wins = np.sum(training_metrics['wins'])
        print(f"\nTotal Wins: {total_wins} out of {len(training_metrics['moves_per_episode'])} episodes.")
        print("Q-table shape:", trained_agent.get_q_table().shape)
