import pickle
import numpy as np
from environment.snake_ladders_env import SnakesAndLaddersEnv

def evaluate_agent(q_table_path: str, episodes: int, log_path: str) -> None:
    """
    Evaluates a trained Q-learning agent.

    Args:
        q_table_path (str): Path to the saved Q-table.
        episodes (int): Number of episodes to run for evaluation.
        log_path (str): Path to save the evaluation metrics.
    """
    # Load the Q-table
    with open(q_table_path, 'rb') as f:
        q_table = pickle.load(f)

    env = SnakesAndLaddersEnv()
    total_steps = 0
    success_count = 0
    total_reward = 0

    for _ in range(episodes):
        state = env.reset()
        done = False
        steps = 0
        episode_reward = 0

        while not done:
            action_idx = np.argmax(q_table[state, :])
            action_roll = action_idx + 1

            next_state, reward, done, _ = env.step(action_roll)

            state = next_state
            steps += 1
            episode_reward += reward

        total_steps += steps
        total_reward += episode_reward
        if env.player_position == env.board_size:
            success_count += 1

    avg_steps = total_steps / episodes
    success_rate = (success_count / episodes) * 100
    avg_reward = total_reward / episodes

    # Log the metrics
    with open(log_path, 'w') as f:
        f.write("Evaluation Metrics:\n")
        f.write(f"  - Average steps to reach goal: {avg_steps:.2f}\n")
        f.write(f"  - Success rate: {success_rate:.2f}%\n")
        f.write(f"  - Average reward per episode: {avg_reward:.2f}\n")

    print(f"Evaluation complete. Metrics saved to {log_path}")

if __name__ == '__main__':
    evaluate_agent('results/q_table.pkl', 100, 'results/logs/evaluation_metrics.txt')
